#pragma once

#include "basalt/core/conversation_buffer.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <map>
#include <limits>
#include <stdexcept>
#include <cstring>
#include <new>
#include <utility>
#include <memory>
#include <mutex>
#include <vector>

namespace basalt::core {

/// Page-locks a block of host memory (and releases it); supplied by the code that owns the GPU runtime, so this header
/// stays free of it.  `pin` returns false when the block cannot be locked: it is then used as ordinary memory.
struct HostPin {
    bool (*pin)(void* p, size_t bytes);
    void (*unpin)(void* p);
    bool (*unpin_checked)(void* p) = nullptr;  // exact pool: false leaves the registration's ownership uncertain
};

/// Monotonic nanoseconds for the value policy's idle-time weight (SavedConversation's parked_at / last_hit).
inline uint64_t conversation_monotonic_ns() {
    return (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
}

/// Locks a range of host memory against the OS paging it out, and releases it.  `lock` answers with the bytes it
/// really locked - fewer than asked when the OS refused part of the range, whose rest then stays ordinary memory -
/// and `unlock` gives back what `lock` was handed for the same range.  Supplied by the code that owns the OS call,
/// as `HostPin` is of the GPU runtime's.
struct HostRangeLock {
    size_t (*lock)(const void* p, size_t bytes);
    void (*unlock)(const void* p, size_t bytes);
};

/// The `HostRangeLock` of the OS page lock (`mlock` on Linux, the working-set minimum plus `VirtualLock` on
/// Windows), through the platform helper: a range the OS refuses is ordinary memory, not an error.
extern const HostRangeLock kMlockRange;

/// Byte storage for a checkpoint's running state.  Large blocks go back to a small shared pool instead of the OS and
/// are handed out again without being zeroed: a fresh block of this size costs more in page faults and zero-fill
/// than the device copy into it, and a checkpoint is saved on the request path.  A server reserves the blocks its
/// checkpoints take at their most before its RAM tier is sized, and the pool keeps that many through a RAM shed.
/// Reserved blocks are page-locked when a `HostPin` is given, so the copies between them and the device run at link
/// speed and can be asynchronous; they are handed out first.  A smaller buffer (a short conversation's state) takes the
/// front of the smallest reserved piece that holds it, the rest staying in the pool, and gives it back to be joined
/// with its free neighbours of the same block.
template <class T>
struct PooledAlloc {
    using value_type = T;
    static constexpr size_t kMinBytes = size_t(1) << 20;   // smaller blocks are not worth pooling
    static constexpr size_t kMaxBlocks = 4;                // blocks kept beyond the reserved ones; the rest are freed
    static constexpr size_t kAlign = 4096;                 // large blocks start on a page: a lock covers only them
    PooledAlloc() = default;
    template <class U>
    PooledAlloc(const PooledAlloc<U>&) noexcept {}
    T* allocate(size_t n) {
        const size_t bytes = n * sizeof(T);
        if (bytes >= kMinBytes) {
            Pool& p = pool();
            std::lock_guard<std::mutex> lk(p.mu);
            if (p.account.block_bytes) return allocate_exact(p, bytes);
            size_t at = p.blocks.size();   // a locked block of this size first, else any
            for (size_t i = 0; i < p.blocks.size(); ++i) {
                if (p.blocks[i].bytes != bytes) continue;
                if (locked_at(p, p.blocks[i].ptr)) { at = i; break; }
                if (at == p.blocks.size()) at = i;
            }
            if (at == p.blocks.size()) {   // else the smallest reserved piece that holds it, a locked one first
                for (size_t i = 0; i < p.blocks.size(); ++i) {
                    const Block& c = p.blocks[i];
                    if (c.bytes < bytes || !in(p.reserved, c.ptr)) continue;
                    if (at == p.blocks.size()) { at = i; continue; }
                    const Block& o = p.blocks[at];
                    const bool cl = locked_at(p, c.ptr), ol = locked_at(p, o.ptr);
                    if (cl != ol ? cl : c.bytes < o.bytes) at = i;
                }
                if (at < p.blocks.size()) {
                    Block& c = p.blocks[at];
                    T* r = static_cast<T*>(c.ptr);
                    const size_t take = (bytes + kAlign - 1) / kAlign * kAlign;
                    if (c.bytes >= take && c.bytes - take >= kMinBytes) {   // the rest stays a piece of the pool
                        c.ptr = static_cast<uint8_t*>(c.ptr) + take;
                        c.bytes -= take;
                        p.out[r] = take;
                    } else {
                        if (c.bytes != bytes) p.out[r] = c.bytes;
                        p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) at);
                    }
                    return r;
                }
            }
            if (at < p.blocks.size()) {
                T* r = static_cast<T*>(p.blocks[at].ptr);
                p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) at);
                return r;
            }
            return static_cast<T*>(::operator new(bytes, std::align_val_t(kAlign)));
        }
        return static_cast<T*>(::operator new(bytes));
    }
    void deallocate(T* ptr, size_t n) noexcept {
        size_t bytes = n * sizeof(T);
        if (bytes < kMinBytes) {
            ::operator delete(ptr);
            return;
        }
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        if (p.account.block_bytes) {
            if (const auto it = p.reserved.find(ptr); it != p.reserved.end()) {
                p.blocks.push_back({ptr, it->second});   // exact blocks are never split
                return;
            }
            if (p.overflow.count(ptr)) {
                size_t kept = 0;
                for (const Block& b : p.blocks) kept += p.overflow.count(b.ptr);
                if (kept < kMaxBlocks) p.blocks.push_back({ptr, bytes});
                else drop(p, ptr);
                return;
            }
        }
        if (auto it = p.out.find(ptr); it != p.out.end()) {   // a piece: its own bytes
            bytes = it->second;
            p.out.erase(it);
        }
        if (const auto* r = in(p.reserved, ptr)) {   // joined with the free pieces beside it in its block
            uint8_t* lo = static_cast<uint8_t*>((void*) ptr);
            uint8_t* hi = lo + bytes;
            for (size_t i = p.blocks.size(); i-- > 0;) {
                uint8_t* b = static_cast<uint8_t*>(p.blocks[i].ptr);
                if (in(p.reserved, b) != r) continue;
                if (b + p.blocks[i].bytes == lo) lo = b;
                else if (b == hi) hi = b + p.blocks[i].bytes;
                else continue;
                p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
            }
            p.blocks.push_back({lo, (size_t) (hi - lo)});
            return;
        }
        size_t kept = 0;   // the blocks kept beyond the reserved ones
        for (const Block& b : p.blocks) kept += in(p.reserved, b.ptr) == nullptr;
        if (kept < kMaxBlocks) {
            p.blocks.push_back({ptr, bytes});
            return;
        }
        drop(p, ptr);
    }
    template <class U>
    void construct(U* p) noexcept { ::new (static_cast<void*>(p)) U; }   // resize leaves new bytes as they are
    // No construct(p, args...): with one, the standard library copies a vector of these element by element (a 112 MiB
    // checkpoint in ~31 ms on the N1X) instead of as one memmove (~4.4 ms); without, allocator_traits constructs from
    // arguments by placement new itself.
    /// Allocates `count` blocks of `bytes` now, their pages written, for checkpoints to take.  False when they cannot
    /// be allocated (none is kept then).  With `pin`, each block is page-locked before its pages are written; one the
    /// driver refuses stays ordinary memory.
    static bool reserve(size_t bytes, size_t count, const HostPin* pin = nullptr) {
        if (bytes < kMinBytes || count == 0) return true;
        std::vector<std::pair<void*, bool>> got;
        for (size_t i = 0; i < count; ++i) {
            void* b = ::operator new(bytes, std::align_val_t(kAlign), std::nothrow);
            if (b == nullptr) {
                for (auto& x : got) {
                    if (x.second) pin->unpin(x.first);
                    ::operator delete(x.first, std::align_val_t(kAlign));
                }
                return false;
            }
            const bool locked = pin != nullptr && pin->pin(b, bytes);
            std::memset(b, 0, bytes);
            got.emplace_back(b, locked);
        }
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        for (auto& x : got) {
            p.blocks.push_back({x.first, bytes});
            p.reserved.emplace(x.first, bytes);
            if (x.second) {
                p.locked.emplace(x.first, std::make_pair(pin, bytes));
                p.locked_total += bytes;
            }
        }
        return true;
    }
    struct ExactAccounting {
        size_t block_bytes = 0, blocks = 0;
        size_t overflow_bytes = 0, overflow_peak = 0, overflow_allocs = 0, overflow_refused = 0;
        size_t save_refused = 0, pin_refused = 0, unpin_refused = 0, quarantined_bytes = 0;
        bool lazy = false;
    };
    /// Both explicit A/B arms reserve exactly the running-state shape, with a checked pin lifetime. In the lazy arm
    /// the descriptors are the reservation; in the eager arm all descriptors must be committed before startup.
    static bool reserve_exact(size_t bytes, size_t count, const HostPin* pin, bool lazy, uint64_t (*room)()) {
        if (bytes < kMinBytes || count == 0 || !pin || !pin->pin || !pin->unpin_checked || !room) return false;
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        const size_t old = p.plan.size();
        if (p.account.block_bytes) {
            if (p.account.block_bytes != bytes || p.account.lazy != lazy || p.room != room || p.account.quarantined_bytes) return false;
        } else if (!p.reserved.empty() || !p.blocks.empty() || !p.out.empty()) {
            return false;   // this experiment starts before any ordinary checkpoint storage
        }
        if (old > std::numeric_limits<size_t>::max() / bytes ||
            count > std::numeric_limits<size_t>::max() / bytes - old ||
            count > p.plan.max_size() - old ||
            p.blocks.max_size() < kMaxBlocks || old + count > p.blocks.max_size() - kMaxBlocks) return false;
        // Charge only unmaterialized reservations; committed blocks have already spent the measured free RAM.
        try {
            const uint64_t free = room(), pending = deferred_bytes_unlocked(p);
            if (pending > free || count * bytes > free - pending) return false;
        } catch (...) { return false; }
        try {
            p.plan.reserve(old + count);
            p.blocks.reserve(old + count + kMaxBlocks);
        } catch (const std::bad_alloc&) { return false; }
          catch (const std::length_error&) { return false; }
        p.account.block_bytes = bytes;
        p.account.lazy = lazy;
        p.room = room;
        for (size_t i = 0; i < count; ++i) p.plan.push_back({nullptr, pin, false});
        if (!lazy) {
            try {
                for (size_t i = old; i < p.plan.size(); ++i) {
                    // Other processes may consume RAM since admission. Re-read before each materialization;
                    // deferred_bytes excludes every block committed earlier in this loop.
                    if (room() < deferred_bytes_unlocked(p)) throw std::bad_alloc();
                    p.blocks.push_back({materialize(p, p.plan[i]), bytes});
                }
            } catch (...) {
                // Abort this eager reservation, leaving previous blocks intact. If a release failed, keep its
                // pointer and conservative accounting, but never use it again. Startup must stop on false.
                for (size_t i = old; i < p.plan.size(); ++i) {
                    Planned& d = p.plan[i];
                    if (!d.ptr || d.quarantined) continue;
                    const void* addr = d.ptr;
                    p.blocks.erase(std::remove_if(p.blocks.begin(), p.blocks.end(), [&](const Block& b) {
                        return b.ptr == addr;
                    }), p.blocks.end());
                    (void) release_exact(p, d);
                }
                p.plan.erase(std::remove_if(p.plan.begin() + (std::ptrdiff_t) old, p.plan.end(), [](const Planned& d) {
                    return d.ptr == nullptr;
                }), p.plan.end());
                p.account.blocks = p.plan.size();
                if (p.plan.empty()) p.account.block_bytes = 0;
                return false;
            }
        }
        p.account.blocks = p.plan.size();
        return true;
    }
    static ExactAccounting exact_accounting() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        return p.account;
    }
    static size_t deferred_bytes() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        return deferred_bytes_unlocked(p);
    }
    static size_t logical_reserved_bytes() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        return reserved_bytes_unlocked(p) + deferred_bytes_unlocked(p);
    }
    static const char* save_refusal() { return refusal(); }
    /// A real save uses the exact reservation, never an unaccounted allocation past the spare block.
    static bool resize_checkpoint(std::vector<T, PooledAlloc<T>>& out, size_t n) {
        Pool& p = pool();
        bool replace = false;
        Room room = nullptr;
        refusal() = "host allocation refused";
        {
            std::lock_guard<std::mutex> lk(p.mu);
            if (!p.account.block_bytes || n > std::numeric_limits<size_t>::max() / sizeof(T) ||
                n * sizeof(T) != p.account.block_bytes) {
                ++p.account.save_refused;
                refusal() = "running-state size differs from exact reservation";
                return false;
            }
            room = p.room;
            // A previously copied ordinary block is not a reserved save destination.
            replace = out.data() && p.reserved.find(out.data()) == p.reserved.end();
        }
        struct Scope {
            Room old;
            ~Scope() { PooledAlloc::save_room() = old; }
        } scope{save_room()};
        save_room() = room;
        try {
            if (replace) {
                std::vector<T, PooledAlloc<T>> next;
                next.resize(n);
                out.swap(next);
            } else out.resize(n);
        } catch (const std::bad_alloc&) { return false; }
          catch (const std::length_error&) { return false; }
        return true;
    }
    /// Frees ordinary free blocks and, in the lazy arm, whole idle committed blocks. A failed checked unregister
    /// quarantines the block without clearing its metadata, deleting its bytes, or reporting them as freed.
    static size_t release_pooled() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        size_t n = 0;
        for (size_t i = p.blocks.size(); i-- > 0;) {
            const Block b = p.blocks[i];
            if (p.account.block_bytes ? p.reserved.count(b.ptr) != 0 : in(p.reserved, b.ptr) != nullptr) {
                if (!p.account.lazy) continue;
                const auto it = std::find_if(p.plan.begin(), p.plan.end(), [&](const Planned& d) {
                    return d.ptr == b.ptr && p.account.block_bytes == b.bytes;
                });
                if (it == p.plan.end()) continue;
                if (release_exact(p, *it)) n += b.bytes;
            } else {
                n += b.bytes;
                drop(p, b.ptr);
            }
            p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
        }
        return n;
    }
    /// How many allocations fit in a reserved piece, matching this allocator's page-aligned splits.
    /// Under kMinBytes allocate() bypasses the pool completely.
    static constexpr size_t states_in_piece(size_t piece_bytes, size_t bytes) noexcept {
        if (bytes < kMinBytes || piece_bytes < bytes) return 0;
        if (bytes > ~size_t(0) - (kAlign - 1)) return 1;
        const size_t step = (bytes + kAlign - 1) / kAlign * kAlign;
        return 1 + (piece_bytes - bytes) / step;
    }
    /// Only free reserved pieces count; occupied checkpoint memory is not available for another state.
    static size_t reserved_states(size_t bytes) {
        if (bytes < kMinBytes) return 0;
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        size_t n = 0;
        for (const Block& b : p.blocks) {
            if (in(p.reserved, b.ptr) != nullptr) n += states_in_piece(b.bytes, bytes);
        }
        return n;
    }
    /// The bytes of the blocks reserved for checkpoints, in the pool or held by checkpoints.
    static size_t reserved_bytes() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        return reserved_bytes_unlocked(p);
    }
    /// The bytes of the blocks page-locked now, in the pool or held by checkpoints.
    static size_t locked_bytes() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        return p.locked_total;
    }
    template <class U>
    bool operator==(const PooledAlloc<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const PooledAlloc<U>&) const noexcept { return false; }

private:
    struct Block {
        void* ptr;
        size_t bytes;
    };
    struct Planned {
        void* ptr;             // null until a save commits the block
        const HostPin* pin;
        bool quarantined;
    };
    using Room = uint64_t (*)();
    static Room& save_room() { static thread_local Room reader = nullptr; return reader; }
    static const char*& refusal() { static thread_local const char* reason = ""; return reason; }
    struct Pool {
        std::mutex mu;
        ExactAccounting account;
        Room room = nullptr;
        std::vector<Planned> plan;
        std::map<void*, size_t> overflow;   // large ordinary-copy storage, not reserved or page-locked
        std::vector<Block> blocks;   // the free ones (reserved blocks and their pieces among them)
        std::map<void*, std::pair<const HostPin*, size_t>> locked;   // every page-locked block, in the pool or out
        size_t locked_total = 0;
        std::map<void*, size_t> reserved;   // committed checkpoint blocks (eager or lazy)
        std::map<void*, size_t> out;        // pieces handed out, by their bytes, where those differ from what was asked
    };
    static size_t reserved_bytes_unlocked(const Pool& p) {
        size_t n = 0;
        for (const auto& r : p.reserved) n += r.second;
        return n;
    }
    static size_t deferred_bytes_unlocked(const Pool& p) {
        size_t n = 0;
        for (const Planned& d : p.plan) if (!d.ptr) n += p.account.block_bytes;
        return n;
    }
    static T* take_free(Pool& p, size_t bytes, bool reserved) {
        for (size_t i = 0; i < p.blocks.size(); ++i) {
            const Block& b = p.blocks[i];
            if (b.bytes != bytes || (p.reserved.count(b.ptr) != 0) != reserved) continue;
            T* r = static_cast<T*>(b.ptr);
            p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
            return r;
        }
        return nullptr;
    }
    static T* allocate_exact(Pool& p, size_t bytes) {
        const bool exact = bytes == p.account.block_bytes;
        const auto room = save_room();
        if (exact)
            if (T* r = take_free(p, bytes, true)) return r;
        if (room) {
            if (exact && p.account.lazy)
                for (Planned& d : p.plan) if (!d.ptr) {
                    try {
                        if (room() < bytes) {
                            refusal() = "host RAM floor would be crossed";
                            throw std::bad_alloc();
                        }
                        return materialize(p, d);
                    } catch (...) { ++p.account.save_refused; throw; }
                }
            ++p.account.save_refused;
            refusal() = exact ? "all exact checkpoint blocks are in use or quarantined" : "running-state size differs from exact reservation";
            throw std::bad_alloc();
        }
        // A second holder legitimately copies a checkpoint (share_chain). Such copies may exceed the save's
        // logical cap. They can use ordinary storage, tracked separately and bounded by actual available RAM.
        if (T* r = take_free(p, bytes, false)) return r;
        try {
            // Just as expert placement does, protect the RAM the exact lazy reservation has not materialized yet.
            const uint64_t usable = p.room(), pending = deferred_bytes_unlocked(p);
            if (pending > usable || bytes > usable - pending ||
                bytes > std::numeric_limits<size_t>::max() - p.account.overflow_bytes)
                throw std::bad_alloc();
        } catch (...) { ++p.account.overflow_refused; throw; }
        void* b = ::operator new(bytes, std::align_val_t(kAlign), std::nothrow);
        if (!b) { ++p.account.overflow_refused; throw std::bad_alloc(); }
        try { p.overflow.emplace(b, bytes); }
        catch (...) { ++p.account.overflow_refused; ::operator delete(b, std::align_val_t(kAlign)); throw; }
        p.account.overflow_bytes += bytes;
        p.account.overflow_peak = std::max(p.account.overflow_peak, p.account.overflow_bytes);
        ++p.account.overflow_allocs;
        return static_cast<T*>(b);
    }
    static void quarantine(Pool& p, Planned& d) {
        d.quarantined = true;
        p.account.quarantined_bytes += p.account.block_bytes;
    }
    static T* materialize(Pool& p, Planned& d) {
        const size_t bytes = p.account.block_bytes;
        refusal() = "host allocation refused";
        void* b = ::operator new(bytes, std::align_val_t(kAlign), std::nothrow);
        if (!b) throw std::bad_alloc();
        // Complete all potentially allocating metadata changes before calling pin. Nothing allocates after a
        // successful registration; on a callback exception the registration is uncertain and must be retained.
        try {
            p.reserved.emplace(b, bytes);
            p.locked.emplace(b, std::make_pair(d.pin, bytes));
        } catch (...) {
            p.reserved.erase(b);
            p.locked.erase(b);
            ::operator delete(b, std::align_val_t(kAlign));
            throw;
        }
        bool pinned = false;
        try { pinned = d.pin->pin(b, bytes); }
        catch (...) {
            d.ptr = b;
            p.locked_total += bytes;
            ++p.account.pin_refused;
            quarantine(p, d);
            refusal() = "registration outcome uncertain; block quarantined";
            throw std::bad_alloc();
        }
        if (!pinned) {
            p.reserved.erase(b);
            p.locked.erase(b);
            ::operator delete(b, std::align_val_t(kAlign));
            ++p.account.pin_refused;
            refusal() = "page lock refused";
            throw std::bad_alloc();
        }
        d.ptr = b;
        p.locked_total += bytes;
        std::memset(b, 0, bytes);
        return static_cast<T*>(b);
    }
    static bool release_exact(Pool& p, Planned& d) {
        if (!d.ptr || d.quarantined) return false;
        bool unlocked = false;
        try { unlocked = d.pin->unpin_checked(d.ptr); } catch (...) {}
        if (!unlocked) {
            ++p.account.unpin_refused;
            quarantine(p, d);
            return false;
        }
        p.locked_total -= p.account.block_bytes;
        p.locked.erase(d.ptr);
        p.reserved.erase(d.ptr);
        ::operator delete(d.ptr, std::align_val_t(kAlign));
        d.ptr = nullptr;
        return true;
    }
    /// The entry of `m` (a block start -> its bytes) whose block holds `ptr`, else null.
    template <class V>
    static const std::pair<void* const, V>* in(const std::map<void*, V>& m, const void* ptr) {
        auto it = m.upper_bound(const_cast<void*>(ptr));
        if (it == m.begin()) return nullptr;
        --it;
        const size_t bytes = bytes_of(it->second);
        return static_cast<const uint8_t*>(ptr) < static_cast<const uint8_t*>(it->first) + bytes ? &*it : nullptr;
    }
    static size_t bytes_of(size_t b) { return b; }
    static size_t bytes_of(const std::pair<const HostPin*, size_t>& v) { return v.second; }
    static bool locked_at(const Pool& p, const void* ptr) { return in(p.locked, ptr) != nullptr; }
    static void drop(Pool& p, void* ptr) {
        if (auto it = p.overflow.find(ptr); it != p.overflow.end()) {
            p.account.overflow_bytes -= it->second;
            p.overflow.erase(it);
        }
        if (auto it = p.locked.find(ptr); it != p.locked.end()) {
            it->second.first->unpin(ptr);
            p.locked_total -= it->second.second;
            p.locked.erase(it);
        }
        ::operator delete(ptr, std::align_val_t(kAlign));
    }
    static Pool& pool() {
        static Pool* p = new Pool;   // never destroyed: checkpoints may outlive static destruction
        return *p;
    }
};
using CheckpointBytes = std::vector<uint8_t, PooledAlloc<uint8_t>>;

}  // namespace basalt::core
