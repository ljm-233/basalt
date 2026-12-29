#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__linux__)
#include <sys/uio.h>
#endif

namespace basalt::prefill {


struct GroupClaim {
    int j = -1;
    int count = 0;
};

template <typename GroupLen>
inline GroupClaim claim_group_cas(std::atomic<uint64_t>& head, uint32_t g, int coalesce, const GroupLen& group_len) {
    uint64_t cur = head.load(std::memory_order_acquire);
    for (;;) {
        if ((uint32_t) (cur >> 32) != g) return {};
        const int n = (int) ((cur >> 16) & 0xffff);
        const int j = (int) (cur & 0xffff);
        if (j >= n) return {};
        int c = 1;
        if (coalesce == 2 && (size_t) j < group_len.size() && group_len[(size_t) j] == 2 && j + 1 < n) c = 2;
        if (head.compare_exchange_weak(cur, cur + (uint64_t) c, std::memory_order_acq_rel,
                                       std::memory_order_acquire))
            return {j, c};
    }
}

struct PairReadResult {
    bool attempted = false;
    bool head_complete = false;
    bool second_complete = false;
    bool aborted = false;
    bool read_error = false;
    uint64_t preadv_calls = 0;
    uint64_t returned_bytes = 0;
};

enum class SecondProbe { Ready, NotReady, OtherError };

// Default off/1: only exact value 2 enables paired reads, and only on Linux.
inline int resolve_stager_coalesce(double asked) noexcept {
#if defined(__linux__)
    if (std::isfinite(asked) && asked == 2.0) return 2;
#else
    (void) asked;
#endif
    return 1;
}

// Same fd, strictly adjacent extents with non-overflowing byte counts and offsets representable by preadv(2).
inline bool stager_pair_descriptor_eligible(int fd1, uint64_t off1, uint64_t bytes1,
                                            int fd2, uint64_t off2, uint64_t bytes2) noexcept {
    if (fd1 < 0 || fd1 != fd2 || bytes1 == 0 || bytes2 == 0) return false;
    const uint64_t max_off = (uint64_t) std::numeric_limits<int64_t>::max();
    if (off1 > max_off || bytes1 > max_off - off1) return false;
    if (off1 + bytes1 != off2) return false;
    if (off2 > max_off || bytes2 > max_off - off2) return false;
    return true;
}

// The later job's ring buffer may only be queried after issued proves the prior DMA was submitted.
// For the first ring lap (k < kRing) there is no issued guard, but the old event is still queried.
template <typename Query>
inline SecondProbe probe_second_buffer(int k, int kRing, const std::atomic<int>& issued, Query&& query) {
    if (k < 0) return SecondProbe::NotReady;
    if (k >= kRing && issued.load(std::memory_order_acquire) <= k - kRing) return SecondProbe::NotReady;
    return query();
}

#if defined(__linux__)
template <typename Cancelled, typename OnHead>
inline PairReadResult read_pair_preadv(int fd, uint64_t off, uint8_t* dst_head, size_t head_bytes,
                                       uint8_t* dst_second, size_t second_bytes, Cancelled cancelled,
                                       OnHead on_head_complete) {
    PairReadResult r;
    size_t h = 0, s = 0;
    uint64_t cur = off;
    while (h < head_bytes || s < second_bytes) {
        if (cancelled()) {
            r.aborted = true;
            return r;
        }
        iovec iov[2];
        int cnt = 0;
        if (h < head_bytes) {
            iov[cnt].iov_base = dst_head + h;
            iov[cnt].iov_len = head_bytes - h;
            ++cnt;
        }
        if (s < second_bytes) {
            iov[cnt].iov_base = dst_second + s;
            iov[cnt].iov_len = second_bytes - s;
            ++cnt;
        }
        const ssize_t n = ::preadv(fd, iov, cnt, (off_t) cur);
        r.attempted = true;
        ++r.preadv_calls;
        if (n < 0) {
            if (errno == EINTR) continue;
            r.read_error = true;
            return r;
        }
        if (n == 0) {
            r.read_error = true;
            return r;
        }
        size_t take = (size_t) n;
        if (h < head_bytes) {
            const size_t a = std::min(take, head_bytes - h);
            h += a;
            take -= a;
        }
        if (take && s < second_bytes) {
            const size_t b = std::min(take, second_bytes - s);
            s += b;
            take -= b;
        }
        if (take != 0) {
            r.read_error = true;
            return r;
        }
        cur += (uint64_t) n;
        r.returned_bytes += (uint64_t) n;
        if (!r.head_complete && h == head_bytes) {
            r.head_complete = true;
            on_head_complete();
        }
        if (s == second_bytes) r.second_complete = true;
    }
    return r;
}
#else
template <typename Cancelled, typename OnHead>
inline PairReadResult read_pair_preadv(int, uint64_t, uint8_t*, size_t, uint8_t*, size_t, Cancelled, OnHead) {
    PairReadResult r;
    r.read_error = true;
    return r;
}
#endif

}  // namespace basalt::prefill
