#pragma once
#include <atomic>
#include <cstdint>
#include <optional>

namespace basalt::core {
// Host-only lifecycle. Do not use on GPU-mapped flags. A retiring verifier is never reopened.
// A caller enters Submission around driver submissions; FlagWrite covers short host writes,
// never a driver call. Retire closes admission, waits boundedly for FlagWrite scopes,
// publishes terminal flags, then waits boundedly for Submission scopes before querying streams.
class WindowAdmission {
public:
    using Generation = uint64_t;
    enum class Kind : unsigned { Submission, FlagWrite };
    struct Snapshot {
        Generation gen;
        unsigned submissions, writers;
        bool retired, open, accepted;
    };

    // Scoped CPU admission. Hold a Submission only while its caller owns in-flight work;
    // never hold a FlagWrite through a driver call, GPU wait or expert computation.
    class Ticket {
        friend class WindowAdmission;
        WindowAdmission* owner_ = nullptr;
        Generation gen_ = 0;
        Kind kind_ = Kind::Submission;
        Ticket(WindowAdmission& owner, Generation gen, Kind kind) noexcept : owner_(&owner), gen_(gen), kind_(kind) {}
    public:
        Ticket() = default;
        Ticket(const Ticket&) = delete;
        Ticket& operator=(const Ticket&) = delete;
        Ticket(Ticket&& other) noexcept : owner_(other.owner_), gen_(other.gen_), kind_(other.kind_) { other.owner_ = nullptr; }
        Ticket& operator=(Ticket&& other) noexcept {
            if (this != &other) {
                reset(); owner_ = other.owner_; gen_ = other.gen_; kind_ = other.kind_; other.owner_ = nullptr;
            }
            return *this;
        }
        ~Ticket() { reset(); }
        explicit operator bool() const noexcept { return owner_ != nullptr; }
        Generation generation() const noexcept { return gen_; }
        bool accept() noexcept { return owner_ && kind_ == Kind::Submission && owner_->accept(gen_); }
        void reset() noexcept {
            auto* owner = owner_; owner_ = nullptr;
            if (owner && !owner->leave(gen_, kind_)) (void) owner->retire();
        }
    };
    [[nodiscard]] Ticket acquire(Generation gen, Kind kind) noexcept {
        return enter(gen, kind) ? Ticket(*this, gen, kind) : Ticket();
    }

    // A terminal publication is single-owner and may not begin until all admitted host
    // flag writers have left. If the owner abandons it, no other caller assumes success.
    enum class Terminal : unsigned { None, Publishing, Published, Failed };
    class TerminalTicket {
        friend class WindowAdmission;
        WindowAdmission* owner_ = nullptr;
        explicit TerminalTicket(WindowAdmission& owner) noexcept : owner_(&owner) {}
    public:
        TerminalTicket() = default;
        TerminalTicket(const TerminalTicket&) = delete;
        TerminalTicket& operator=(const TerminalTicket&) = delete;
        TerminalTicket(TerminalTicket&& other) noexcept : owner_(other.owner_) { other.owner_ = nullptr; }
        TerminalTicket& operator=(TerminalTicket&&) = delete;
        ~TerminalTicket() { if (owner_) owner_->terminal_.store(Terminal::Failed, std::memory_order_release); }
        explicit operator bool() const noexcept { return owner_ != nullptr; }
        void complete() noexcept {
            if (owner_) {
                owner_->terminal_.store(Terminal::Published, std::memory_order_release);
                owner_ = nullptr;
            }
        }
    };
    [[nodiscard]] TerminalTicket claim_terminal() noexcept {
        const auto s = snapshot();
        if (!s.retired || s.writers != 0) return {};
        Terminal expected = Terminal::None;
        if (!terminal_.compare_exchange_strong(expected, Terminal::Publishing, std::memory_order_acq_rel,
                                                std::memory_order_acquire)) return {};
        return TerminalTicket(*this);
    }
    Terminal terminal_status() const noexcept { return terminal_.load(std::memory_order_acquire); }

    std::optional<Generation> open() noexcept {
        uint64_t s = state_.load(std::memory_order_acquire);
        for (;;) {
            if (s & (kRetired | kOpen | kCounts) || generation(s) == kMaxGen) return {};
            const Generation gen = generation(s) + 1;
            const uint64_t next = (gen << kGenShift) | kOpen;
            if (state_.compare_exchange_weak(s, next, std::memory_order_acq_rel,
                                             std::memory_order_acquire)) return gen;
        }
    }
    bool enter(Generation gen, Kind kind) noexcept {
        const unsigned shift = kind == Kind::Submission ? 0 : kCountBits;
        const uint64_t unit = uint64_t(1) << shift;
        uint64_t s = state_.load(std::memory_order_acquire);
        for (;;) {
            if (!matches(s, gen) || (s & kRetired) || ((s >> shift) & kCountMask) == kCountMask) return false;
            if (state_.compare_exchange_weak(s, s + unit, std::memory_order_acq_rel,
                                             std::memory_order_acquire)) return true;
        }
    }
    bool leave(Generation gen, Kind kind) noexcept {
        const unsigned shift = kind == Kind::Submission ? 0 : kCountBits;
        const uint64_t unit = uint64_t(1) << shift;
        uint64_t s = state_.load(std::memory_order_acquire);
        for (;;) {
            if (!matches(s, gen) || ((s >> shift) & kCountMask) == 0) return false;
            if (state_.compare_exchange_weak(s, s - unit, std::memory_order_acq_rel,
                                             std::memory_order_acquire)) return true;
        }
    }
    // Call only with a live Submission ticket, after output validity/commit checks, immediately
    // before transferring the valid result to its host consumer. This CAS is the decision point.
    bool accept(Generation gen) noexcept {
        uint64_t s = state_.load(std::memory_order_acquire);
        for (;;) {
            if (!matches(s, gen) || (s & (kRetired | kAccepted)) || (s & kCountMask) == 0) return false;
            if (state_.compare_exchange_weak(s, s | kAccepted, std::memory_order_acq_rel,
                                             std::memory_order_acquire)) return true;
        }
    }
    bool close(Generation gen) noexcept {
        uint64_t s = state_.load(std::memory_order_acquire);
        for (;;) {
            if (!matches(s, gen) || (s & kCounts)) return false;
            if (state_.compare_exchange_weak(s, s & ~(kOpen | kAccepted), std::memory_order_acq_rel,
                                             std::memory_order_acquire)) return true;
        }
    }
    Snapshot retire() noexcept {
        return unpack(state_.fetch_or(kRetired, std::memory_order_acq_rel) | kRetired);
    }
    Snapshot snapshot() const noexcept { return unpack(state_.load(std::memory_order_acquire)); }

private:
    static constexpr unsigned kCountBits = 12, kGenShift = 2 * kCountBits;
    static constexpr uint64_t kCountMask = (uint64_t(1) << kCountBits) - 1;
    static constexpr uint64_t kCounts = (uint64_t(1) << kGenShift) - 1;
    static constexpr uint64_t kAccepted = uint64_t(1) << 61, kOpen = uint64_t(1) << 62, kRetired = uint64_t(1) << 63;
    static constexpr uint64_t kMaxGen = (kAccepted - 1) >> kGenShift;
    static Generation generation(uint64_t s) noexcept { return (s >> kGenShift) & kMaxGen; }
    static bool matches(uint64_t s, Generation gen) noexcept { return (s & kOpen) && generation(s) == gen; }
    static Snapshot unpack(uint64_t s) noexcept {
        return {generation(s), unsigned(s & kCountMask), unsigned((s >> kCountBits) & kCountMask),
                bool(s & kRetired), bool(s & kOpen), bool(s & kAccepted)};
    }
    static_assert(std::atomic<uint64_t>::is_always_lock_free);
    std::atomic<uint64_t> state_{0};
    std::atomic<Terminal> terminal_{Terminal::None};
};
} // namespace basalt::core
