// src/models/qwen4exp/serve/medium_read.hpp - pure gate for the optional medium short-read window experiment.
// The production default stays on the existing 64-token short-read threshold; this header only names the
// conservative conditions under which 65..192 tokens may reuse the existing read_window path.
#pragma once

#include <cstdint>

namespace basalt::models::qwen4exp::serve {

inline constexpr int64_t kMediumReadDefaultShort = 64;
inline constexpr int64_t kMediumReadMax = 192;

enum class MediumReadChoice {
    Prompt,       // the existing batched prompt path
    ShortWindow,  // the existing <= short_read read_window path
    MediumWindow, // the opt-in 65..192 read_window path
};

/// The opt-in experiment is deliberately restricted to the unchanged default threshold.
inline bool medium_read_length_ok(int64_t short_read, int64_t n_tokens) noexcept {
    return short_read == kMediumReadDefaultShort && n_tokens > kMediumReadDefaultShort &&
           n_tokens <= kMediumReadMax;
}

struct MediumReadFacts {
    bool experiment_window = false; ///< --exp medium_read_window=1
    bool short_window = false;      ///< the unchanged default read_window condition
    bool has_self = false;
    bool mixed_images = false;
    bool windows_ok = false;
    int64_t short_read = kMediumReadDefaultShort;
    int64_t n_tokens = 0;
    int64_t total_tokens = 0;  ///< all unread prompt rows, not merely the first segment

    bool restored_prefix = false; ///< a real, validated restored prefix is at this read's start
    bool single_gpu = false;     ///< no multi-GPU/layer split
    bool single_slot = false;    ///< one slot, no other request or beside/between read
    bool no_spec = false;        ///< no drafter or speculative decoding
    bool text_only = false;      ///< no images or image table rows
    bool no_adapter = false;
    bool no_peer_tp = false;
    bool no_turns = false;
    bool no_other_requests = false;
    bool safe_loan = false;      ///< no outstanding prompt loan/adaptive refill state
};

inline bool medium_read_eligible(const MediumReadFacts& f) noexcept {
    return f.experiment_window && !f.short_window && f.has_self && !f.mixed_images && f.windows_ok &&
           medium_read_length_ok(f.short_read, f.n_tokens) && f.total_tokens >= f.n_tokens &&
           f.total_tokens <= kMediumReadMax && f.restored_prefix && f.single_gpu &&
           f.single_slot && f.no_spec && f.text_only && f.no_adapter && f.no_peer_tp && f.no_turns &&
           f.no_other_requests && f.safe_loan;
}

inline MediumReadChoice choose_medium_read(const MediumReadFacts& f) noexcept {
    if (f.short_window) return MediumReadChoice::ShortWindow;
    if (medium_read_eligible(f)) return MediumReadChoice::MediumWindow;
    return MediumReadChoice::Prompt;
}

inline const char* medium_read_choice_name(MediumReadChoice c) noexcept {
    switch (c) {
    case MediumReadChoice::ShortWindow: return "short";
    case MediumReadChoice::MediumWindow: return "medium";
    case MediumReadChoice::Prompt: break;
    }
    return "prompt";
}

} // namespace basalt::models::qwen4exp::serve
