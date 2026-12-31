#pragma once

namespace basalt::prefill::detail {

// Unknown request state, any picture in the request/slot, or a slot-specific table stays on ordinary prefill.
inline constexpr bool resident_vision_text(bool known, bool request_images, bool mixed_images, bool slot_images,
                                            bool own_table, bool embedding_rows) noexcept {
    return known && !request_images && !mixed_images && !slot_images && !own_table && !embedding_rows;
}

// The normal single-slot prompt runs on this thread. Other entry points or workers have no positive proof.
inline thread_local const void* resident_text_owner = nullptr;
struct ResidentTextScope {
    const void* previous;
    ResidentTextScope(const void* owner, bool eligible) noexcept : previous(resident_text_owner) {
        resident_text_owner = eligible ? owner : nullptr;
    }
    ResidentTextScope(const ResidentTextScope&) = delete;
    ResidentTextScope& operator=(const ResidentTextScope&) = delete;
    ~ResidentTextScope() { resident_text_owner = previous; }
};

inline bool resident_text_allowed(const void* owner, bool has_mrope) noexcept {
    return !has_mrope || (owner != nullptr && resident_text_owner == owner);
}

}  // namespace basalt::prefill::detail
