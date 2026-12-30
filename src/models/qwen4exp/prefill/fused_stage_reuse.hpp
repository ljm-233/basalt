#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

namespace basalt::prefill {
// Group-local 32/256 ring retention for the disk-grouped fused-native prompt path. The first 32 nonresident
// sequence entries use sticky slots 224..255; later entries cycle through 0..223. The metadata is stack-local to
// one (super-window, layer-group) and becomes valid only after that group's first successful chunk.
struct FusedStageReuse {
    static constexpr int kSticky = 32;
    static constexpr int kRing = 256;
    static int slot_for(size_t idx, int ring, bool active) noexcept {
        if (ring <= 0) return 0;
        if (!active || ring <= kSticky) return (int) (idx % (size_t) ring);
        if (idx < (size_t) kSticky) return ring - kSticky + (int) idx;
        return (int) ((idx - (size_t) kSticky) % (size_t) (ring - kSticky));
    }
    struct Key {
        int32_t layer = -1, expert = -1;
        const uint8_t* blob = nullptr;
        const uint8_t* stage = nullptr;
        const void* source = nullptr;
        const void* layout = nullptr;
        const void* geometry = nullptr;
        size_t bytes = 0;
        int slot = -1;
    };
    bool configured = false;
    bool valid = false;
    const void* source = nullptr;
    const void* layout = nullptr;
    const void* geometry = nullptr;
    int64_t layer_lo = 0, layer_hi = 0;
    int ring = 0;
    int nkeys = 0;
    uint64_t active_chunks = 0, hits = 0, upload_bytes_saved = 0;
    std::array<Key, kSticky> keys{};

    void configure(const void* src, const void* lay, const void* geom, int64_t lo, int64_t hi, int ring_slots) noexcept {
        configured = true;
        valid = false;
        nkeys = 0;
        source = src;
        layout = lay;
        geometry = geom;
        layer_lo = lo;
        layer_hi = hi;
        ring = ring_slots;
        keys = {};
    }
    void invalidate() noexcept { valid = false; nkeys = 0; }
    bool scope_matches(const void* src, const void* lay, const void* geom, int64_t lo, int64_t hi, int ring_slots) const noexcept {
        return configured && src == source && lay == layout && geom == geometry && lo == layer_lo &&
               hi == layer_hi && ring_slots == ring;
    }
    bool matches(size_t idx, const Key& k) const noexcept {
        if (!valid || idx >= (size_t) nkeys || idx >= (size_t) kSticky) return false;
        const Key& a = keys[idx];
        return a.layer == k.layer && a.expert == k.expert && a.blob == k.blob && a.stage == k.stage &&
               a.source == k.source && a.layout == k.layout && a.geometry == k.geometry &&
               a.bytes == k.bytes && a.slot == k.slot;
    }
    void commit(const std::array<Key, kSticky>& next, int n) noexcept {
        if (!configured || n != kSticky) { invalidate(); return; }
        keys = next;
        nkeys = n;
        valid = true;
    }
};

}  // namespace basalt::prefill
