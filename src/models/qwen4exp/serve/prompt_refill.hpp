#pragma once

#include <cstddef>
#include <exception>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::serve::prompt_refill {

// Narrow prompt-loan transaction: issue every participant first, wait/drain all of them, and publish the
// residency table only after every wait succeeded. On failure/exception, preserve the original error and drain
// every participant whose copies may have been queued; publication and the caller's remap/upload stay untouched.
template <class Part, class Issue, class Wait, class Publish>
bool refill_parts(const std::vector<Part*>& parts, Issue&& issue, Wait&& wait, Publish&& publish, std::string& e) {
    if (parts.empty()) return true;
    std::vector<unsigned char> issued(parts.size(), 0), drained(parts.size(), 0);
    auto drain = [&](size_t from) noexcept {
        for (size_t j = from; j < parts.size(); ++j) {
            if (!issued[j] || drained[j]) continue;
            std::string ignored;
            try {
                (void) wait(*parts[j], ignored);
            } catch (...) {
                // Best effort for the remaining participants; the original error/exception is preserved.
            }
            drained[j] = 1;
        }
    };
    size_t i = 0;
    try {
        for (; i < parts.size(); ++i) {
            if (!issue(*parts[i], e)) {
                drain(0);
                return false;
            }
            issued[i] = 1;
        }
        for (i = 0; i < parts.size(); ++i) {
            if (!wait(*parts[i], e)) {
                // sync_queued(..., true) returning false leaves the device drained (double failure retires).
                drained[i] = 1;
                drain(i + 1);
                return false;
            }
            drained[i] = 1;
        }
    } catch (...) {
        const std::exception_ptr original = std::current_exception();
        for (size_t j = 0; j < parts.size(); ++j) {
            if (drained[j] || (!issued[j] && j != i)) continue;
            std::string ignored;
            try {
                (void) wait(*parts[j], ignored);
            } catch (...) {
                // Keep the original exception; try the other participants.
            }
        }
        std::rethrow_exception(original);
    }
    for (Part* p : parts) publish(*p);
    return true;
}

// Keep the re-borrowed `again` list attached to its participant even when the refill fails or throws.
template <class Part, class Entry, class Refill>
bool refill_one_keep_again(Part& p, const std::vector<Entry>& again, Refill&& refill, std::string& e) {
    bool refilled = false;
    try {
        refilled = refill(p, e);
    } catch (...) {
        // The caller reserves the original loan's full capacity before splitting it.
        // The fixed integer-pair entries can be reattached without allocation or exception.
        for (const auto& t : again) p.lent.emplace_back(t);
        throw;
    }
    for (const auto& t : again) p.lent.emplace_back(t);
    return refilled;
}

}  // namespace basalt::models::qwen4exp::serve::prompt_refill
