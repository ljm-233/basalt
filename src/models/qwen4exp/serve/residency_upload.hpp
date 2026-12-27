// src/models/qwen4exp/serve/residency_upload.hpp - publication without a retry barrier.
#pragma once

#include "basalt/log.hpp"
#include "basalt/platform/process.hpp"

#include <cstdint>

namespace basalt::models::qwen4exp::serve {

// A loan or swap may overwrite a slot as soon as this returns. A stale device table can route to its old owner.
inline void upload_residency_or_stop(int device, int32_t* table, const auto& put, auto describe) {
    const auto status = put(table);
    if (status == 0) return;
    basalt::log::error("basalt serve", "residency upload failed on device %d: %s; stopping the engine",
                       device, describe(status));
    basalt::platform::hard_exit(1);
}

}  // namespace basalt::models::qwen4exp::serve
