#pragma once

#include "common.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include <atomic>
#include <cstdio>
#include <string>

namespace basalt::core::verify_detail {
constexpr int kLiveMax = 16;
bool register_live_verifier(Verifier* verifier);
void unregister_live_verifier(Verifier* verifier);
void diag_active_verifier(std::FILE* f);
void release_live_verifiers(std::FILE* f);
std::string released_note(bool drained);
}
