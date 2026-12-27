// CPU only: a failed table copy or legacy-stream fence must stop the engine before slot reuse.
#include "residency_upload.hpp"

#include <cstdio>
#include <string_view>

using basalt::models::qwen4exp::serve::upload_residency_or_stop;

int main(int argc, char** argv) {
    const std::string_view mode = argc > 1 ? argv[1] : "success";
    int32_t table = 0;
    int calls = 0;
    auto put = [&](int32_t* dst) {
        if (dst != &table || ++calls != 1) basalt::platform::hard_exit(2);
        if (mode == "copy") return 2;
        *dst = 42;
        return mode == "fence" ? 3 : 0;
    };
    auto describe = [&](int status) {
        if (mode == "copy" && status == 2 && table == 0) return "injected copy error";
        if (mode == "fence" && status == 3 && table == 42) return "injected fence error";
        basalt::platform::hard_exit(3);
    };
    upload_residency_or_stop(0, &table, put, describe);
    if (argc != 1 || calls != 1 || table != 42) return 4;
    for (const char* fault : {"copy", "fence"})
        if (basalt::platform::spawn_and_wait({argv[0], fault}) != 1) return 5;
    std::puts("residency_upload_guard_test: PASS");
    return 0;
}
