// A retained event can fail before any new host staging DMA is armed. Exercise the actual stage() error path.
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "models/qwen4exp/prefill/run.hpp"
#include <cstdio>

namespace basalt::prefill {
struct PrefillCancelStreamSyncTest {
    static bool reuse_event_failure() {
        core::ModelGeometry g;
        core::SessionState ss;
        Prefill pf;
        auto& m = *pf.impl_;
        m.device = 0; m.g = &g; m.ss = &ss; m.T = 4096; m.ring = 256;
        if (cudaStreamCreateWithFlags(&m.cs, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&m.copy, cudaStreamNonBlocking) != cudaSuccess) return false;
        const cudaStream_t cs = m.cs;
        m.stager = std::make_unique<Stager>();
        m.stager->device = 0;
        constexpr int slot = 224;
        if (cudaEventCreateWithFlags(&m.used[slot], cudaEventDisableTiming) != cudaSuccess) return false;
        if (cudaEventRecord(m.used[slot], cs) != cudaSuccess) return false;
        m.stage_live[slot] = true; m.used_of[slot] = slot;
        // Null copied event causes a synchronous CUDA API error, not an invalid GPU memory access.
        m.copied[slot] = nullptr;
        std::string err;
        int64_t token = 0;
        bool ok = false;
        {
            Prefill::Run run(pf, &token, 1, 0, err);
            Prefill::Run::Chunk chunk(run, 0);
            FusedStageReuse retained;
            retained.configure(nullptr, &chunk.lay0, &g, 0, 4, 256);
            std::array<FusedStageReuse::Key, FusedStageReuse::kSticky> keys{};
            retained.commit(keys, FusedStageReuse::kSticky);
            chunk.stage_reuse = &retained;
            const detail::StreamEntry en{0, 0, nullptr, -1, nullptr, true};
            const bool unarmed = !m.stager->armed_copy() && m.stager->first_error() == cudaSuccess;
            const bool rejected = !chunk.stage(slot, en, 0, true, err);
            (void) cudaGetLastError();
            const bool latched = m.stager->first_error() != cudaSuccess && m.stager->guarded_drain();
            const bool no_commit = !chunk.finish_staging() && !retained.valid;
            const bool drained = cudaStreamSynchronize(cs) == cudaSuccess && m.stager->sync_copy(m.copy) == cudaSuccess;
            const bool poisoned = m.stager->start({}) != cudaSuccess;
            FusedStageReuse next;
            next.configure(nullptr, &chunk.lay0, &g, 0, 4, 256);
            ok = unarmed && rejected && latched && no_commit && drained && poisoned && !next.valid;
            std::printf("unarmed=%d rejected=%d latched=%d no_commit=%d drained=%d poisoned=%d next_cold=%d\n",
                        unarmed, rejected, latched, no_commit, drained, poisoned, !next.valid);
        }
        pf.reset();
        cudaStreamDestroy(cs);
        return ok;
    }
};
}
int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    if (cudaSetDevice(0) != cudaSuccess) return 77;
    return basalt::prefill::PrefillCancelStreamSyncTest::reuse_event_failure() ? 0 : 1;
}
