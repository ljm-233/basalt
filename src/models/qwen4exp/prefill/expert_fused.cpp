#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused_iq.hpp"
#include "basalt/core/peer_experts.hpp"
#include <algorithm>
#include <cmath>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::fused_nat_layer(int64_t l) const {
    if (!stream_all || expert_steps || l < 0) return false;
    const auto& lay = lay0;
    if (!lay.native || (size_t) l >= lay.fmt.size()) return false;
    const MmqPlan& mp = mmq_plan();
    if (!mp.any || (size_t) l >= mp.layer.size() || !mp.layer[(size_t) l]) return false;
    const auto& f = lay.fmt[(size_t) l];
    return fused::native_supported(f.gu_type, f.d_type, f.up_type, (int) f.n_embd, (int) f.n_ff);
}

bool Prefill::Run::Chunk::Experts::fused() {
    if (static bool said = false; !said) {
        said = true;
        basalt::log::info("basalt", "prompt experts on the fused int8 kernels");
    }
    // the layer's input to int8 once per token; the rows of each expert from the router's ids
    if (fused_nat) fused::quantize_act_native(m.mixed32(T, m.cs), T, N, m.Xq, m.cs);
    else fused::quantize_act(m.mixed32(T, m.cs), T, N, m.Xq, m.cs);
    fused::group(m.ids, T * K, (int) K, (int) m.g->n_expert, m.GU, m.slot_dev, m.src_dev, m.cs);
    // launches over the experts in id order, each at most kMaxBatch experts of which at most a
    // third of the ring streamed: the next batch's blobs arrive while one computes.  An expert
    // the routing did not pick has no tiles; its ring slot is given back with its batch.
    const size_t per = (size_t) std::max(1, m.ring / 3);
    size_t k = seq_start[(size_t) l];
    const size_t kend = seq_start[(size_t) l + 1];
    FusedWaitProfile* const fw = fused_nat ? chunk.fused_wait : nullptr;
    FusedWaitLayer wait_layer(fw, l, k, kend);
    for (int32_t e = 0; e < m.g->n_expert;) {
        fused::Batch b;
        b.e0 = e;
        const size_t k0 = k;
        for (; e < m.g->n_expert && e - b.e0 < fused::kMaxBatch; ++e) {
            if (k < kend && seq[k].e == e) {
                if (k - k0 == per) break;
                b.blob[e - b.e0] = m.stage_dev[chunk.slot_for(k)];
                ++k;
            } else {                  // not streamed: resident (the walk streams all others)
                const int32_t rs = m.host_res ? m.host_res[(size_t) l * m.g->n_expert + e] : -1;
                if (rs < 0) {
                    err = "prefill: an expert is neither resident nor streamed";
                    return false;
                }
                b.blob[e - b.e0] = m.cache->device_slot(rs);
                if (b.blob[e - b.e0] == nullptr) {
                    err = "prefill: a resident expert's slot is past the expert cache's live end";
                    return false;
                }
                // counted whether routed or not (the routing stays on the GPU): at a streamed
                // chunk's size (>= 1024 tokens x 10 of 512) nearly every expert is routed
                ++owner.stats_.experts_resident;
            }
        }
        b.e1 = e;
        if (k > k0) {
            // one copy stream, in order: the batch's last blob covers the others
            FusedWaitGpuProfile* const gpu = fw ? chunk.fused_wait_gpu : nullptr;
            FusedWaitGpuProfile::Entry* sample = nullptr;
            if (gpu && fw->valid && !fw->had_batch && l == chunk.c_lb && k-k0 > 32)
                sample = gpu->choose(chunk.p0,l,k0,k,fw->current.first_chunk);
            const auto mark = [&](unsigned phase) {
                if (!sample) return true;
                const auto r=gpu->mark(*sample,phase,m.cs);
                if (r==cudaSuccess) return true;
                err=std::string("prefill: fused timing event record: ")+cudaGetErrorString(r);
                return false;
            };
            if (sample && !mark(0)) return false;
            if (fw) {
                const uint64_t t0 = FusedWaitProfile::wall_now();
                const bool issued = wait_issued(k - 1);
                const uint64_t t1 = FusedWaitProfile::wall_now();
                fw->wait(l, b.e0, b.e1, k0, k, t0, t1, issued);
                if (!issued) return false;
                if (sample) sample->host_ns=t1>=t0?t1-t0:0;
            } else if (!wait_issued(k - 1)) {
                return false;
            }
            if (sample && !mark(1)) return false;
            if (!chunk.wait_copy(chunk.slot_for(k - 1))) return false;
            if (sample && !mark(2)) return false;
        }
        if (fused_nat) {
            const auto& f = lay.fmt[(size_t) l];
            const fused::NativeGeom ng{f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off, f.up_type,
                                       f.up_row, (int) f.n_embd, (int) f.n_ff};
            fused::experts_native(b, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H,
                                  m.Dm, m.cs);
        } else {
            fused::experts(b, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
        }
        for (size_t kk = k0; kk < k; ++kk) {
            const int sl = chunk.slot_for(kk);
            if (!chunk.record_used(sl, m.cs)) return false;
            m.used_of[sl] = sl;
        }
        if (k > k0) {
            consumed = k;
            give_back(consumed);
        }
    }
    wait_layer.succeed();
    return true;
}

}  // namespace basalt::prefill
