#include "run.hpp"
#include "mmq_gpu_timeline.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/system.hpp"
#include <algorithm>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::publish_route(int64_t layer) {
    if (!route_snapshot.counts) return true;
    const size_t stride = (size_t) g.n_expert, offset = (size_t) layer * stride;
    route_snapshot.possibly_dma = true;
    if (cudaMemcpyAsync(route_snapshot.counts + offset, m.hist + offset, stride * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
        err = "prefill: could not read routing counts";
        return false;
    }
    if (cudaEventRecord(route_snapshot.ready[(size_t) layer], cs) != cudaSuccess) {
        err = "prefill: could not record routing readiness";
        route_snapshot.drain();  // only a successful stream drain releases the host row
        return false;
    }
    route_snapshot.recorded.store(layer, std::memory_order_release);
    return true;
}

namespace {
bool checked(cudaError_t status, const char* operation, std::string& error) {
    if (status == cudaSuccess) return true;
    error = std::string("prefill: expert ") + operation + ": " + cudaGetErrorString(status);
    return false;
}
}  // namespace

bool Prefill::Run::Chunk::wait_copy(int sl, cudaStream_t stream) {
    return checked(cudaStreamWaitEvent(stream, m.copied[sl], 0), "copy wait", err);
}

bool Prefill::Run::Chunk::record_used(int sl, cudaStream_t stream) {
    return checked(cudaEventRecord(m.used[sl], stream), "slot release", err);
}

bool Prefill::Run::Chunk::stage(int sl, const StreamEntry& en, size_t bytes, bool skip, std::string& error) {
    auto* const sample = MmqGpuTimeline::copy_sample;
    const auto copy_checked = [&](cudaError_t status, const char* operation) {
        if (status != cudaSuccess && m.stager) {
            m.stager->note_copy_error(m.copy, status);
            // A retained slot has a device event dependency even without armed host DMA.
            if (en.reuse) {
                m.stager->latch_error(status);
                if (stage_reuse) stage_reuse->invalidate();
            }
        }
        return checked(status, operation, error);
    };
    if (sample) {
        sample->slot_reuse = m.stage_live[sl];
        if (!MmqGpuTimeline::mark(*sample, MmqGpuTimeline::CopyOpen, m.copy, error)) return false;
    }
    if (m.stage_live[sl] &&
        !copy_checked(cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0), "slot wait")) return false;
    if (sample && !MmqGpuTimeline::mark(*sample, MmqGpuTimeline::CopyReady, m.copy, error)) return false;
    if (!skip) {
        uint8_t* dst = m.stage_dev[sl];
        if (en.pdev) {
            if (peer_async) m.peer_stage.copy(dst, en.pdev, bytes, m.copy);
            else if (!copy_checked(cudaMemcpyPeerAsync(dst, m.device, en.pdev, remote_device, bytes, m.copy),
                                   "peer copy")) return false;
        } else {
            const uint8_t* src = en.blob;
            if (en.job >= 0 && !checked(m.stager->wait(en.job, src, &a_stop), "host buffer readiness", error)) return false;
            if (en.job >= 0) m.stager->arm_copy(m.copy);
            if (!copy_checked(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, m.copy), "upload")) return false;
            if (en.job >= 0 && !checked(m.stager->issued_one(en.job, m.copy), "host buffer release", error)) return false;
        }
    }
    // Even a skipped copy must preserve the ring dependency.
    if (!copy_checked(cudaEventRecord(m.copied[sl], m.copy), "copy event")) return false;
    m.stage_live[sl] = true;
    if (sample && !MmqGpuTimeline::mark(*sample, MmqGpuTimeline::Copy, m.copy, error)) return false;
    return true;
}

int Prefill::Run::Chunk::slot_for(size_t idx) const {
    return FusedStageReuse::slot_for(idx, m.ring, stage_reuse_active);
}

void Prefill::Run::Chunk::confirm_stage_reuse() {
    if (!stage_reuse) return;
    if (!stage_reuse_active || !stage_reuse_candidate || stage_reuse_key_count != (size_t) FusedStageReuse::kSticky) {
        stage_reuse->invalidate();
        return;
    }
    stage_reuse->commit(stage_reuse_keys, (int) stage_reuse_key_count);
    ++stage_reuse->active_chunks;
    for (size_t i = 0; i < stage_reuse_key_count; ++i) {
        if (!seq[i].reuse) continue;
        ++stage_reuse->hits;
        stage_reuse->upload_bytes_saved += stage_reuse_keys[i].bytes;
    }
}

bool Prefill::Run::Chunk::start_stream() {
    // Measured on a Windows 11 WDDM box (RTX 5060 Ti 16 GB on PCIe 3.0, CUDA 13.3): every per-layer
    // host readback of the routing counts costs ~32 ms regardless of the stream it rides on - D2H alone
    // with no events (6808 ms), events removed or not, on the compute stream or a side stream waiting
    // only the routing mark (6827 ms). 48 layers = ~1.5 s per chunk: prefill 5131 ms -> 6816 ms, and
    // the copies the snapshot saves cannot repay that. The same driver model batches submissions
    // wherever the platform layer reports that device memory pages out to system memory (Windows
    // and WSL2), so a readback in the middle of a working queue serializes it there and the
    // snapshot stays off until a cheaper host view of routing exists; elsewhere the flag is false
    // and the snapshot path runs unchanged.
    const bool readbacks_stall = basalt::platform::gpu_memory_pages();
    if (stream_all && first_stage && single_chunk && LB == 0 && LE == g.n_layers && !ppc && m.hist_on
        && !readbacks_stall) {
        const size_t bytes = (size_t) g.n_layers * g.n_expert * sizeof(uint32_t);
        route_snapshot.stream = cs;
        uint32_t* counts = nullptr;
        if (cudaMallocHost((void**) &counts, bytes) == cudaSuccess) {
            route_snapshot.ready.resize((size_t) g.n_layers, nullptr);
            bool ready = true;
            for (cudaEvent_t& event : route_snapshot.ready) {
                if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
                    ready = false;
                    break;
                }
            }
            // A missing hint leaves the original streaming path available.
            if (ready) route_snapshot.counts = counts;
            else cudaFreeHost(counts);
        }
    }
    if (stream_all) {
        seq_start.assign((size_t) g.n_layers + 1, 0);
        if (m.tp_sync != nullptr) {   // tensor mode: every expert half stays in VRAM
            if (stage_reuse) stage_reuse->invalidate();
            return true;
        }
        stage_reuse_active = false;
        stage_reuse_candidate = false;
        stage_reuse_key_count = 0;
        // 32/256 grouped fused-native retention. It is active only for a fresh, full 4096 chunk of one
        // exact layer group, with the original 256-slot ring and no alternate expert path.
        bool deferred_jobs = false;
        if (stage_reuse) {
            bool all_fused = true;
            for (int64_t l = c_lb; l < c_le; ++l)
                if (!fused_nat_layer(l)) { all_fused = false; break; }
            const bool scope_ok =
                stage_reuse->scope_matches(m.src, &lay0, &g, c_lb, c_le, m.ring) &&
                m.ring == FusedStageReuse::kRing && m.T == 4096 && T == 4096 && pos0 == 0 &&
                g.n_layers == 40 && g.n_expert == 256 &&
                m.stager != nullptr && m.src != nullptr && m.host_res != nullptr && m.cache != nullptr &&
                m.tp_sync == nullptr && m.pp == nullptr && m.ring_peer == nullptr && m.remote_res == nullptr &&
                m.remote_cache == nullptr && m.remote_dev < 0 && !expert_steps && owner.adapter_ < 0 &&
                owner.df_layers_.empty() && owner.df_taps_ == nullptr && owner.embd_rows == nullptr &&
                !owner.on_stage_chunk && !owner.keep_last_ &&
                !owner.beside_ && owner.next_ == nullptr;
            deferred_jobs = scope_ok && all_fused;
            if (!deferred_jobs) stage_reuse->invalidate();
        }
        std::vector<Stager::Job> js;
        for (int64_t l = c_lb; l < c_le; ++l) {
            seq_start[(size_t) l] = seq.size();
            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                if (ppc && ppc->peer && ppc->peer->has(l, e)) continue;   // multi-GPU: computed on (or read from) the peer
                if (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e)) {   // no host copy: from the peer
                    seq.push_back({(int32_t) l, e, nullptr, -1, m.ring_peer->slot_ptr(l, e), false});
                    continue;
                }
                if (const uint8_t* rp = remote_blob(l, e)) {   // no pinned host copy: from the other card's cache
                    seq.push_back({(int32_t) l, e, nullptr, -1, rp, false});
                    continue;
                }
                const uint8_t* b = m.src->blob(l, e);
                if (!b) { err = "prefill: expert source has no blob"; return false; }
                int job = -1;
                if (!deferred_jobs && !m.src->pinned(l, e)) {
                    job = (int) js.size();
                    js.push_back(make_job(*m.src, l, e, b, (size_t) lay0.blob_size(l, e)));
                }
                seq.push_back({(int32_t) l, e, b, job, nullptr, false});
            }
        }
        for (int64_t l = c_le; l <= g.n_layers; ++l) {
            seq_start[(size_t) l] = seq.size();
        }

        if (deferred_jobs) {
            if (seq.size() >= (size_t) FusedStageReuse::kSticky) {
                stage_reuse_active = true;
                stage_reuse_key_count = (size_t) FusedStageReuse::kSticky;
                bool keys_ok = true;
                for (size_t i = 0; i < stage_reuse_key_count; ++i) {
                    const StreamEntry& en = seq[i];
                    if (en.pdev != nullptr || en.blob == nullptr) { keys_ok = false; break; }
                    FusedStageReuse::Key key;
                    key.layer = en.l;
                    key.expert = en.e;
                    key.blob = en.blob;
                    key.source = m.src;
                    key.layout = &lay0;
                    key.geometry = &g;
                    key.bytes = (size_t) lay0.blob_size(en.l, en.e);
                    key.slot = slot_for(i);
                    key.stage = m.stage_dev[key.slot];
                    stage_reuse_keys[i] = key;
                }
                if (!keys_ok) {
                    stage_reuse_active = false;
                    stage_reuse->invalidate();
                } else {
                    stage_reuse_candidate = true;
                    if (stage_reuse->valid) {
                        bool all_match = true;
                        for (size_t i = 0; i < stage_reuse_key_count; ++i) {
                            if (!stage_reuse->matches(i, stage_reuse_keys[i]) ||
                                !m.stage_live[stage_reuse_keys[i].slot]) {
                                all_match = false;
                                break;
                            }
                        }
                        if (!all_match) stage_reuse->invalidate();
                        else for (size_t i = 0; i < stage_reuse_key_count; ++i) seq[i].reuse = true;
                    }
                }
            } else {
                stage_reuse->invalidate();
            }
        }

        // Host jobs only for entries that will actually copy. Reuse entries keep their exact sequence index/order,
        // map through slot_for() and stage() still records the slot dependency with skip=true.
        if (deferred_jobs) for (size_t idx = 0; idx < seq.size(); ++idx) {
            StreamEntry& en = seq[idx];
            if (en.pdev != nullptr || en.blob == nullptr || en.reuse) continue;
            if (!m.src->pinned(en.l, en.e)) {
                const size_t bytes = (size_t) lay0.blob_size(en.l, en.e);
                en.job = (int) js.size();
                js.push_back(make_job(*m.src, en.l, en.e, en.blob, bytes));
            }
        }
        if (!checked(m.stager->start(std::move(js)), "host staging start", err)) return false;
    } else if (stage_reuse) {
        stage_reuse->invalidate();
    }
    chunk_stager_done.st = stream_all ? m.stager.get() : nullptr;
    peer_async = remote_device >= 0 && m.peer_stage.setup(remote_device, (size_t) MAXBLOB());
    if (threaded_issue) {
        const size_t issue_depth = stage_reuse_active ? (size_t) (m.ring - FusedStageReuse::kSticky)
                                                      : (size_t) m.ring;
        issuer = std::thread([this, issue_depth] {
            const core::OnDevice od(m.device);
            PinnedCopyDecision pinned_copy;
            std::string issue_error;
            const auto flush_copy = [&] {
                const cudaError_t e = cudaStreamQuery(m.copy);
                if (e == cudaErrorNotReady || checked(e, "stream query", issue_error)) return true;
                if (m.stager) m.stager->note_copy_error(m.copy, e);
                copies.fail(issue_error);
                return false;
            };
            for (size_t idx = 0; idx < seq.size(); ++idx) {
                if (idx >= a_consumed.load(std::memory_order_acquire) + issue_depth) {
                    if (!flush_copy()) return;
                    while (idx >= a_consumed.load(std::memory_order_acquire) + issue_depth) {
                        if (a_stop.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                    }
                }
                const StreamEntry& en = seq[idx];
                const int sl = slot_for(idx);
                const auto th = Clock::now();
                const bool skip = en.reuse || pinned_copy.skip(en, route_snapshot.counts != nullptr, m.stage_live[sl],
                    [&] { return cudaEventQuery(m.used[m.used_of[sl]]) == cudaSuccess; },
                    [&] { return route_snapshot.recorded.load(std::memory_order_acquire); },
                    [&](int32_t layer) -> const uint32_t* {
                        if (cudaEventQuery(route_snapshot.ready[(size_t) layer]) != cudaSuccess) return nullptr;
                        return route_snapshot.counts + (size_t) layer * g.n_expert;
                    });
                const size_t bytes = (size_t) lay0.blob_size(en.l, en.e);
                if (!stage(sl, en, bytes, skip, issue_error)) {
                    copies.fail(issue_error);
                    return;
                }
                if (!skip && en.job < 0) ++iss_dma;
                // Flush the copy stream periodically so queued copies and their events reach the compute stream.
                if (((idx & 15) == 15 || idx + 1 == seq.size() || en.job >= 0) && !flush_copy()) return;
                iss_ms += ms_since(th);
                if (!skip) ++iss_streamed;
                copies.publish(idx + 1);
            }
        });
    }
    return true;
}

}  // namespace basalt::prefill
