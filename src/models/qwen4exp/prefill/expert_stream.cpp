#include "experts.hpp"
#include "mmq_wait_diag.hpp"
#include "mmq_ready_lookahead.hpp"
#include "mmq_gpu_timeline.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <utility>
#include <vector>

namespace basalt::prefill {
using namespace detail;

// set_ring_remote: an expert with no pinned host copy that the other card's cache holds (its blob there), or null
const uint8_t* Prefill::Run::remote_blob(int64_t l, int32_t e) {
    if (m.remote_res == nullptr || m.src == nullptr || m.src->pinned(l, e)) return nullptr;
    const int32_t s = m.remote_res[(size_t) l * m.g->n_expert + e];
    return s >= 0 ? m.remote_cache->device_slot(s) : nullptr;
}

const uint8_t* Prefill::Run::Chunk::Experts::Group::other_card(int32_t e) {
    // --peer-exclusive: an expert only the peer holds has no host copy.  It is copied from the peer's
    // memory into a staging slot; so is one set_ring_remote's card holds without a pinned host copy.
    // The blob on the other card, or null.
    if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) return nullptr;
    if (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e))
        return m.ring_peer->slot_ptr(l, e);
    return remote_blob(l, e);
}

// Stage ahead: the copy stream moves blobs host -> device while the compute stream works.
bool Prefill::Run::Chunk::Experts::Group::start_staging() {
    stage_of.assign(order.size(), -1);
    // the unpinned ones are copied to pinned buffers by the stager's threads, in this order
    job_of.assign(order.size(), -1);
    if (!stream_all) {
        std::vector<Stager::Job> js;
        for (size_t j = 0; j < order.size(); ++j) {
            const int32_t e = order[j];
            if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
            if (other_card(e) != nullptr) continue;
            if (m.src->pinned(l, e)) continue;
            job_of[j] = (int) js.size();
            const uint8_t* b = m.src->blob(l, e);
            if (!b) { err = "prefill: expert source has no blob"; return false; }
            js.push_back(make_job(*m.src, l, e, b, (size_t) lay.blob_size(l, e)));
        }
        if (auto* p = mmq_diag::active) {
            const auto& profile = m.stager->wait_profile;
            if (!profile.enabled) p->reason |= mmq_diag::no_profile;
            p->jobs = js.size();
            p->gen = uint32_t(m.stager->gen + 1u);
            p->fallback0 = profile.producer[(size_t) StagerProducerKind::Pread].fallback.load(std::memory_order_relaxed);
        }
        if (const cudaError_t e = m.stager->start(std::move(js)); e != cudaSuccess) {
            err = std::string("prefill: expert host staging start: ") + cudaGetErrorString(e);
            return false;
        }
    }
    stager_done.st = stream_all ? nullptr : m.stager.get();
    return true;
}

bool Prefill::Run::Chunk::Experts::Group::stage_one(size_t j) {
    const int32_t e = order[j];
    const bool resident = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
    if (resident) return true;
    if (ahead_n > 0 && m.ahead_layer[l & 1] == l && m.ahead_slot[l & 1][(size_t) e] >= 0) {
        stage_of[j] = m.ahead_slot[l & 1][(size_t) e];   // copied ahead of the routing
        return true;
    }
    const int sl = stage_next;
    stage_next = (stage_next + 1) % STAGE;
    const auto th = Clock::now();
    const uint8_t* via = other_card(e);
    const bool pinned = via == nullptr && m.src->pinned(l, e);
    const uint8_t* b = pinned ? m.src->blob(l, e) : nullptr;
    if (pinned && !b) { err = "prefill: expert source has no blob"; return false; }
    const size_t ebytes = (size_t) lay.blob_size(l, e);
    const int job = via || pinned ? -1 : job_of[j];
    if (!experts.chunk.stage(sl, {(int32_t) l, e, b, job, via}, ebytes, false, err)) return false;
    if (job < 0) ++owner.stats_.experts_dma;
    stage_of[j] = sl;
    owner.stats_.ms_experts_host += ms_since(th);
    ++owner.stats_.experts_streamed;
    return true;
}

bool Prefill::Run::Chunk::Experts::Group::walk() {
    for (int i = 0; i < DQ; ++i) m.dq_of[i] = -1;   // the ring's contents are this layer's
    if (!stream_all) {
        size_t staged = 0;
        // staged this far ahead, a slot is copied into again only after the group that read it
        const size_t lookahead = STAGE - MMQ_GROUP - 1;
        static_assert(STAGE == 2 * MMQ_GROUP && MMQ_GROUP == mmq_diag::width);
        auto* const part = mmq_diag::active;
        std::optional<mmq_diag::Meter> meter;
        const auto snap = [&]() noexcept {
            const auto& st = *m.stager;
            const auto& r = st.wait_profile.stats[(size_t) StagerWaitKind::Ready];
            return mmq_diag::Snap{st.head.load(std::memory_order_acquire),
                                  (mmq_diag::U) st.issued.load(std::memory_order_acquire),
                                  r.count.load(std::memory_order_relaxed), r.wall_ns.load(std::memory_order_relaxed)};
        };
        if (part && !part->reason) {
            if (!in_place || mx8_l || mmq_gt != GGML_TYPE_IQ3_XXS || mmq_ut != GGML_TYPE_IQ3_XXS ||
                mmq_dt != GGML_TYPE_IQ4_NL || chunk.expert_steps || m.tp_sync || ppc || m.ring_peer ||
                m.remote_res || !order_peer.empty() || rows_cpu || n_cpu || cpu_fut.valid() || rows_local != T * K ||
                !first_stage || LB != 0 || LE != g.n_layers || chunk.c_lb != LB || chunk.c_le != LE || ss.kv_disk) {
                part->reason |= mmq_diag::unsupported;
            } else if (part->jobs) {
                const mmq_diag::Meter start{snap(), part->jobs};
                if (!start.fresh(part->gen) ||
                    m.stager->jobs.size() != part->jobs || m.stager->kRing <= 0 ||
                    m.stager->pinned.size() != (size_t) m.stager->kRing)
                    part->reason |= mmq_diag::inconsistent;
                else
                    meter.emplace(start);
            }
        }
        static const bool ready_ahead_requested = core::exp_flag("mmq_ready_lookahead") == 1;
        static const bool required_first = core::exp_flag("mmq_required_first") == 1;
        auto* const gpu_timeline = MmqGpuTimeline::active;
        bool ready_ahead = (ready_ahead_requested || gpu_timeline) && in_place && !mx8_l &&
            mmq_gt == GGML_TYPE_IQ3_XXS && mmq_ut == GGML_TYPE_IQ3_XXS && mmq_dt == GGML_TYPE_IQ4_NL &&
            !chunk.expert_steps && !m.tp_sync && !ppc && !m.ring_peer && !m.remote_res && order_peer.empty() &&
            !rows_cpu && !n_cpu && !cpu_fut.valid() && rows_local == T * K && first_stage && LB == 0 &&
            LE == g.n_layers && chunk.c_lb == LB && chunk.c_le == LE && !ss.kv_disk &&
            g.n_layers == 40 && g.n_expert == 256 && m.stager && m.stager->ready_wait && m.host_res && m.cache;
        uint32_t ready_gen = 0;
        if (ready_ahead) {
            const auto& st = *m.stager;
            const auto head = st.head.load(std::memory_order_acquire);
            ready_gen = uint32_t(head >> 32);
            size_t jobs = 0;
            const bool current_ahead = ahead_n > 0 && m.ahead_layer[l & 1] == l;
            const auto& ahead_slots = m.ahead_slot[l & 1];
            // Reject mixed/pinned/peer staging and empty starts; their original walk remains unchanged.
            for (size_t j = 0; ready_ahead && j < order.size(); ++j) {
                if (!mmq_ahead_mapping_clear(current_ahead, ahead_slots.data(), ahead_slots.size(), (size_t) order[j])) {
                    ready_ahead = false;
                    break; // an actual earlier copy uses a distinct slot; retain original walk
                }
                const int job = job_of[j];
                if (job < 0) {
                    ready_ahead = m.host_res[(size_t) l * m.g->n_expert + order[j]] >= 0;
                } else {
                    ready_ahead = st.kRing > 0 && (size_t) job == jobs && jobs < st.jobs.size() &&
                        jobs < st.ready_cap && st.jobs[jobs].fd >= 0 &&
                        (size_t) (job % st.kRing) < st.pinned.size() && st.pinned[job % st.kRing];
                    ++jobs;
                }
            }
            ready_ahead = ready_ahead && st.ready && ready_gen == st.gen && jobs > 0 && jobs == st.jobs.size() &&
                jobs == ((head >> 16) & 0xffffu) && st.issued.load(std::memory_order_acquire) == 0;
            if (ready_ahead && ready_ahead_requested) {
                static std::atomic<bool> announced{false};
                if (!announced.exchange(true, std::memory_order_relaxed))
                    basalt::log::info("basalt prefill", "MMQ ready lookahead: active on eligible native in-place path");
                if (required_first) {
                    static std::atomic<bool> first_announced{false};
                    if (!first_announced.exchange(true, std::memory_order_relaxed))
                        basalt::log::info("basalt prefill", "MMQ required-first: active on eligible native in-place path");
                }
            }
        }
        // Reserve all eligible group descriptors before lookahead can issue a later group's copy.
        std::array<MmqGpuTimeline::Sample*, 16> timeline{};
        if (ready_ahead && gpu_timeline && order.size() <= timeline.size() * MMQ_GROUP) {
            for (size_t first = 0; first < order.size(); first += MMQ_GROUP) {
                int last_file = -1;
                for (size_t j = first; j < std::min(order.size(), first + MMQ_GROUP); ++j)
                    if (job_of[j] >= 0) last_file = (int) j;
                timeline[first / MMQ_GROUP] = gpu_timeline->reserve(p0, l, first / MMQ_GROUP, last_file);
            }
        }
        ready_ahead = ready_ahead && ready_ahead_requested;
        const auto sample_at = [&](size_t j) -> MmqGpuTimeline::Sample* {
            const size_t g = j / MMQ_GROUP;
            return g < timeline.size() ? timeline[g] : nullptr;
        };
        const auto timeline_ready = [&](size_t j) {
            auto* s = sample_at(j);
            if (!s || ((j + 1) % MMQ_GROUP && j + 1 != order.size())) return true;
            s->host_ready = StagerWaitProfile::wall_now();
            return MmqGpuTimeline::mark(*s, MmqGpuTimeline::Ready, m.cs, err);
        };
        const auto before_compute = [&](size_t j) noexcept {
            if (meter && ((j + 1) % MMQ_GROUP == 0 || j + 1 == order.size())) {
                meter->sample(snap(), false);
                meter->close(StagerWaitProfile::wall_now());
            }
        };
        for (size_t j = 0; j < order.size(); ++j) {
            if (meter && j % MMQ_GROUP == 0) meter->open(StagerWaitProfile::wall_now());
            if (auto* s = sample_at(j); s && j % MMQ_GROUP == 0) {
                s->host_begin = StagerWaitProfile::wall_now();
                if (!MmqGpuTimeline::mark(*s, MmqGpuTimeline::Open, m.cs, err)) return false;
            }
            while (staged < order.size() && staged <= j + lookahead) {
                if (ready_ahead && mmq_ahead_future(j, staged, MMQ_GROUP)) {
                    const auto& st = *m.stager;
                    if (const cudaError_t e = st.status(&a_stop); e != cudaSuccess) {
                        err = std::string("prefill: expert host buffer readiness: ") + cudaGetErrorString(e);
                        return false;
                    }
                    if (uint32_t(st.head.load(std::memory_order_acquire) >> 32) != ready_gen) {
                        err = "prefill: expert staging generation changed during the MMQ walk";
                        return false;
                    }
                    const int job = job_of[staged];
                    const int state = job >= 0 ? st.ready[(size_t) job].load(std::memory_order_acquire) : kStagerReadyReady;
                    if (!mmq_ahead_admit_future(required_first, state))
                        break; // current group goes first; future may overlap only after submission in priority mode
                }
                auto* s = sample_at(staged);
                if (s && s->last_file == (int) staged) {
                    MmqGpuTimeline::CopyBind bind(s);
                    if (!stage_one(staged)) return false;
                } else if (!stage_one(staged)) return false;
                if (meter) {
                    const int job = job_of[staged];
                    const auto& st = *m.stager;
                    const bool file = job >= 0 && (size_t) job < st.jobs.size() && st.jobs[job].fd >= 0;
                    if (job >= 0 && stage_of[staged] >= STAGE) meter->valid = false;
                    meter->staged(job, stage_of[staged], file && st.pinned[job % st.kRing]);
                }
                ++staged;
            }
            if (meter && j % MMQ_GROUP == 0) meter->sample(snap(), true);
            const int32_t e = order[j];
            if (stage_of[j] < 0) {
                ++owner.stats_.experts_resident;
                const int32_t rs = m.host_res ? m.host_res[(size_t) l * m.g->n_expert + e] : -1;
                // no slot and no peer: null, which compute() refuses (not a call through a null ring_peer)
                const uint8_t* bd = rs >= 0 && m.cache ? m.cache->device_slot(rs)
                                    : m.ring_peer      ? m.ring_peer->slot_ptr(l, e) : nullptr;
                before_compute(j);
                if (!timeline_ready(j) || !compute(j, bd, -1)) return false;
            } else {
                if (!experts.chunk.wait_copy(stage_of[j])) return false;
                before_compute(j);
                if (!timeline_ready(j) || !compute(j, m.stage_dev[stage_of[j]], stage_of[j])) return false;
            }
            if (auto* s = sample_at(j); s && ((j + 1) % MMQ_GROUP == 0 || j + 1 == order.size()))
                if (!MmqGpuTimeline::mark(*s, MmqGpuTimeline::Done, m.cs, err)) return false;
        }
        if (meter) {
            const auto& p = m.stager->wait_profile.producer[(size_t) StagerProducerKind::Pread];
            if (m.stager->status(&a_stop) != cudaSuccess) part->reason |= mmq_diag::incomplete;
            meter->accept(*part, order.size(), p.fallback.load(std::memory_order_relaxed));
        } else if (part && !part->reason) {
            // An empty start leaves the previous generation intact.
            if (stage_next || std::any_of(stage_of.begin(), stage_of.end(), [](int s) { return s >= 0; }))
                ++part->mixed;
            else ++part->empty;
        }
    } else {
        // the streamed walk: this layer's entries [k, kend) in id order; an entry the routing did not
        // pick only gives its slot back
        size_t k = seq_start[(size_t) l];
        const size_t kend = seq_start[(size_t) l + 1];
        auto release_to = [&](int32_t e_stop) {
            while (k < kend && seq[k].e < e_stop) {
                if (gg_nslots > 0 && !flush()) return false;
                // The issuer still reads used_of for skipped entries until it publishes their copy.
                if (!wait_issued(k)) return false;
                const int sl = (int) (k % (size_t) m.ring);
                if (!experts.chunk.record_used(sl, m.cs)) return false;
                m.used_of[sl] = sl;
                consumed = ++k;
                give_back(consumed);
            }
            return true;
        };
        for (size_t j = 0; j < order.size(); ++j) {
            const int32_t e = order[j];
            if (!release_to(e)) return false;
            if (k < kend && seq[k].e == e) {
                const int sl = (int) (k % (size_t) m.ring);
                if (!wait_issued(k) || (!group_gather && !experts.chunk.wait_copy(sl))) return false;
                if (!compute(j, m.stage_dev[sl], sl)) return false;
                consumed = ++k;
                if (!group_gather || gg_nslots == 0) give_back(consumed);   // its group was gathered
            } else {
                const bool r0 = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                const uint8_t* bp = r0 ? m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e])
                                       : nullptr;
                if (bp == nullptr) { err = "prefill: an expert is neither resident, streamed nor on the peer"; return false; }
                ++owner.stats_.experts_resident;
                if (!compute(j, bp, -1)) return false;
                if (group_gather && gg_nslots == 0) give_back(consumed);
            }
        }
        if (!release_to(m.g->n_expert)) return false;
    }
    return true;
}

}  // namespace basalt::prefill
