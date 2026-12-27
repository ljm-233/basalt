// src/models/qwen4exp/kernels/kv_disk_raw.cuh - raw FP16 and packed NVFP4 block transfers for the kv-disk resolve kernels.
#pragma once

#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"

namespace basalt::kernels::kv_disk_raw {

__device__ __forceinline__ void copy_run(void* dst, const void* src, int bytes) {
    uint4* d = reinterpret_cast<uint4*>(dst);
    const uint4* s = reinterpret_cast<const uint4*>(src);
    const int n = bytes >> 4;
    for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) d[i] = s[i];
}

// FP16 and NVFP4 both carry complete K and V planes, with no separate scale table.
template <class Pool>
__device__ __forceinline__ uint8_t* plane_at(const Pool& p, bool value, int64_t block, const KvDiskDev& d) {
    const uint8_t* ptr = d.fmt == kKvQ4 ? (value ? p.v_q4 : p.k_q4)
                                       : reinterpret_cast<const uint8_t*>(value ? p.v_pool : p.k_pool);
    return const_cast<uint8_t*>(ptr) + block * d.half_code_bytes;
}

// Ring hit: host ring block `rblk` -> resident slot `dslot`.
__device__ __forceinline__ void ring_copy(QsaAttnPools slots, KvHostPools host, int64_t rblk, int64_t dslot,
                                          const KvDiskDev& d) {
    const uint8_t* hk = plane_at(host, false, rblk, d);
    const uint8_t* hv = plane_at(host, true, rblk, d);
    copy_run(plane_at(slots, false, dslot, d), hk, d.half_code_bytes);
    copy_run(plane_at(slots, true, dslot, d), hv, d.half_code_bytes);
}

// Staging miss: packed staging block `src` -> resident slot `dslot`.
__device__ __forceinline__ void staging_to_slot(QsaAttnPools slots, int64_t dslot, const uint8_t* src,
                                                const KvDiskDev& d) {
    copy_run(plane_at(slots, false, dslot, d), src, d.half_code_bytes);
    copy_run(plane_at(slots, true, dslot, d), src + d.half_code_bytes, d.half_code_bytes);
}

// Stage pack: stage block `sslot` -> packed staging block `dst`.
__device__ __forceinline__ void stage_to_packed(const QsaAttnPools& stage, int64_t sslot, uint8_t* dst,
                                                const KvDiskDev& d) {
    const uint8_t* kp = plane_at(stage, false, sslot, d);
    const uint8_t* vp = plane_at(stage, true, sslot, d);
    copy_run(dst, kp, d.half_code_bytes);
    copy_run(dst + d.half_code_bytes, vp, d.half_code_bytes);
}

// Stage unpack: packed staging block `src` -> stage block `sslot`.
__device__ __forceinline__ void packed_to_stage(QsaAttnPools stage, int64_t sslot, const uint8_t* src,
                                                const KvDiskDev& d) {
    copy_run(plane_at(stage, false, sslot, d), src, d.half_code_bytes);
    copy_run(plane_at(stage, true, sslot, d), src + d.half_code_bytes, d.half_code_bytes);
}

}  // namespace basalt::kernels::kv_disk_raw
