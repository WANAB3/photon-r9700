/* photon_r4d_kernels.hip -- RDNA4 (gfx1201) zero-LDS, zero-spill Wave32 HIP kernels for PHOTON-R4D v1.1.0.
 *
 * RDNA4 optimizations (incorporating gfx1201 techniques from r9700x2-extreme):
 *   - Zero-LDS, zero-barrier register-direct Wave32 attention (photon_two_tier_attn_k):
 *       * bf16 / kv_photon: 128-bit uint4 coalesced loads (8 dims/lane)
 *       * i8 (516 B rows, 4-B aligned): dual aligned 32-bit loads + shared scale dword
 *       * i4r (260 B rows, 4-B aligned): single aligned 32-bit nibble dword load + shared scale dword
 *   - 1-step software prefetch overlapping Tier-2 kv_photon loads with FMA + hardware exp2f (v_exp_f32)
 *   - RDNA4 LDS-only barrier (r4d_lds_barrier) in AABB reduction & radix Top-K (no global VMEM stall)
 *   - Register-cached sortable keys in photon_topk_select_k (up to 4096 blocks = 256K ctx, 0 global re-reads)
 *   - Vectorized 1-wave (32-thread) photon_kv_update_k with 128-bit uint4 BF16 stores
 *   - Compile-time unrolled template<int QCNT>: 0 B private stack spill across all kernels
 *   - Supports gqa <= 8 (gqa=6 Qwen3.8-Flash-Next & gqa=8 Qwen4-35B-A3B), HIP-graph-replay safe
 */
#include "photon_r4d.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

constexpr int64_t kPhotonScratchBytes = 36ll * 1024ll * 1024ll;
constexpr float   kLog2E = 1.44269504088896340736f;

__constant__ uint32_t kI4rSigns[8] = {
    0xa80e5d37u, 0xa09eeca0u, 0x74da0220u, 0x1e739660u,
    0x63a4ec35u, 0x42061f18u, 0x392919a2u, 0xb850ed2eu
};

/* RDNA4 LDS-only workgroup barrier: avoids flushing global VMEM counters. */
__device__ __forceinline__ void r4d_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ uint16_t f32_to_bf16_d(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float f16_to_f32_d(uint16_t h) {
    __half hh = __ushort_as_half(h);
    return __half2float(hh);
}

__device__ __forceinline__ void unpack_bf16x8(uint4 u, float (&out)[8]) {
    out[0] = __uint_as_float(u.x << 16);
    out[1] = __uint_as_float(u.x & 0xffff0000u);
    out[2] = __uint_as_float(u.y << 16);
    out[3] = __uint_as_float(u.y & 0xffff0000u);
    out[4] = __uint_as_float(u.z << 16);
    out[5] = __uint_as_float(u.z & 0xffff0000u);
    out[6] = __uint_as_float(u.w << 16);
    out[7] = __uint_as_float(u.w & 0xffff0000u);
}

__device__ __forceinline__ void load_bf16x8(const uint16_t* base, int lane, float (&out)[8]) {
    const uint4 u = *reinterpret_cast<const uint4*>(base + lane * 8);
    unpack_bf16x8(u, out);
}

__device__ __forceinline__ void store_bf16x8(uint16_t* base, int lane, const float (&v)[8]) {
    uint4 u;
    u.x = (uint32_t)f32_to_bf16_d(v[0]) | ((uint32_t)f32_to_bf16_d(v[1]) << 16);
    u.y = (uint32_t)f32_to_bf16_d(v[2]) | ((uint32_t)f32_to_bf16_d(v[3]) << 16);
    u.z = (uint32_t)f32_to_bf16_d(v[4]) | ((uint32_t)f32_to_bf16_d(v[5]) << 16);
    u.w = (uint32_t)f32_to_bf16_d(v[6]) | ((uint32_t)f32_to_bf16_d(v[7]) << 16);
    *reinterpret_cast<uint4*>(base + lane * 8) = u;
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ void fwht256_wave(float (&v)[8], int lane) {
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b;
        v[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i],     b0 = v[i + 2];
        float a1 = v[i + 1], b1 = v[i + 3];
        v[i] = a0 + b0;     v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = v[i], b = v[i + 4];
        v[i] = a + b;
        v[i + 4] = a - b;
    }
    #pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        const bool hi = (lane & m) != 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float peer = __shfl_xor(v[j], m, 32);
            v[j] = hi ? (peer - v[j]) : (v[j] + peer);
        }
    }
}

__device__ __forceinline__ void flip256_wave(float (&v)[8], int lane) {
    const int e0 = lane * 8;
    const uint32_t bits = (kI4rSigns[e0 >> 5] >> (e0 & 31)) & 0xffu;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t sign_bit = ((bits >> j) & 1u) << 31;
        v[j] = __uint_as_float(__float_as_uint(v[j]) ^ sign_bit);
    }
}

__device__ __forceinline__ void rot256_wave(float (&v)[8], int lane) {
    flip256_wave(v, lane);
    fwht256_wave(v, lane);
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= 0.0625f;
}

__device__ __forceinline__ void unrot256_wave(float (&v)[8], int lane) {
    fwht256_wave(v, lane);
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= 0.0625f;
    flip256_wave(v, lane);
}

/* Alignment-safe coalesced lane-8 KV loader (lane owns dims [lane*8 .. lane*8 + 7]).
 *   RAD_BF16 (1024 B/row): 16-B aligned uint4 loads
 *   RAD_I8   ( 516 B/row):  4-B aligned dual uint32_t loads (516 % 8 == 4 -> safe)
 *   RAD_I4R  ( 260 B/row):  4-B aligned single uint32_t nibble dword load
 */
__device__ __forceinline__ void load_kv_lane8(const uint8_t* row, uint32_t dt, int lane,
                                              float (&k_out)[8], float (&v_out)[8]) {
    if (dt == RAD_BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(row);
        load_bf16x8(p, lane, k_out);
        load_bf16x8(p + PHOTON_HD, lane, v_out);
    } else if (dt == RAD_I8) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(row);
        const uint32_t k0 = p32[lane * 2 + 0];
        const uint32_t k1 = p32[lane * 2 + 1];
        const uint32_t v0 = p32[64 + lane * 2 + 0];
        const uint32_t v1 = p32[64 + lane * 2 + 1];
        const uint32_t sc = p32[128];
        const float ks = f16_to_f32_d((uint16_t)(sc & 0xffffu));
        const float vs = f16_to_f32_d((uint16_t)(sc >> 16));
        k_out[0] = (float)(int8_t)(k0)       * ks;
        k_out[1] = (float)(int8_t)(k0 >> 8)  * ks;
        k_out[2] = (float)(int8_t)(k0 >> 16) * ks;
        k_out[3] = (float)(int8_t)(k0 >> 24) * ks;
        k_out[4] = (float)(int8_t)(k1)       * ks;
        k_out[5] = (float)(int8_t)(k1 >> 8)  * ks;
        k_out[6] = (float)(int8_t)(k1 >> 16) * ks;
        k_out[7] = (float)(int8_t)(k1 >> 24) * ks;
        v_out[0] = (float)(int8_t)(v0)       * vs;
        v_out[1] = (float)(int8_t)(v0 >> 8)  * vs;
        v_out[2] = (float)(int8_t)(v0 >> 16) * vs;
        v_out[3] = (float)(int8_t)(v0 >> 24) * vs;
        v_out[4] = (float)(int8_t)(v1)       * vs;
        v_out[5] = (float)(int8_t)(v1 >> 8)  * vs;
        v_out[6] = (float)(int8_t)(v1 >> 16) * vs;
        v_out[7] = (float)(int8_t)(v1 >> 24) * vs;
    } else { /* RAD_I4R */
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(row);
        const uint32_t kw = p32[lane];
        const uint32_t vw = p32[32 + lane];
        const uint32_t sc = p32[64];
        const float ks = f16_to_f32_d((uint16_t)(sc & 0xffffu));
        const float vs = f16_to_f32_d((uint16_t)(sc >> 16));
        const float k_bias = 0.5f * ks;
        const float v_bias = 0.5f * vs;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int sh = 28 - 4 * j;
            const int kc = (int)((int32_t)(kw << sh) >> 28);
            const int vc = (int)((int32_t)(vw << sh) >> 28);
            k_out[j] = (ks == 0.0f) ? 0.0f : fmaf((float)kc, ks, k_bias);
            v_out[j] = (vs == 0.0f) ? 0.0f : fmaf((float)vc, vs, v_bias);
        }
    }
}

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    if (isnan(f)) return 0u;
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ int find_seq_for_row(const int32_t* cu, int n_seq, int r) {
    for (int s = 0; s < n_seq; ++s) {
        if (r >= cu[s] && r < cu[s + 1]) return s;
    }
    return n_seq - 1;
}

/* ---- Kernel 1: Vectorized Wave32 photon_kv_update_k (C=64 coarse block) ----
 * Grid: (n_seq * n_head_kv, max_blocks_per_step), Block: 32 (1 Wave32, 8 dims/lane).
 */
__global__ void photon_kv_update_k(
    const uint8_t* __restrict__ kv_attn,
    const int32_t* __restrict__ attn_bt,
    const int32_t* __restrict__ seqused,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ photon_bt,
    uint16_t*      __restrict__ kv_photon,
    int n_seq, int n_head_kv, int attn_bs,
    int64_t attn_bt_ld, int64_t photon_bt_ld, int64_t photon_bt_cols,
    int64_t kv_attn_blk_b, int64_t kv_attn_head_b, int64_t kv_attn_slot_b,
    int64_t kv_ph_blk_e, int64_t kv_ph_head_e,
    uint32_t kv_dtype)
{
    const int sh   = (int)blockIdx.x;
    const int s    = sh / n_head_kv;
    const int h    = sh % n_head_kv;
    const int lane = (int)threadIdx.x; /* 0..31 */

    const int L = seqused[s];
    const int q_len = cu_seqlens[s + 1] - cu_seqlens[s];
    if (L <= 0 || q_len <= 0) return;

    int b_start = (L - q_len) / PHOTON_COARSE_BS;
    if (b_start < 0) b_start = 0;
    int b_end = L / PHOTON_COARSE_BS;
    if (b_end > (int)photon_bt_cols) b_end = (int)photon_bt_cols;

    const int b = b_start + (int)blockIdx.y;
    if (b >= b_end) return;

    const int32_t pblock = photon_bt[(int64_t)s * photon_bt_ld + b];
    if (pblock < 0) return;

    float mu[8], m2[8], k_min[8], k_max[8], vb[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        mu[j]    = 0.0f;
        m2[j]    = 0.0f;
        k_min[j] =  3.402823466e+38f;
        k_max[j] = -3.402823466e+38f;
        vb[j]    = 0.0f;
    }

    const int tok0 = b * PHOTON_COARSE_BS;
    const int n_ab = PHOTON_COARSE_BS / attn_bs;
    int t_cnt = 0;
    for (int ab = 0; ab < n_ab; ++ab) {
        const int ab_idx = (tok0 / attn_bs) + ab;
        const int32_t ablock = attn_bt[(int64_t)s * attn_bt_ld + ab_idx];
        const uint8_t* blk_ptr = kv_attn
            + (int64_t)ablock * kv_attn_blk_b
            + (int64_t)h * kv_attn_head_b;
        for (int slot = 0; slot < attn_bs; ++slot) {
            float kv[8], vv[8];
            load_kv_lane8(blk_ptr + (int64_t)slot * kv_attn_slot_b, kv_dtype, lane, kv, vv);
            ++t_cnt;
            const float inv_n = 1.0f / (float)t_cnt;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float dk = kv[j] - mu[j];
                mu[j]    += dk * inv_n;
                m2[j]    += dk * (kv[j] - mu[j]);
                k_min[j]  = fminf(k_min[j], kv[j]);
                k_max[j]  = fmaxf(k_max[j], kv[j]);
                vb[j]    += (vv[j] - vb[j]) * inv_n;
            }
        }
    }

    constexpr float inv64 = 1.0f / 64.0f;
    float var[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        var[j] = fmaxf(0.0f, m2[j] * inv64);
    }

    uint16_t* dst = kv_photon
        + (int64_t)pblock * kv_ph_blk_e
        + (int64_t)h * kv_ph_head_e;
    store_bf16x8(dst + 0 * PHOTON_HD, lane, mu);
    store_bf16x8(dst + 1 * PHOTON_HD, lane, var);
    store_bf16x8(dst + 2 * PHOTON_HD, lane, k_min);
    store_bf16x8(dst + 3 * PHOTON_HD, lane, k_max);
    store_bf16x8(dst + 4 * PHOTON_HD, lane, vb);
}

/* ---- Kernel 2: Register-Direct Zero-Spill photon_aabb_score_k<QCNT> ----
 * Grid: (n_seq * n_head_kv, n_tiles), Block: 32 * gqa (gqa <= 8; e.g. 192 for gqa=6, 256 for gqa=8).
 */
template <int QCNT>
__global__ void photon_aabb_score_k(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ kv_photon,
    const int32_t*  __restrict__ photon_bt,
    const int32_t*  __restrict__ seqused,
    const int32_t*  __restrict__ cu_seqlens,
    float*          __restrict__ scores,
    int n_head_kv, int gqa,
    int64_t q_row_stride, int64_t photon_bt_ld,
    int64_t kv_ph_blk_e, int64_t kv_ph_head_e,
    float scale, int n_sink, int n_recent, int unfold_blocks,
    int max_coarse, int rot_k)
{
    __shared__ float s_ub[8];

    const int sh   = (int)blockIdx.x;
    const int s    = sh / n_head_kv;
    const int h_kv = sh % n_head_kv;
    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int r0 = cu_seqlens[s];
    const int r1 = cu_seqlens[s + 1];
    const int q_len_s = r1 - r0;
    const int L_min = max(0, seqused[s] - q_len_s + 1);
    if (q_len_s <= 0 || L_min <= 0) return;

    const int n_complete = L_min / PHOTON_COARSE_BS;
    const int mid_start  = min(n_sink / PHOTON_COARSE_BS, n_complete);
    const int mid_end    = max(mid_start, n_complete - n_recent / PHOTON_COARSE_BS);
    const int n_mid      = min(mid_end - mid_start, max_coarse);
    if (n_mid <= unfold_blocks || unfold_blocks <= 0) return;

    float* score_row = scores + (int64_t)sh * max_coarse;
    const int step_m = (int)gridDim.y;
    const int m0 = (int)blockIdx.y;

    for (int q_off = 0; q_off < q_len_s; q_off += QCNT) {
        float q_tile[QCNT][8];
        bool  q_valid[QCNT];
        #pragma unroll
        for (int qi = 0; qi < QCNT; ++qi) {
            q_valid[qi] = (q_off + qi) < q_len_s;
            #pragma unroll
            for (int j = 0; j < 8; ++j) q_tile[qi][j] = 0.0f;
            if (q_valid[qi]) {
                const uint16_t* qp = q
                    + (int64_t)(r0 + q_off + qi) * q_row_stride
                    + (int64_t)(h_kv * gqa + wave) * PHOTON_HD;
                load_bf16x8(qp, lane, q_tile[qi]);
                if (rot_k) rot256_wave(q_tile[qi], lane);
            }
        }

        if (m0 >= n_mid) continue;

        auto load_minmax_u4 = [&](int m, uint4& u_min, uint4& u_max) {
            const int b = mid_start + m;
            const int32_t pblock = photon_bt[(int64_t)s * photon_bt_ld + b];
            const uint16_t* pg = kv_photon + (int64_t)pblock * kv_ph_blk_e + (int64_t)h_kv * kv_ph_head_e;
            u_min = *reinterpret_cast<const uint4*>(pg + 2 * PHOTON_HD + lane * 8);
            u_max = *reinterpret_cast<const uint4*>(pg + 3 * PHOTON_HD + lane * 8);
        };

        uint4 cur_min, cur_max;
        load_minmax_u4(m0, cur_min, cur_max);

        for (int m = m0; m < n_mid; m += step_m) {
            uint4 nxt_min, nxt_max;
            const int m_nxt = m + step_m;
            if (m_nxt < n_mid) load_minmax_u4(m_nxt, nxt_min, nxt_max);

            float km[8], kx[8];
            unpack_bf16x8(cur_min, km);
            unpack_bf16x8(cur_max, kx);

            float my_ub = -3.402823466e+38f;
            #pragma unroll
            for (int qi = 0; qi < QCNT; ++qi) {
                if (q_valid[qi]) {
                    float acc = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float qv = q_tile[qi][j];
                        acc += fmaxf(qv * km[j], qv * kx[j]);
                    }
                    my_ub = fmaxf(my_ub, wave32_sum(acc) * scale);
                }
            }
            if (lane == 0) s_ub[wave] = my_ub;
            r4d_lds_barrier();

            if (tid == 0) {
                float best = s_ub[0];
                for (int w = 1; w < gqa; ++w) best = fmaxf(best, s_ub[w]);
                score_row[m] = (q_off == 0) ? best : fmaxf(score_row[m], best);
            }
            r4d_lds_barrier();

            cur_min = nxt_min;
            cur_max = nxt_max;
        }
    }
}

/* ---- Kernel 3: Register-Cached Radix Top-K photon_topk_select_k (lds_barrier) ----
 * Caches up to 16 sortable uint32 keys per thread in VGPRs (n_mid <= 4096 => 256K ctx)
 * so all 4 radix passes + emit pass incur ZERO global memory re-reads.
 */
__global__ void photon_topk_select_k(
    const float*    __restrict__ scores,
    const int32_t*  __restrict__ seqused,
    const int32_t*  __restrict__ cu_seqlens,
    uint32_t*       __restrict__ unfold_mask,
    int32_t*        __restrict__ selected,
    int n_head_kv,
    int n_sink, int n_recent, int unfold_blocks,
    int max_coarse, int mask_words)
{
    constexpr int kRegMax = 16; /* 16 * 256 = 4096 coarse blocks = 262,144 tokens */
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix_val;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int      s_rem_k;
    __shared__ int      s_out_cnt;

    const int sh  = (int)blockIdx.x;
    const int s   = sh / n_head_kv;
    const int tid = (int)threadIdx.x;

    uint32_t* mask_row = unfold_mask + (int64_t)sh * mask_words;
    for (int w = tid; w < mask_words; w += 256) mask_row[w] = 0u;

    const int r0 = cu_seqlens[s];
    const int q_len_s = cu_seqlens[s + 1] - r0;
    const int L_min = max(0, seqused[s] - q_len_s + 1);
    if (q_len_s <= 0 || L_min <= 0) return;

    const int n_complete = L_min / PHOTON_COARSE_BS;
    const int mid_start  = min(n_sink / PHOTON_COARSE_BS, n_complete);
    const int mid_end    = max(mid_start, n_complete - n_recent / PHOTON_COARSE_BS);
    const int n_mid      = min(mid_end - mid_start, max_coarse);
    if (n_mid <= unfold_blocks || unfold_blocks <= 0) return;

    const float* score_row = scores + (int64_t)sh * max_coarse;
    int32_t* sel_row = selected + (int64_t)sh * unfold_blocks;

    const bool reg_cached = (n_mid <= kRegMax * 256);
    uint32_t rk[kRegMax];
    if (reg_cached) {
        #pragma unroll
        for (int u = 0; u < kRegMax; ++u) {
            const int m = u * 256 + tid;
            rk[u] = (m < n_mid) ? float_to_sortable_u32(score_row[m]) : 0u;
        }
    }

    if (tid == 0) {
        s_prefix_val  = 0u;
        s_prefix_mask = 0u;
        s_rem_k       = unfold_blocks;
        s_out_cnt     = 0;
    }
    r4d_lds_barrier();

    for (int pass = 3; pass >= 0; --pass) {
        s_hist[tid] = 0u;
        r4d_lds_barrier();

        const uint32_t pval  = s_prefix_val;
        const uint32_t pmask = s_prefix_mask;
        const int shift = pass * 8;
        if (reg_cached) {
            #pragma unroll
            for (int u = 0; u < kRegMax; ++u) {
                const int m = u * 256 + tid;
                if (m < n_mid) {
                    const uint32_t key = rk[u];
                    if ((key & pmask) == pval) {
                        atomicAdd(&s_hist[(key >> shift) & 0xffu], 1u);
                    }
                }
            }
        } else {
            for (int m = tid; m < n_mid; m += 256) {
                const uint32_t key = float_to_sortable_u32(score_row[m]);
                if ((key & pmask) == pval) {
                    atomicAdd(&s_hist[(key >> shift) & 0xffu], 1u);
                }
            }
        }
        r4d_lds_barrier();

        if (tid == 0) {
            int rem = s_rem_k;
            uint32_t chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const int cnt = (int)s_hist[bin];
                if (cnt >= rem) {
                    chosen = (uint32_t)bin;
                    break;
                }
                rem -= cnt;
            }
            s_prefix_val  = pval | (chosen << shift);
            s_prefix_mask = pmask | (0xffu << shift);
            s_rem_k       = rem;
        }
        r4d_lds_barrier();
    }

    const uint32_t thresh = s_prefix_val;
    const int eq_needed = s_rem_k;

    /* Ensure mask_row zeroing is visible before atomicOr (all threads finished above). */
    __threadfence_block();

    if (reg_cached) {
        #pragma unroll
        for (int u = 0; u < kRegMax; ++u) {
            const int m = u * 256 + tid;
            if (m < n_mid && rk[u] > thresh) {
                const int idx = atomicAdd(&s_out_cnt, 1);
                const int b = mid_start + m;
                if (idx < unfold_blocks) sel_row[idx] = b;
                if ((b >> 5) < mask_words) atomicOr(&mask_row[b >> 5], 1u << (b & 31));
            }
        }
    } else {
        for (int m = tid; m < n_mid; m += 256) {
            const uint32_t key = float_to_sortable_u32(score_row[m]);
            if (key > thresh) {
                const int idx = atomicAdd(&s_out_cnt, 1);
                const int b = mid_start + m;
                if (idx < unfold_blocks) sel_row[idx] = b;
                if ((b >> 5) < mask_words) atomicOr(&mask_row[b >> 5], 1u << (b & 31));
            }
        }
    }
    r4d_lds_barrier();

    if (eq_needed > 0 && tid == 0) {
        int picked = 0;
        for (int m = 0; m < n_mid && picked < eq_needed; ++m) {
            const uint32_t key = float_to_sortable_u32(score_row[m]);
            if (key == thresh) {
                const int idx = s_out_cnt++;
                const int b = mid_start + m;
                if (idx < unfold_blocks) sel_row[idx] = b;
                if ((b >> 5) < mask_words) mask_row[b >> 5] |= (1u << (b & 31));
                ++picked;
            }
        }
    }
}

/* ---- Kernel 4: ZERO-LDS, ZERO-BARRIER, ZERO-SPILL photon_two_tier_attn_k<QCNT> ----
 * Every wave runs completely independently in registers, sharing L1/L2 cache lines with sibling
 * GQA waves in the same workgroup. Uses single-instruction RDNA4 exp2f() and 1-step Tier-2 prefetch.
 */
template <int QCNT>
__global__ void photon_two_tier_attn_k(
    const uint16_t* __restrict__ q,
    const uint8_t*  __restrict__ kv_attn,
    const int32_t*  __restrict__ attn_bt,
    const int32_t*  __restrict__ seqused,
    const uint16_t* __restrict__ kv_photon,
    const int32_t*  __restrict__ photon_bt,
    const int32_t*  __restrict__ cu_seqlens,
    const uint32_t* __restrict__ unfold_mask,
    const int32_t*  __restrict__ selected,
    float*          __restrict__ partials,
    uint16_t*       __restrict__ out,
    int n_head, int n_head_kv, int gqa, int attn_bs, int max_q_chunks,
    int64_t q_row_stride, int64_t out_row_stride,
    int64_t attn_bt_ld, int64_t photon_bt_ld,
    int64_t kv_attn_blk_b, int64_t kv_attn_head_b, int64_t kv_attn_slot_b,
    int64_t kv_ph_blk_e, int64_t kv_ph_head_e,
    uint32_t kv_dtype, float scale,
    int n_sink, int n_recent, int unfold_blocks,
    int bg_enable, int cumulant_enable, float tau_bg,
    int mask_words, int splits, int rot_k, int rot_v)
{
    const int gx   = (int)blockIdx.x;
    const int sp   = (int)blockIdx.y;
    const int qc   = gx % max_q_chunks;
    const int sh   = gx / max_q_chunks;
    const int s    = sh / n_head_kv;
    const int h_kv = sh % n_head_kv;

    const int r0 = cu_seqlens[s];
    const int r1 = cu_seqlens[s + 1];
    const int r_base = r0 + qc * QCNT;
    if (r_base >= r1) return;
    const int q_cnt = min(QCNT, r1 - r_base);

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int h_q  = h_kv * gqa + wave;

    const int q_len_s = r1 - r0;
    const int seq_L   = seqused[s];
    const int L_min   = max(0, seq_L - q_len_s + 1);

    float q_reg[QCNT][8];
    float acc[QCNT][8];
    float m_max[QCNT];
    float l_sum[QCNT];
    int   L_q[QCNT];

    int L_chunk_max = 0;
    #pragma unroll
    for (int qi = 0; qi < QCNT; ++qi) {
        m_max[qi] = -3.402823466e+38f;
        l_sum[qi] = 0.0f;
        L_q[qi]   = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            q_reg[qi][j] = 0.0f;
            acc[qi][j]   = 0.0f;
        }
        if (qi < q_cnt) {
            const int r = r_base + qi;
            const int Lr = seq_L - q_len_s + 1 + (r - r0);
            L_q[qi] = Lr;
            if (Lr > L_chunk_max) L_chunk_max = Lr;
            if (Lr > 0) {
                const uint16_t* qp = q + (int64_t)r * q_row_stride + (int64_t)h_q * PHOTON_HD;
                load_bf16x8(qp, lane, q_reg[qi]);
                if (rot_k) rot256_wave(q_reg[qi], lane);
            }
        }
    }

    if (L_chunk_max > 0) {
        const float scale_l2 = scale * kLog2E;
        const int n_complete = L_min / PHOTON_COARSE_BS;
        const int mid_start  = min(n_sink / PHOTON_COARSE_BS, n_complete);
        const int mid_end    = max(mid_start, n_complete - n_recent / PHOTON_COARSE_BS);
        const int n_mid      = mid_end - mid_start;
        const bool exact_mode = (n_mid <= unfold_blocks);

        const int32_t* s_attn_bt = attn_bt + (int64_t)s * attn_bt_ld;
        const uint8_t* kv_h_base = kv_attn + (int64_t)h_kv * kv_attn_head_b;

        auto attend_exact_tok = [&](const uint8_t* row, int tok, bool check_causal) {
            float kv8[8], vv8[8];
            load_kv_lane8(row, kv_dtype, lane, kv8, vv8);
            #pragma unroll
            for (int qi = 0; qi < QCNT; ++qi) {
                if (qi < q_cnt && (!check_causal || tok < L_q[qi])) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) dot = fmaf(q_reg[qi][j], kv8[j], dot);
                    const float logit = wave32_sum(dot) * scale_l2;
                    const float new_m = fmaxf(m_max[qi], logit);
                    const float alpha = (l_sum[qi] == 0.0f) ? 0.0f : exp2f(m_max[qi] - new_m);
                    const float p     = exp2f(logit - new_m);
                    l_sum[qi] = fmaf(l_sum[qi], alpha, p);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[qi][j] = fmaf(acc[qi][j], alpha, p * vv8[j]);
                    m_max[qi] = new_m;
                }
            }
        };

        auto attend_exact_range = [&](int tok_begin, int tok_end) {
            const int pg_begin = tok_begin / attn_bs;
            const int pg_end   = (tok_end + attn_bs - 1) / attn_bs;
            for (int pg = pg_begin + sp; pg < pg_end; pg += splits) {
                const int32_t ablock = s_attn_bt[pg];
                const uint8_t* blk_ptr = kv_h_base + (int64_t)ablock * kv_attn_blk_b;
                const int t_start = max(tok_begin, pg * attn_bs);
                const int t_stop  = min(tok_end,   pg * attn_bs + attn_bs);
                const bool chk    = (t_stop > L_q[0]);
                for (int tok = t_start; tok < t_stop; ++tok) {
                    const int slot = tok - pg * attn_bs;
                    attend_exact_tok(blk_ptr + (int64_t)slot * kv_attn_slot_b, tok, chk);
                }
            }
        };

        if (exact_mode) {
            attend_exact_range(0, L_chunk_max);
        } else {
            const int sink_end = min(L_chunk_max, mid_start * PHOTON_COARSE_BS);
            if (sink_end > 0) attend_exact_range(0, sink_end);

            const int recent_start = mid_end * PHOTON_COARSE_BS;
            if (recent_start < L_chunk_max) attend_exact_range(recent_start, L_chunk_max);

            const int32_t* sel_row = selected + (int64_t)sh * unfold_blocks;
            const int pages_per_coarse = PHOTON_COARSE_BS / attn_bs;
            const int total_unfold_pgs = unfold_blocks * pages_per_coarse;
            for (int up = sp; up < total_unfold_pgs; up += splits) {
                const int k  = up / pages_per_coarse;
                const int sb = up % pages_per_coarse;
                const int pg = sel_row[k] * pages_per_coarse + sb;
                const int32_t ablock = s_attn_bt[pg];
                const uint8_t* blk_ptr = kv_h_base + (int64_t)ablock * kv_attn_blk_b;
                const int tok0 = pg * attn_bs;
                for (int slot = 0; slot < attn_bs; ++slot) {
                    attend_exact_tok(blk_ptr + (int64_t)slot * kv_attn_slot_b, tok0 + slot, false);
                }
            }

            /* Tier 2: Semigroup background (zero-LDS register-direct with 1-step software prefetch) */
            if (bg_enable) {
                const uint32_t* mask_row = unfold_mask + (int64_t)sh * mask_words;
                const int32_t* s_ph_bt   = photon_bt + (int64_t)s * photon_bt_ld;
                const uint16_t* ph_h_base = kv_photon + (int64_t)h_kv * kv_ph_head_e;

                constexpr float kLog2_64 = 6.0f;
                const float bias_l2   = kLog2_64 + tau_bg * kLog2E;
                const float half_s2_l2 = 0.5f * scale * scale * kLog2E;
                constexpr float kCumMaxL2 = 4.0f * kLog2E;

                auto next_bg_m = [&](int m) -> int {
                    while (m < n_mid) {
                        const int b = mid_start + m;
                        if ((b >> 5) >= mask_words || (((mask_row[b >> 5] >> (b & 31)) & 1u) == 0u))
                            return m;
                        m += splits;
                    }
                    return n_mid;
                };

                int m_cur = next_bg_m(sp);
                if (m_cur < n_mid) {
                    const uint16_t* pg_cur = ph_h_base + (int64_t)s_ph_bt[mid_start + m_cur] * kv_ph_blk_e;
                    uint4 u_mu  = *reinterpret_cast<const uint4*>(pg_cur + 0 * PHOTON_HD + lane * 8);
                    uint4 u_vb  = *reinterpret_cast<const uint4*>(pg_cur + 4 * PHOTON_HD + lane * 8);
                    uint4 u_var = cumulant_enable
                        ? *reinterpret_cast<const uint4*>(pg_cur + 1 * PHOTON_HD + lane * 8)
                        : make_uint4(0, 0, 0, 0);

                    while (m_cur < n_mid) {
                        const int m_nxt = next_bg_m(m_cur + splits);
                        uint4 n_mu = make_uint4(0, 0, 0, 0);
                        uint4 n_vb = make_uint4(0, 0, 0, 0);
                        uint4 n_var = make_uint4(0, 0, 0, 0);
                        if (m_nxt < n_mid) {
                            const uint16_t* pg_nxt = ph_h_base + (int64_t)s_ph_bt[mid_start + m_nxt] * kv_ph_blk_e;
                            n_mu = *reinterpret_cast<const uint4*>(pg_nxt + 0 * PHOTON_HD + lane * 8);
                            n_vb = *reinterpret_cast<const uint4*>(pg_nxt + 4 * PHOTON_HD + lane * 8);
                            if (cumulant_enable)
                                n_var = *reinterpret_cast<const uint4*>(pg_nxt + 1 * PHOTON_HD + lane * 8);
                        }

                        float mu8[8], var8[8], vb8[8];
                        unpack_bf16x8(u_mu, mu8);
                        unpack_bf16x8(u_vb, vb8);
                        if (cumulant_enable) unpack_bf16x8(u_var, var8);

                        #pragma unroll
                        for (int qi = 0; qi < QCNT; ++qi) {
                            if (qi < q_cnt) {
                                float dot = 0.0f;
                                float q2v = 0.0f;
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    const float qv = q_reg[qi][j];
                                    dot = fmaf(qv, mu8[j], dot);
                                    if (cumulant_enable) q2v = fmaf(qv * qv, var8[j], q2v);
                                }
                                const float dot_all = wave32_sum(dot);
                                float cum_l2 = 0.0f;
                                if (cumulant_enable) {
                                    const float q2v_all = wave32_sum(q2v);
                                    cum_l2 = fminf(fmaxf(half_s2_l2 * q2v_all, 0.0f), kCumMaxL2);
                                }
                                const float logit = fmaf(dot_all, scale_l2, bias_l2 + cum_l2);
                                const float new_m = fmaxf(m_max[qi], logit);
                                const float alpha = (l_sum[qi] == 0.0f) ? 0.0f : exp2f(m_max[qi] - new_m);
                                const float p     = exp2f(logit - new_m);
                                l_sum[qi] = fmaf(l_sum[qi], alpha, p);
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) acc[qi][j] = fmaf(acc[qi][j], alpha, p * vb8[j]);
                                m_max[qi] = new_m;
                            }
                        }

                        m_cur = m_nxt;
                        u_mu  = n_mu;
                        u_vb  = n_vb;
                        u_var = n_var;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int qi = 0; qi < QCNT; ++qi) {
        if (qi < q_cnt) {
            const int r = r_base + qi;
            if (splits == 1) {
                const float inv_l = (l_sum[qi] > 0.0f) ? (1.0f / l_sum[qi]) : 0.0f;
                float o_reg[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) o_reg[j] = acc[qi][j] * inv_l;
                if (rot_v && L_q[qi] > 0) unrot256_wave(o_reg, lane);
                uint16_t* dst = out + (int64_t)r * out_row_stride + (int64_t)h_q * PHOTON_HD;
                store_bf16x8(dst, lane, o_reg);
            } else {
                float* dst = partials + ((int64_t)(r * n_head + h_q) * splits + sp) * (2 + PHOTON_HD);
                if (lane == 0) {
                    dst[0] = m_max[qi];
                    dst[1] = l_sum[qi];
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[2 + lane * 8 + j] = acc[qi][j];
            }
        }
    }
}

/* ---- Kernel 4b: GQA-Folded Cooperative Shared-KV photon_two_tier_gqa_k<GQA, QCNT> ----
 * Inspired by Altena-Works/Lux GQA-Folded decode + RDNA4 WGP LDS staging:
 *   - All GQA waves (6 waves = 192 threads for Flash-Next; 8 waves = 256 threads for Qwen4-35B)
 *     cooperatively load & dequantize GQA distinct Tier-1 KV tokens or GQA distinct Tier-2
 *     kv_photon blocks in parallel into WGP LDS (12 KiB for GQA=6, 16 KiB for GQA=8).
 *   - Reduces global VMEM loads & i4r/i8 dequantization instructions by 6x-8x across the entire
 *     context while preserving 0 B private register spill and exact token visitation order.
 */
template <int GQA>
union alignas(16) PhotonGqaLds {
    struct {
        float k[GQA][PHOTON_HD];
        float v[GQA][PHOTON_HD];
        int   tok[GQA];
        int   chk[GQA];
    } t1;
    struct {
        uint4 mu[GQA][32];
        uint4 var[GQA][32];
        uint4 vb[GQA][32];
        int   valid[GQA];
    } t2;
};

template <int GQA, int QCNT>
__global__ void __launch_bounds__(32 * GQA) photon_two_tier_gqa_k(
    const uint16_t* __restrict__ q,
    const uint8_t*  __restrict__ kv_attn,
    const int32_t*  __restrict__ attn_bt,
    const int32_t*  __restrict__ seqused,
    const uint16_t* __restrict__ kv_photon,
    const int32_t*  __restrict__ photon_bt,
    const int32_t*  __restrict__ cu_seqlens,
    const uint32_t* __restrict__ unfold_mask,
    const int32_t*  __restrict__ selected,
    float*          __restrict__ partials,
    uint16_t*       __restrict__ out,
    int n_head, int n_head_kv, int attn_bs, int max_q_chunks,
    int64_t q_row_stride, int64_t out_row_stride,
    int64_t attn_bt_ld, int64_t photon_bt_ld,
    int64_t kv_attn_blk_b, int64_t kv_attn_head_b, int64_t kv_attn_slot_b,
    int64_t kv_ph_blk_e, int64_t kv_ph_head_e,
    uint32_t kv_dtype, float scale,
    int n_sink, int n_recent, int unfold_blocks,
    int bg_enable, int cumulant_enable, float tau_bg,
    int mask_words, int splits, int rot_k, int rot_v)
{
    __shared__ PhotonGqaLds<GQA> s_lds;

    const int gx   = (int)blockIdx.x;
    const int sp   = (int)blockIdx.y;
    const int qc   = gx % max_q_chunks;
    const int sh   = gx / max_q_chunks;
    const int s    = sh / n_head_kv;
    const int h_kv = sh % n_head_kv;

    const int r0 = cu_seqlens[s];
    const int r1 = cu_seqlens[s + 1];
    const int r_base = r0 + qc * QCNT;
    if (r_base >= r1) return;
    const int q_cnt = min(QCNT, r1 - r_base);

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int h_q  = h_kv * GQA + wave;

    const int q_len_s = r1 - r0;
    const int seq_L   = seqused[s];
    const int L_min   = max(0, seq_L - q_len_s + 1);

    float q_reg[QCNT][8];
    float acc[QCNT][8];
    float m_max[QCNT];
    float l_sum[QCNT];
    int   L_q[QCNT];

    int L_chunk_max = 0;
    #pragma unroll
    for (int qi = 0; qi < QCNT; ++qi) {
        m_max[qi] = -3.402823466e+38f;
        l_sum[qi] = 0.0f;
        L_q[qi]   = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            q_reg[qi][j] = 0.0f;
            acc[qi][j]   = 0.0f;
        }
        if (qi < q_cnt) {
            const int r = r_base + qi;
            const int Lr = seq_L - q_len_s + 1 + (r - r0);
            L_q[qi] = Lr;
            if (Lr > L_chunk_max) L_chunk_max = Lr;
            if (Lr > 0) {
                const uint16_t* qp = q + (int64_t)r * q_row_stride + (int64_t)h_q * PHOTON_HD;
                load_bf16x8(qp, lane, q_reg[qi]);
                if (rot_k) rot256_wave(q_reg[qi], lane);
            }
        }
    }

    if (L_chunk_max > 0) {
        const float scale_l2 = scale * kLog2E;
        const int n_complete = L_min / PHOTON_COARSE_BS;
        const int mid_start  = min(n_sink / PHOTON_COARSE_BS, n_complete);
        const int mid_end    = max(mid_start, n_complete - n_recent / PHOTON_COARSE_BS);
        const int n_mid      = mid_end - mid_start;
        const bool exact_mode = (n_mid <= unfold_blocks);

        const int32_t* s_attn_bt = attn_bt + (int64_t)s * attn_bt_ld;
        const uint8_t* kv_h_base = kv_attn + (int64_t)h_kv * kv_attn_head_b;

        auto consume_lds_t1 = [&]() __attribute__((always_inline)) {
            for (int w = 0; w < GQA; ++w) {
                const int tok = s_lds.t1.tok[w];
                if (tok < 0) continue;
                const bool chk = (s_lds.t1.chk[w] != 0);
                const float4 k_lo = *reinterpret_cast<const float4*>(&s_lds.t1.k[w][lane * 8 + 0]);
                const float4 k_hi = *reinterpret_cast<const float4*>(&s_lds.t1.k[w][lane * 8 + 4]);
                const float4 v_lo = *reinterpret_cast<const float4*>(&s_lds.t1.v[w][lane * 8 + 0]);
                const float4 v_hi = *reinterpret_cast<const float4*>(&s_lds.t1.v[w][lane * 8 + 4]);
                const float kv8[8] = {k_lo.x, k_lo.y, k_lo.z, k_lo.w, k_hi.x, k_hi.y, k_hi.z, k_hi.w};
                const float vv8[8] = {v_lo.x, v_lo.y, v_lo.z, v_lo.w, v_hi.x, v_hi.y, v_hi.z, v_hi.w};

                #pragma unroll
                for (int qi = 0; qi < QCNT; ++qi) {
                    if (qi < q_cnt && (!chk || tok < L_q[qi])) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) dot = fmaf(q_reg[qi][j], kv8[j], dot);
                        const float logit = wave32_sum(dot) * scale_l2;
                        const float new_m = fmaxf(m_max[qi], logit);
                        const float alpha = (l_sum[qi] == 0.0f) ? 0.0f : exp2f(m_max[qi] - new_m);
                        const float p     = exp2f(logit - new_m);
                        l_sum[qi] = fmaf(l_sum[qi], alpha, p);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) acc[qi][j] = fmaf(acc[qi][j], alpha, p * vv8[j]);
                        m_max[qi] = new_m;
                    }
                }
            }
        };

        auto attend_exact_range_gqa = [&](int tok_begin, int tok_end) __attribute__((always_inline)) {
            const int pg_begin = tok_begin / attn_bs;
            const int pg_end   = (tok_end + attn_bs - 1) / attn_bs;
            const int n_sp_pgs = (pg_end > pg_begin + sp)
                ? ((pg_end - 1 - (pg_begin + sp)) / splits + 1)
                : 0;
            const int total_slots = n_sp_pgs * attn_bs;

            for (int base_idx = 0; base_idx < total_slots; base_idx += GQA) {
                const int idx = base_idx + wave;
                int tok_w = -1;
                int chk_w = 0;
                if (idx < total_slots) {
                    const int p_ord = idx / attn_bs;
                    const int slot  = idx % attn_bs;
                    const int pg    = pg_begin + sp + p_ord * splits;
                    const int cand  = pg * attn_bs + slot;
                    if (cand >= tok_begin && cand < tok_end) {
                        tok_w = cand;
                        chk_w = (min(tok_end, pg * attn_bs + attn_bs) > L_q[0]) ? 1 : 0;
                        const int32_t ablock = s_attn_bt[pg];
                        float kv8[8], vv8[8];
                        load_kv_lane8(
                            kv_h_base + (int64_t)ablock * kv_attn_blk_b + (int64_t)slot * kv_attn_slot_b,
                            kv_dtype, lane, kv8, vv8);
                        *reinterpret_cast<float4*>(&s_lds.t1.k[wave][lane * 8 + 0]) = make_float4(kv8[0], kv8[1], kv8[2], kv8[3]);
                        *reinterpret_cast<float4*>(&s_lds.t1.k[wave][lane * 8 + 4]) = make_float4(kv8[4], kv8[5], kv8[6], kv8[7]);
                        *reinterpret_cast<float4*>(&s_lds.t1.v[wave][lane * 8 + 0]) = make_float4(vv8[0], vv8[1], vv8[2], vv8[3]);
                        *reinterpret_cast<float4*>(&s_lds.t1.v[wave][lane * 8 + 4]) = make_float4(vv8[4], vv8[5], vv8[6], vv8[7]);
                    }
                }
                if (lane == 0) {
                    s_lds.t1.tok[wave] = tok_w;
                    s_lds.t1.chk[wave] = chk_w;
                }
                r4d_lds_barrier();
                consume_lds_t1();
                r4d_lds_barrier();
            }
        };

        if (exact_mode) {
            attend_exact_range_gqa(0, L_chunk_max);
        } else {
            const int sink_end = min(L_chunk_max, mid_start * PHOTON_COARSE_BS);
            if (sink_end > 0) attend_exact_range_gqa(0, sink_end);

            const int recent_start = mid_end * PHOTON_COARSE_BS;
            if (recent_start < L_chunk_max) attend_exact_range_gqa(recent_start, L_chunk_max);

            /* Cooperative unfolded middle pages */
            const int32_t* sel_row = selected + (int64_t)sh * unfold_blocks;
            const int pages_per_coarse = PHOTON_COARSE_BS / attn_bs;
            const int total_unfold_pgs = unfold_blocks * pages_per_coarse;
            const int n_sp_upgs = (total_unfold_pgs > sp)
                ? ((total_unfold_pgs - 1 - sp) / splits + 1)
                : 0;
            const int total_unfold_slots = n_sp_upgs * attn_bs;

            for (int base_idx = 0; base_idx < total_unfold_slots; base_idx += GQA) {
                const int idx = base_idx + wave;
                int tok_w = -1;
                if (idx < total_unfold_slots) {
                    const int u_ord = idx / attn_bs;
                    const int slot  = idx % attn_bs;
                    const int up    = sp + u_ord * splits;
                    const int k     = up / pages_per_coarse;
                    const int sb    = up % pages_per_coarse;
                    const int pg    = sel_row[k] * pages_per_coarse + sb;
                    tok_w = pg * attn_bs + slot;
                    const int32_t ablock = s_attn_bt[pg];
                    float kv8[8], vv8[8];
                    load_kv_lane8(
                        kv_h_base + (int64_t)ablock * kv_attn_blk_b + (int64_t)slot * kv_attn_slot_b,
                        kv_dtype, lane, kv8, vv8);
                    *reinterpret_cast<float4*>(&s_lds.t1.k[wave][lane * 8 + 0]) = make_float4(kv8[0], kv8[1], kv8[2], kv8[3]);
                    *reinterpret_cast<float4*>(&s_lds.t1.k[wave][lane * 8 + 4]) = make_float4(kv8[4], kv8[5], kv8[6], kv8[7]);
                    *reinterpret_cast<float4*>(&s_lds.t1.v[wave][lane * 8 + 0]) = make_float4(vv8[0], vv8[1], vv8[2], vv8[3]);
                    *reinterpret_cast<float4*>(&s_lds.t1.v[wave][lane * 8 + 4]) = make_float4(vv8[4], vv8[5], vv8[6], vv8[7]);
                }
                if (lane == 0) {
                    s_lds.t1.tok[wave] = tok_w;
                    s_lds.t1.chk[wave] = 0;
                }
                r4d_lds_barrier();
                consume_lds_t1();
                r4d_lds_barrier();
            }

            /* Cooperative Tier 2: Semigroup background (1 global load per GQA heads via 12-16 KiB LDS) */
            if (bg_enable) {
                const uint32_t* mask_row  = unfold_mask + (int64_t)sh * mask_words;
                const int32_t*  s_ph_bt   = photon_bt + (int64_t)s * photon_bt_ld;
                const uint16_t* ph_h_base = kv_photon + (int64_t)h_kv * kv_ph_head_e;

                constexpr float kLog2_64  = 6.0f;
                const float bias_l2       = kLog2_64 + tau_bg * kLog2E;
                const float half_s2_l2    = 0.5f * scale * scale * kLog2E;
                constexpr float kCumMaxL2 = 4.0f * kLog2E;

                const int n_sp_mid = (n_mid > sp) ? ((n_mid - 1 - sp) / splits + 1) : 0;
                for (int ord = 0; ord < n_sp_mid; ord += GQA) {
                    const int m = sp + (ord + wave) * splits;
                    int valid_w = 0;
                    if (m < n_mid) {
                        const int b = mid_start + m;
                        if ((b >> 5) >= mask_words || (((mask_row[b >> 5] >> (b & 31)) & 1u) == 0u)) {
                            valid_w = 1;
                            const uint16_t* pg_cur = ph_h_base + (int64_t)s_ph_bt[b] * kv_ph_blk_e;
                            s_lds.t2.mu[wave][lane] = *reinterpret_cast<const uint4*>(pg_cur + 0 * PHOTON_HD + lane * 8);
                            s_lds.t2.vb[wave][lane] = *reinterpret_cast<const uint4*>(pg_cur + 4 * PHOTON_HD + lane * 8);
                            if (cumulant_enable)
                                s_lds.t2.var[wave][lane] = *reinterpret_cast<const uint4*>(pg_cur + 1 * PHOTON_HD + lane * 8);
                        }
                    }
                    if (lane == 0) s_lds.t2.valid[wave] = valid_w;
                    r4d_lds_barrier();

                    for (int w = 0; w < GQA; ++w) {
                        if (!s_lds.t2.valid[w]) continue;
                        float mu8[8], var8[8], vb8[8];
                        unpack_bf16x8(s_lds.t2.mu[w][lane], mu8);
                        unpack_bf16x8(s_lds.t2.vb[w][lane], vb8);
                        if (cumulant_enable) unpack_bf16x8(s_lds.t2.var[w][lane], var8);

                        #pragma unroll
                        for (int qi = 0; qi < QCNT; ++qi) {
                            if (qi < q_cnt) {
                                float dot = 0.0f;
                                float q2v = 0.0f;
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    const float qv = q_reg[qi][j];
                                    dot = fmaf(qv, mu8[j], dot);
                                    if (cumulant_enable) q2v = fmaf(qv * qv, var8[j], q2v);
                                }
                                const float dot_all = wave32_sum(dot);
                                float cum_l2 = 0.0f;
                                if (cumulant_enable) {
                                    const float q2v_all = wave32_sum(q2v);
                                    cum_l2 = fminf(fmaxf(half_s2_l2 * q2v_all, 0.0f), kCumMaxL2);
                                }
                                const float logit = fmaf(dot_all, scale_l2, bias_l2 + cum_l2);
                                const float new_m = fmaxf(m_max[qi], logit);
                                const float alpha = (l_sum[qi] == 0.0f) ? 0.0f : exp2f(m_max[qi] - new_m);
                                const float p     = exp2f(logit - new_m);
                                l_sum[qi] = fmaf(l_sum[qi], alpha, p);
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) acc[qi][j] = fmaf(acc[qi][j], alpha, p * vb8[j]);
                                m_max[qi] = new_m;
                            }
                        }
                    }
                    r4d_lds_barrier();
                }
            }
        }
    }

    #pragma unroll
    for (int qi = 0; qi < QCNT; ++qi) {
        if (qi < q_cnt) {
            const int r = r_base + qi;
            if (splits == 1) {
                const float inv_l = (l_sum[qi] > 0.0f) ? (1.0f / l_sum[qi]) : 0.0f;
                float o_reg[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) o_reg[j] = acc[qi][j] * inv_l;
                if (rot_v && L_q[qi] > 0) unrot256_wave(o_reg, lane);
                uint16_t* dst = out + (int64_t)r * out_row_stride + (int64_t)h_q * PHOTON_HD;
                store_bf16x8(dst, lane, o_reg);
            } else {
                float* dst = partials + ((int64_t)(r * n_head + h_q) * splits + sp) * (2 + PHOTON_HD);
                if (lane == 0) {
                    dst[0] = m_max[qi];
                    dst[1] = l_sum[qi];
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[2 + lane * 8 + j] = acc[qi][j];
            }
        }
    }
}

/* ---- Kernel 5: photon_split_merge_k (matches log2-base m_max via exp2f) ---- */
__global__ void photon_split_merge_k(
    const float*    __restrict__ partials,
    const int32_t*  __restrict__ seqused,
    const int32_t*  __restrict__ cu_seqlens,
    uint16_t*       __restrict__ out,
    int n_seq, int n_head, int64_t out_row_stride,
    int splits, int rot_v)
{
    const int rq   = (int)blockIdx.x;
    const int r    = rq / n_head;
    const int h_q  = rq % n_head;
    const int lane = (int)threadIdx.x;

    const float* base = partials + (int64_t)rq * splits * (2 + PHOTON_HD);
    float m_global = -3.402823466e+38f;
    for (int sp = 0; sp < splits; ++sp) {
        const float ls = base[sp * (2 + PHOTON_HD) + 1];
        if (ls > 0.0f) m_global = fmaxf(m_global, base[sp * (2 + PHOTON_HD) + 0]);
    }

    float l_total = 0.0f;
    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int sp = 0; sp < splits; ++sp) {
        const float* p = base + sp * (2 + PHOTON_HD);
        const float ms = p[0];
        const float ls = p[1];
        if (ls <= 0.0f) continue;
        const float w = exp2f(ms - m_global);
        l_total = fmaf(ls, w, l_total);
        #pragma unroll
        for (int j = 0; j < 8; ++j) o_reg[j] = fmaf(p[2 + lane * 8 + j], w, o_reg[j]);
    }

    const float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) o_reg[j] *= inv_l;

    const int s = find_seq_for_row(cu_seqlens, n_seq, r);
    const int r0 = cu_seqlens[s];
    const int L = seqused[s] - (cu_seqlens[s + 1] - r0) + 1 + (r - r0);
    if (rot_v && L > 0) unrot256_wave(o_reg, lane);

    uint16_t* dst = out + (int64_t)r * out_row_stride + (int64_t)h_q * PHOTON_HD;
    store_bf16x8(dst, lane, o_reg);
}

inline size_t align256(size_t v) { return (v + 255u) & ~255u; }

} /* namespace */

extern "C" int64_t photon_dev_attn_scratch(const RadArgs*) {
    return kPhotonScratchBytes;
}

extern "C" int photon_dev_kv_update(const RadArgs* a, RadStream stream) {
    PhotonKvUpdateCall c{};
    const int rc = photon_parse_kv_update(a, &c);
    if (rc != RAD_OK) return rc;

    const int max_blocks_per_step = (int)((c.max_q_len + PHOTON_COARSE_BS - 1) / PHOTON_COARSE_BS);
    const dim3 grid((unsigned)(c.n_seq * c.n_head_kv), (unsigned)std::max(1, max_blocks_per_step));
    const dim3 block(32); /* 1 Wave32, 8 dims/lane */
    hipLaunchKernelGGL(
        photon_kv_update_k, grid, block, 0, (hipStream_t)stream,
        (const uint8_t*)c.kv_attn, c.attn_bt, c.seqused, c.cu_seqlens,
        c.photon_bt, c.kv_photon,
        (int)c.n_seq, (int)c.n_head_kv, (int)c.attn_bs,
        c.attn_bt_ld, c.photon_bt_ld, c.photon_bt_cols,
        c.kv_attn_block_stride_bytes, c.kv_attn_head_stride_bytes, c.kv_attn_slot_stride_bytes,
        c.kv_photon_block_stride_elems, c.kv_photon_head_stride_elems,
        c.kv_dtype);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? RAD_OK : -(100 + (int)err);
}

extern "C" int photon_dev_attn_decode(const RadArgs* a, RadStream stream) {
    PhotonAttnDecodeCall c{};
    const int rc = photon_parse_attn_decode(a, &c);
    if (rc != RAD_OK) return rc;
    if (c.gqa > 8) return RAD_E_UNSUPPORTED;

    const int rot_mask = (c.kv_dtype == RAD_I4R) ? rad_kv_i4r_rot_mask() : 0;
    const int rot_k = (rot_mask & RAD_KV_I4R_ROT_K) ? 1 : 0;
    const int rot_v = (rot_mask & RAD_KV_I4R_ROT_V) ? 1 : 0;

    int32_t max_ctx_bound = (c.kv_used_max_h > 0)
        ? c.kv_used_max_h
        : (int32_t)(c.photon_bt_cols * PHOTON_COARSE_BS);
    const int32_t bt_cap_tok = (int32_t)(c.photon_bt_cols * PHOTON_COARSE_BS);
    if (max_ctx_bound > bt_cap_tok) max_ctx_bound = bt_cap_tok;
    if (max_ctx_bound < PHOTON_COARSE_BS) max_ctx_bound = PHOTON_COARSE_BS;

    const int32_t max_coarse = std::max(1, (max_ctx_bound + PHOTON_COARSE_BS - 1) / PHOTON_COARSE_BS);
    const int32_t mask_words = (max_coarse + 31) / 32;
    const int64_t sh_count   = c.n_seq * c.n_head_kv;
    const bool    use_q2     = (c.max_q_len > 1);
    const int     q_chunk    = use_q2 ? 2 : 1;
    const int     max_q_chunks = (int)((c.max_q_len + q_chunk - 1) / q_chunk);
    const int64_t attn_jobs  = sh_count * max_q_chunks;
    const int32_t budget_tok = c.n_sink + c.n_recent + c.unfold_blocks * PHOTON_COARSE_BS + (PHOTON_COARSE_BS - 1);
    const bool need_two_tier = (max_ctx_bound > budget_tok);

    uint8_t* scratch_base = (uint8_t*)a->scratch;
    const size_t scratch_cap = (a->scratch && a->scratch_bytes > 0) ? (size_t)a->scratch_bytes : 0u;
    size_t off = 0;

    float*    s_scores   = nullptr;
    uint32_t* s_mask     = nullptr;
    int32_t*  s_selected = nullptr;
    float*    s_partials = nullptr;

    if (need_two_tier) {
        const size_t scores_sz = (size_t)sh_count * (size_t)max_coarse * sizeof(float);
        const size_t mask_sz   = (size_t)sh_count * (size_t)mask_words * sizeof(uint32_t);
        const size_t sel_sz    = (size_t)sh_count * (size_t)std::max(1, (int)c.unfold_blocks) * sizeof(int32_t);
        const size_t req       = align256(scores_sz) + align256(mask_sz) + align256(sel_sz);
        if (!scratch_base || req > scratch_cap) return RAD_E_NOMEM;

        s_scores = reinterpret_cast<float*>(scratch_base + off);
        off += align256(scores_sz);
        s_mask = reinterpret_cast<uint32_t*>(scratch_base + off);
        off += align256(mask_sz);
        s_selected = reinterpret_cast<int32_t*>(scratch_base + off);
        off += align256(sel_sz);
    }

    const int target_jobs = std::max(64, c.wgp_count * 4);
    int splits = (int)std::max<int64_t>(1, (target_jobs + attn_jobs - 1) / attn_jobs);
    splits = std::min(splits, (int)PHOTON_MAX_SPLITS);
    if (max_ctx_bound < 256) splits = 1;

    const size_t one_split_bytes = (size_t)c.total_q * (size_t)c.n_head * (2 + PHOTON_HD) * sizeof(float);
    if (splits > 1) {
        if (!scratch_base || off + one_split_bytes * 2 > scratch_cap) {
            splits = 1;
        } else {
            const int max_fit = (int)((scratch_cap - off) / one_split_bytes);
            splits = std::max(1, std::min(splits, max_fit));
        }
    }
    if (splits > 1) {
        s_partials = reinterpret_cast<float*>(scratch_base + off);
    }

    hipStream_t hs = (hipStream_t)stream;

    if (need_two_tier) {
        if (c.unfold_blocks > 0) {
            const int n_tiles = std::max(1, std::min(64, (max_coarse + 15) / 16));
            const dim3 aabb_block((unsigned)(32 * c.gqa));
            if (c.max_q_len == 1) {
                hipLaunchKernelGGL(
                    (photon_aabb_score_k<1>),
                    dim3((unsigned)sh_count, (unsigned)n_tiles), aabb_block, 0, hs,
                    c.q, c.kv_photon, c.photon_bt, c.seqused, c.cu_seqlens,
                    s_scores,
                    (int)c.n_head_kv, (int)c.gqa,
                    c.q_row_stride, c.photon_bt_ld,
                    c.kv_photon_block_stride_elems, c.kv_photon_head_stride_elems,
                    c.scale, c.n_sink, c.n_recent, c.unfold_blocks,
                    max_coarse, rot_k);
            } else {
                hipLaunchKernelGGL(
                    (photon_aabb_score_k<4>),
                    dim3((unsigned)sh_count, (unsigned)n_tiles), aabb_block, 0, hs,
                    c.q, c.kv_photon, c.photon_bt, c.seqused, c.cu_seqlens,
                    s_scores,
                    (int)c.n_head_kv, (int)c.gqa,
                    c.q_row_stride, c.photon_bt_ld,
                    c.kv_photon_block_stride_elems, c.kv_photon_head_stride_elems,
                    c.scale, c.n_sink, c.n_recent, c.unfold_blocks,
                    max_coarse, rot_k);
            }
        }
        hipLaunchKernelGGL(
            photon_topk_select_k,
            dim3((unsigned)sh_count), dim3(256), 0, hs,
            s_scores, c.seqused, c.cu_seqlens, s_mask, s_selected,
            (int)c.n_head_kv,
            c.n_sink, c.n_recent, c.unfold_blocks,
            max_coarse, mask_words);
    }

    auto launch_gqa_or_generic = [&](auto qcnt_tag) {
        constexpr int QCNT = decltype(qcnt_tag)::value;
        if (c.gqa == 8) {
            hipLaunchKernelGGL(
                (photon_two_tier_gqa_k<8, QCNT>),
                dim3((unsigned)attn_jobs, (unsigned)splits), dim3(32 * 8), 0, hs,
                c.q, (const uint8_t*)c.kv_attn, c.attn_bt, c.seqused,
                c.kv_photon, c.photon_bt, c.cu_seqlens,
                s_mask, s_selected, s_partials, c.out,
                (int)c.n_head, (int)c.n_head_kv, (int)c.attn_bs, max_q_chunks,
                c.q_row_stride, c.out_row_stride,
                c.attn_bt_ld, c.photon_bt_ld,
                c.kv_attn_block_stride_bytes, c.kv_attn_head_stride_bytes, c.kv_attn_slot_stride_bytes,
                c.kv_photon_block_stride_elems, c.kv_photon_head_stride_elems,
                c.kv_dtype, c.scale,
                c.n_sink, c.n_recent, c.unfold_blocks,
                c.bg_enable, c.cumulant_enable, c.tau_bg,
                mask_words, splits, rot_k, rot_v);
        } else if (c.gqa == 6) {
            hipLaunchKernelGGL(
                (photon_two_tier_gqa_k<6, QCNT>),
                dim3((unsigned)attn_jobs, (unsigned)splits), dim3(32 * 6), 0, hs,
                c.q, (const uint8_t*)c.kv_attn, c.attn_bt, c.seqused,
                c.kv_photon, c.photon_bt, c.cu_seqlens,
                s_mask, s_selected, s_partials, c.out,
                (int)c.n_head, (int)c.n_head_kv, (int)c.attn_bs, max_q_chunks,
                c.q_row_stride, c.out_row_stride,
                c.attn_bt_ld, c.photon_bt_ld,
                c.kv_attn_block_stride_bytes, c.kv_attn_head_stride_bytes, c.kv_attn_slot_stride_bytes,
                c.kv_photon_block_stride_elems, c.kv_photon_head_stride_elems,
                c.kv_dtype, c.scale,
                c.n_sink, c.n_recent, c.unfold_blocks,
                c.bg_enable, c.cumulant_enable, c.tau_bg,
                mask_words, splits, rot_k, rot_v);
        } else {
            hipLaunchKernelGGL(
                (photon_two_tier_attn_k<QCNT>),
                dim3((unsigned)attn_jobs, (unsigned)splits), dim3((unsigned)(32 * c.gqa)), 0, hs,
                c.q, (const uint8_t*)c.kv_attn, c.attn_bt, c.seqused,
                c.kv_photon, c.photon_bt, c.cu_seqlens,
                s_mask, s_selected, s_partials, c.out,
                (int)c.n_head, (int)c.n_head_kv, (int)c.gqa, (int)c.attn_bs, max_q_chunks,
                c.q_row_stride, c.out_row_stride,
                c.attn_bt_ld, c.photon_bt_ld,
                c.kv_attn_block_stride_bytes, c.kv_attn_head_stride_bytes, c.kv_attn_slot_stride_bytes,
                c.kv_photon_block_stride_elems, c.kv_photon_head_stride_elems,
                c.kv_dtype, c.scale,
                c.n_sink, c.n_recent, c.unfold_blocks,
                c.bg_enable, c.cumulant_enable, c.tau_bg,
                mask_words, splits, rot_k, rot_v);
        }
    };

    if (use_q2) {
        launch_gqa_or_generic(std::integral_constant<int, 2>{});
    } else {
        launch_gqa_or_generic(std::integral_constant<int, 1>{});
    }

    if (splits > 1) {
        hipLaunchKernelGGL(
            photon_split_merge_k,
            dim3((unsigned)(c.total_q * c.n_head)), dim3(32), 0, hs,
            s_partials, c.seqused, c.cu_seqlens, c.out,
            (int)c.n_seq, (int)c.n_head, c.out_row_stride,
            splits, rot_v);
    }

    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? RAD_OK : -(100 + (int)err);
}
