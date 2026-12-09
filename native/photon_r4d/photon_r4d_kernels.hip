/* photon_r4d_kernels.hip -- RDNA4 (gfx1201) zero-spill Wave32 HIP kernels for PHOTON-R4D (C=64).
 *
 * Key properties:
 *   - Coarse semigroup block size C=64: 50 KiB/block across 10 layers = 800 B/tok (200 MiB @ 256K)
 *   - Compile-time unrolled template<int QCNT> kernels: 0 bytes private stack spill on all kernels
 *   - Shared per-sequence union Quest AABB scoring & 4-pass radix Top-K
 *   - 4-token tiled LDS for Tier 1 exact KV + 2-block tiled LDS for Tier 2 semigroup background
 *   - Up to 32 splits for full 64-CU / 32-WGP saturation on R9700
 *   - Zero dynamic allocation (shared scratch only), zero host sync, HIP-graph-replay safe
 */
#include "photon_r4d.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

constexpr int64_t kPhotonScratchBytes = 36ll * 1024ll * 1024ll;

__constant__ uint32_t kI4rSigns[8] = {
    0xa80e5d37u, 0xa09eeca0u, 0x74da0220u, 0x1e739660u,
    0x63a4ec35u, 0x42061f18u, 0x392919a2u, 0xb850ed2eu
};

__device__ __forceinline__ float bf16_to_f32_d(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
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

__device__ __forceinline__ void decode_kv_dim(const uint8_t* row, uint32_t dt, int d,
                                              float& k_out, float& v_out) {
    if (dt == RAD_BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(row);
        k_out = bf16_to_f32_d(p[d]);
        v_out = bf16_to_f32_d(p[PHOTON_HD + d]);
    } else if (dt == RAD_I8) {
        const int8_t* kp = reinterpret_cast<const int8_t*>(row);
        const int8_t* vp = reinterpret_cast<const int8_t*>(row + PHOTON_HD);
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(row + 2 * PHOTON_HD);
        const float ks = f16_to_f32_d(sp[0]);
        const float vs = f16_to_f32_d(sp[1]);
        k_out = (float)kp[d] * ks;
        v_out = (float)vp[d] * vs;
    } else { /* RAD_I4R */
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(row + PHOTON_HD);
        const float ks = f16_to_f32_d(sp[0]);
        const float vs = f16_to_f32_d(sp[1]);
        const uint8_t kb = row[d >> 1];
        const uint8_t vb = row[(PHOTON_HD >> 1) + (d >> 1)];
        const int kc = (d & 1) ? ((int)((int8_t)kb >> 4)) : ((int)((int8_t)(kb << 4) >> 4));
        const int vc = (d & 1) ? ((int)((int8_t)vb >> 4)) : ((int)((int8_t)(vb << 4) >> 4));
        k_out = (ks == 0.0f) ? 0.0f : ((float)kc + 0.5f) * ks;
        v_out = (vs == 0.0f) ? 0.0f : ((float)vc + 0.5f) * vs;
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

/* ---- Kernel 1: photon_kv_update_k (C=64 coarse block) ---- */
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
    const int sh = (int)blockIdx.x;
    const int s  = sh / n_head_kv;
    const int h  = sh % n_head_kv;
    const int d  = (int)threadIdx.x;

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

    float sum_k  = 0.0f;
    float sum_k2 = 0.0f;
    float k_min  =  3.402823466e+38f;
    float k_max  = -3.402823466e+38f;
    float sum_v  = 0.0f;

    const int tok0 = b * PHOTON_COARSE_BS;
    for (int t_off = 0; t_off < PHOTON_COARSE_BS; ++t_off) {
        const int tok = tok0 + t_off;
        const int ab_idx = tok / attn_bs;
        const int slot   = tok % attn_bs;
        const int32_t ablock = attn_bt[(int64_t)s * attn_bt_ld + ab_idx];
        const uint8_t* row = kv_attn
            + (int64_t)ablock * kv_attn_blk_b
            + (int64_t)h * kv_attn_head_b
            + (int64_t)slot * kv_attn_slot_b;
        float kv, vv;
        decode_kv_dim(row, kv_dtype, d, kv, vv);
        sum_k  += kv;
        sum_k2 += kv * kv;
        k_min   = fminf(k_min, kv);
        k_max   = fmaxf(k_max, kv);
        sum_v  += vv;
    }

    constexpr float inv64 = 1.0f / 64.0f;
    const float mu  = sum_k * inv64;
    const float var = fmaxf(0.0f, sum_k2 * inv64 - mu * mu);
    const float vb  = sum_v * inv64;

    uint16_t* dst = kv_photon
        + (int64_t)pblock * kv_ph_blk_e
        + (int64_t)h * kv_ph_head_e;
    dst[0 * PHOTON_HD + d] = f32_to_bf16_d(mu);
    dst[1 * PHOTON_HD + d] = f32_to_bf16_d(var);
    dst[2 * PHOTON_HD + d] = f32_to_bf16_d(k_min);
    dst[3 * PHOTON_HD + d] = f32_to_bf16_d(k_max);
    dst[4 * PHOTON_HD + d] = f32_to_bf16_d(vb);
}

/* ---- Kernel 2: photon_aabb_score_k<QCNT> (Zero-Spill Compile-Time-Unrolled Union AABB) ----
 * Grid: (n_seq * n_head_kv, n_tiles), Block: 256 (8 Wave32 waves).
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
    __shared__ float s_kmin[PHOTON_HD];
    __shared__ float s_kmax[PHOTON_HD];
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
    const bool has_g = (wave < gqa);

    for (int q_off = 0; q_off < q_len_s; q_off += QCNT) {
        float q_tile[QCNT][8];
        bool  q_valid[QCNT];
        #pragma unroll
        for (int qi = 0; qi < QCNT; ++qi) {
            q_valid[qi] = (q_off + qi) < q_len_s;
            #pragma unroll
            for (int j = 0; j < 8; ++j) q_tile[qi][j] = 0.0f;
            if (has_g && q_valid[qi]) {
                const uint16_t* qp = q
                    + (int64_t)(r0 + q_off + qi) * q_row_stride
                    + (int64_t)(h_kv * gqa + wave) * PHOTON_HD;
                #pragma unroll
                for (int j = 0; j < 8; ++j) q_tile[qi][j] = bf16_to_f32_d(qp[lane * 8 + j]);
                if (rot_k) rot256_wave(q_tile[qi], lane);
            }
        }

        for (int m = (int)blockIdx.y; m < n_mid; m += (int)gridDim.y) {
            const int b = mid_start + m;
            const int32_t pblock = photon_bt[(int64_t)s * photon_bt_ld + b];
            const uint16_t* pg = kv_photon + (int64_t)pblock * kv_ph_blk_e + (int64_t)h_kv * kv_ph_head_e;

            s_kmin[tid] = bf16_to_f32_d(pg[2 * PHOTON_HD + tid]);
            s_kmax[tid] = bf16_to_f32_d(pg[3 * PHOTON_HD + tid]);
            __syncthreads();

            float my_ub = -3.402823466e+38f;
            if (has_g) {
                float km[8], kx[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    km[j] = s_kmin[lane * 8 + j];
                    kx[j] = s_kmax[lane * 8 + j];
                }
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
            }
            if (lane == 0) s_ub[wave] = my_ub;
            __syncthreads();

            if (tid == 0) {
                float best = s_ub[0];
                #pragma unroll
                for (int w = 1; w < 8; ++w) best = fmaxf(best, s_ub[w]);
                score_row[m] = (q_off == 0) ? best : fmaxf(score_row[m], best);
            }
            __syncthreads();
        }
    }
}

/* ---- Kernel 3: photon_topk_select_k (Per-Sequence Exact 4-Pass Radix Top-K) ---- */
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
    __syncthreads();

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

    if (tid == 0) {
        s_prefix_val  = 0u;
        s_prefix_mask = 0u;
        s_rem_k       = unfold_blocks;
        s_out_cnt     = 0;
    }
    __syncthreads();

    for (int pass = 3; pass >= 0; --pass) {
        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t pval  = s_prefix_val;
        const uint32_t pmask = s_prefix_mask;
        const int shift = pass * 8;
        for (int m = tid; m < n_mid; m += 256) {
            const uint32_t key = float_to_sortable_u32(score_row[m]);
            if ((key & pmask) == pval) {
                const uint32_t bin = (key >> shift) & 0xffu;
                atomicAdd(&s_hist[bin], 1u);
            }
        }
        __syncthreads();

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
        __syncthreads();
    }

    const uint32_t thresh = s_prefix_val;
    const int eq_needed = s_rem_k;

    for (int m = tid; m < n_mid; m += 256) {
        const uint32_t key = float_to_sortable_u32(score_row[m]);
        if (key > thresh) {
            const int idx = atomicAdd(&s_out_cnt, 1);
            const int b = mid_start + m;
            if (idx < unfold_blocks) sel_row[idx] = b;
            if ((b >> 5) < mask_words) atomicOr(&mask_row[b >> 5], 1u << (b & 31));
        }
    }
    __syncthreads();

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

/* ---- Kernel 4: photon_two_tier_attn_k<QCNT> (ZERO-SPILL Compile-Time-Unrolled Wave32) ----
 * QCNT=1 for plain decode (max_q_len==1), QCNT=2 for speculative verify (max_q_len>1).
 * Every array index over qi uses compile-time constant 0..QCNT-1 with #pragma unroll -> 0 stack spill!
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
    __shared__ float s_k[4][PHOTON_HD]; /* 4 KiB */
    __shared__ float s_v[4][PHOTON_HD]; /* 4 KiB */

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
    const int bdim = (int)blockDim.x;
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
                #pragma unroll
                for (int j = 0; j < 8; ++j) q_reg[qi][j] = bf16_to_f32_d(qp[lane * 8 + j]);
                if (rot_k) rot256_wave(q_reg[qi], lane);
            }
        }
    }

    if (L_chunk_max > 0) {
        const int n_complete = L_min / PHOTON_COARSE_BS;
        const int mid_start  = min(n_sink / PHOTON_COARSE_BS, n_complete);
        const int mid_end    = max(mid_start, n_complete - n_recent / PHOTON_COARSE_BS);
        const int n_mid      = mid_end - mid_start;
        const bool exact_mode = (n_mid <= unfold_blocks);

        auto attend_exact_tile4 = [&](int t0, int cnt, bool check_causal) {
            for (int ti = 0; ti < cnt; ++ti) {
                const int tok = t0 + ti;
                const int ab_idx = tok / attn_bs;
                const int slot   = tok % attn_bs;
                const int32_t ablock = attn_bt[(int64_t)s * attn_bt_ld + ab_idx];
                const uint8_t* row = kv_attn
                    + (int64_t)ablock * kv_attn_blk_b
                    + (int64_t)h_kv * kv_attn_head_b
                    + (int64_t)slot * kv_attn_slot_b;
                for (int d = tid; d < PHOTON_HD; d += bdim) {
                    float kv, vv;
                    decode_kv_dim(row, kv_dtype, d, kv, vv);
                    s_k[ti][d] = kv;
                    s_v[ti][d] = vv;
                }
            }
            __syncthreads();

            for (int ti = 0; ti < cnt; ++ti) {
                const int tok = t0 + ti;
                float kv8[8], vv8[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    kv8[j] = s_k[ti][lane * 8 + j];
                    vv8[j] = s_v[ti][lane * 8 + j];
                }
                #pragma unroll
                for (int qi = 0; qi < QCNT; ++qi) {
                    if (qi < q_cnt && (!check_causal || tok < L_q[qi])) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) dot += q_reg[qi][j] * kv8[j];
                        const float logit = wave32_sum(dot) * scale;
                        const float new_m = fmaxf(m_max[qi], logit);
                        const float alpha = (l_sum[qi] == 0.0f) ? 0.0f : expf(m_max[qi] - new_m);
                        const float p     = expf(logit - new_m);
                        l_sum[qi] = l_sum[qi] * alpha + p;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) acc[qi][j] = acc[qi][j] * alpha + p * vv8[j];
                        m_max[qi] = new_m;
                    }
                }
            }
            __syncthreads();
        };

        if (exact_mode) {
            for (int t0 = sp * 4; t0 < L_chunk_max; t0 += splits * 4) {
                const int cnt = min(4, L_chunk_max - t0);
                attend_exact_tile4(t0, cnt, t0 + cnt > L_q[0]);
            }
        } else {
            /* Tier 1a: Sink exact tokens */
            const int sink_end = min(L_chunk_max, mid_start * PHOTON_COARSE_BS);
            for (int t0 = sp * 4; t0 < sink_end; t0 += splits * 4) {
                const int cnt = min(4, sink_end - t0);
                attend_exact_tile4(t0, cnt, t0 + cnt > L_q[0]);
            }

            /* Tier 1b: Recent exact tokens */
            const int recent_start = mid_end * PHOTON_COARSE_BS;
            for (int t0 = recent_start + sp * 4; t0 < L_chunk_max; t0 += splits * 4) {
                const int cnt = min(4, L_chunk_max - t0);
                attend_exact_tile4(t0, cnt, t0 + cnt > L_q[0]);
            }

            /* Tier 1c: Top-K unfolded middle coarse blocks (64 tokens = 16 x 4-token tiles) */
            const int32_t* sel_row = selected + (int64_t)sh * unfold_blocks;
            const int total_unfold_tiles = unfold_blocks * (PHOTON_COARSE_BS / 4);
            for (int ut = sp; ut < total_unfold_tiles; ut += splits) {
                const int k   = ut / (PHOTON_COARSE_BS / 4);
                const int sub = (ut % (PHOTON_COARSE_BS / 4)) * 4;
                const int t0  = sel_row[k] * PHOTON_COARSE_BS + sub;
                attend_exact_tile4(t0, 4, false);
            }

            /* Tier 2: Semigroup background (C=64, 2 non-unfolded blocks per barrier) */
            if (bg_enable) {
                const uint32_t* mask_row = unfold_mask + (int64_t)sh * mask_words;
                constexpr float log64 = 4.1588830833596715f;
                const float half_s2 = 0.5f * scale * scale;

                int pb0 = -1, pb1 = -1;
                int pending_cnt = 0;

                auto flush_bg = [&]() {
                    for (int bi = 0; bi < pending_cnt; ++bi) {
                        const int pb = (bi == 0) ? pb0 : pb1;
                        const uint16_t* pg = kv_photon
                            + (int64_t)pb * kv_ph_blk_e
                            + (int64_t)h_kv * kv_ph_head_e;
                        for (int d = tid; d < PHOTON_HD; d += bdim) {
                            s_k[bi * 2 + 0][d] = bf16_to_f32_d(pg[0 * PHOTON_HD + d]);
                            s_v[bi][d]         = bf16_to_f32_d(pg[4 * PHOTON_HD + d]);
                            if (cumulant_enable)
                                s_k[bi * 2 + 1][d] = bf16_to_f32_d(pg[1 * PHOTON_HD + d]);
                        }
                    }
                    __syncthreads();

                    for (int bi = 0; bi < pending_cnt; ++bi) {
                        float mu8[8], var8[8], vb8[8];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            mu8[j] = s_k[bi * 2 + 0][lane * 8 + j];
                            vb8[j] = s_v[bi][lane * 8 + j];
                            var8[j] = cumulant_enable ? s_k[bi * 2 + 1][lane * 8 + j] : 0.0f;
                        }
                        #pragma unroll
                        for (int qi = 0; qi < QCNT; ++qi) {
                            if (qi < q_cnt) {
                                float dot = 0.0f;
                                float q2v = 0.0f;
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    const float qv = q_reg[qi][j];
                                    dot += qv * mu8[j];
                                    if (cumulant_enable) q2v += (qv * qv) * var8[j];
                                }
                                const float dot_all = wave32_sum(dot);
                                float cum = 0.0f;
                                if (cumulant_enable) {
                                    const float q2v_all = wave32_sum(q2v);
                                    cum = fminf(fmaxf(half_s2 * q2v_all, 0.0f), 4.0f);
                                }
                                const float logit = dot_all * scale + log64 + cum + tau_bg;
                                const float new_m = fmaxf(m_max[qi], logit);
                                const float alpha = (l_sum[qi] == 0.0f) ? 0.0f : expf(m_max[qi] - new_m);
                                const float p     = expf(logit - new_m);
                                l_sum[qi] = l_sum[qi] * alpha + p;
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) acc[qi][j] = acc[qi][j] * alpha + p * vb8[j];
                                m_max[qi] = new_m;
                            }
                        }
                    }
                    __syncthreads();
                    pending_cnt = 0;
                };

                for (int m = sp; m < n_mid; m += splits) {
                    const int b = mid_start + m;
                    if ((b >> 5) < mask_words && ((mask_row[b >> 5] >> (b & 31)) & 1u)) continue;
                    const int pb = photon_bt[(int64_t)s * photon_bt_ld + b];
                    if (pending_cnt == 0) pb0 = pb;
                    else                  pb1 = pb;
                    ++pending_cnt;
                    if (pending_cnt == 2) flush_bg();
                }
                if (pending_cnt > 0) flush_bg();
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
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[lane * 8 + j] = f32_to_bf16_d(o_reg[j]);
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

/* ---- Kernel 5: photon_split_merge_k ---- */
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
        const float w = expf(ms - m_global);
        l_total += ls * w;
        #pragma unroll
        for (int j = 0; j < 8; ++j) o_reg[j] += p[2 + lane * 8 + j] * w;
    }

    const float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) o_reg[j] *= inv_l;

    const int s = find_seq_for_row(cu_seqlens, n_seq, r);
    const int r0 = cu_seqlens[s];
    const int L = seqused[s] - (cu_seqlens[s + 1] - r0) + 1 + (r - r0);
    if (rot_v && L > 0) unrot256_wave(o_reg, lane);

    uint16_t* dst = out + (int64_t)r * out_row_stride + (int64_t)h_q * PHOTON_HD;
    #pragma unroll
    for (int j = 0; j < 8; ++j) dst[lane * 8 + j] = f32_to_bf16_d(o_reg[j]);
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
    const dim3 block(PHOTON_HD);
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
            if (c.max_q_len == 1) {
                hipLaunchKernelGGL(
                    (photon_aabb_score_k<1>),
                    dim3((unsigned)sh_count, (unsigned)n_tiles), dim3(256), 0, hs,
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
                    dim3((unsigned)sh_count, (unsigned)n_tiles), dim3(256), 0, hs,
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

    if (use_q2) {
        hipLaunchKernelGGL(
            (photon_two_tier_attn_k<2>),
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
    } else {
        hipLaunchKernelGGL(
            (photon_two_tier_attn_k<1>),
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
