/* photon_r4d.h -- In-engine KV-layer 2-tier semigroup PHOTON (PHOTON-R4D) kernel plugin
 * for Radiance 2.5 on AMD RDNA4 (gfx1201).
 *
 * Implements two native Radiance ops:
 *   1. `photon_kv_update`: maintains per-(coarse 64-token block, kv_head) semigroup monoid
 *      statistics [mu_k, var_k, k_min, k_max, v_bar] (5 x 256 BF16 = 2,560 B/block/head)
 *      stored in a dedicated RAD_KV_FULL group (`kv_photon`, block_size=64, head_dim=10).
 *   2. `photon_attn_decode`: exact attention below budget and unified 2-tier semigroup
 *      attention above budget:
 *        - Tier 1 (Exact): sink tokens + recent tokens + top-K Quest AABB unfolded middle blocks
 *        - Tier 2 (Semigroup Background): non-unfolded middle blocks folded into the SAME
 *          online softmax with 2nd-cumulant logit correction
 *          l_B = (q . mu_B) * scale + log(64) + clip(0.5 * scale^2 * sum(q^2 * var_B), 0, 4) + tau_bg
 *          and value v_bar_B.
 *
 * Supports kv_dtype = bf16, i8, and i4r (rotated midrise int4: semigroup stats live natively
 * in the orthogonal rotated basis R = H D / sqrt(256), avoiding per-token FWHT in update).
 */
#pragma once

#include "rad_abi.h"
#include "rad_plugin.h"
#include "rad_kv_i4r.h"

#include <cstdint>

enum {
    PHOTON_N_OPS = 2,
    PHOTON_N_DEV = 2,
    PHOTON_N_REF = 2,
    PHOTON_HD = 256,
    PHOTON_COARSE_BS = 64,
    PHOTON_PAGE_BF16 = 5 * PHOTON_HD, /* 1280 bf16 = 64 * 20 bf16 per (pblock, h_kv) */
    PHOTON_MAX_UNFOLD = 256,
    PHOTON_MAX_SPLITS = 32,
};

struct PhotonKvUpdateCall {
    const void*     kv_attn;
    const int32_t*  attn_bt;
    const int32_t*  seqused;
    const int32_t*  cu_seqlens;
    const int32_t*  photon_bt;
    uint16_t*       kv_photon;

    int64_t n_seq;
    int64_t max_q_len;
    int64_t n_head_kv;
    int64_t head_dim;
    int64_t attn_bs;
    int64_t photon_bs;
    int64_t attn_bt_ld;
    int64_t attn_bt_cols;
    int64_t photon_bt_ld;
    int64_t photon_bt_cols;
    int64_t kv_attn_block_stride_bytes;
    int64_t kv_attn_head_stride_bytes;
    int64_t kv_attn_slot_stride_bytes;
    int64_t kv_photon_block_stride_elems;
    int64_t kv_photon_head_stride_elems;
    uint32_t kv_dtype; /* RAD_BF16, RAD_I8, RAD_I4R */
};

struct PhotonAttnDecodeCall {
    const uint16_t* q;
    const void*     kv_attn;
    const int32_t*  attn_bt;
    const int32_t*  seqused;
    const uint16_t* kv_photon;
    const int32_t*  photon_bt;
    const int32_t*  cu_seqlens;
    uint16_t*       out;

    int64_t total_q;
    int64_t max_q_len;
    int64_t n_seq;
    int64_t n_head;
    int64_t n_head_kv;
    int64_t gqa;
    int64_t head_dim;
    int64_t attn_bs;
    int64_t photon_bs;

    int64_t q_row_stride;
    int64_t out_row_stride;
    int64_t attn_bt_ld;
    int64_t attn_bt_cols;
    int64_t photon_bt_ld;
    int64_t photon_bt_cols;
    int64_t kv_attn_block_stride_bytes;
    int64_t kv_attn_head_stride_bytes;
    int64_t kv_attn_slot_stride_bytes;
    int64_t kv_photon_block_stride_elems;
    int64_t kv_photon_head_stride_elems;

    uint32_t kv_dtype;
    float    scale;
    int32_t  n_sink;
    int32_t  n_recent;
    int32_t  unfold_blocks;
    int32_t  bg_enable;
    int32_t  cumulant_enable;
    float    tau_bg;
    int32_t  kv_used_max_h;
    int32_t  wgp_count;
};

int                 photon_r4d_schema_count();
const RadOpSchema*  photon_r4d_schema_at(int i);
RadKernelInfo       photon_r4d_row(int i, RadLaunchFn launch, RadScratchFn scratch);

int photon_parse_kv_update(const RadArgs* a, PhotonKvUpdateCall* out);
int photon_parse_attn_decode(const RadArgs* a, PhotonAttnDecodeCall* out);

/* Associative Chan parallel-variance + AABB bounding-box semigroup monoid over PHOTON_HD = 256 dims.
 * Composes block A (count n_a > 0) and block B (count n_b > 0) into out (count n_a + n_b) without
 * catastrophic cancellation even when |mu| >> sigma:
 *   delta = mu_b - mu_a
 *   mu    = mu_a + (n_b / (n_a + n_b)) * delta
 *   var   = (n_a * var_a + n_b * var_b + (n_a * n_b / (n_a + n_b)) * delta^2) / (n_a + n_b)
 *   k_min = min(k_min_a, k_min_b),  k_max = max(k_max_a, k_max_b)
 *   v_bar = v_bar_a + (n_b / (n_a + n_b)) * (v_bar_b - v_bar_a)
 */
struct PhotonSemigroupBlockF32 {
    float mu_k[PHOTON_HD];
    float var_k[PHOTON_HD];
    float k_min[PHOTON_HD];
    float k_max[PHOTON_HD];
    float v_bar[PHOTON_HD];
};

void photon_semigroup_merge_f32(
    int64_t n_a, const PhotonSemigroupBlockF32& a,
    int64_t n_b, const PhotonSemigroupBlockF32& b,
    PhotonSemigroupBlockF32* out);

void photon_semigroup_merge_bf16(
    int64_t n_a, const uint16_t* page_a,
    int64_t n_b, const uint16_t* page_b,
    uint16_t* page_out);

extern "C" int     photon_ref_kv_update(const RadArgs* a, RadStream s);
extern "C" int     photon_ref_attn_decode(const RadArgs* a, RadStream s);

#ifdef PHOTON_R4D_WITH_DEVICE
extern "C" int     photon_dev_kv_update(const RadArgs* a, RadStream s);
extern "C" int     photon_dev_attn_decode(const RadArgs* a, RadStream s);
extern "C" int64_t photon_dev_attn_scratch(const RadArgs* a);
#endif
