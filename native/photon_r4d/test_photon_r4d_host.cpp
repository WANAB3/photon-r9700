/* test_photon_r4d_host.cpp -- Pure C++20 CPU mathematical & semigroup verification suite for PHOTON-R4D.
 * Runs on any host CPU (Linux x86-64 / macOS arm64, zero GPU required):
 *   1. Chan parallel-variance semigroup associativity: ((B0 + B1) + (B2 + B3)) == (B0 + (B1 + (B2 + B3))) == direct(B0..B3)
 *   2. Catastrophic-cancellation immunity under large DC bias (mu = 500.0f, sigma = 0.02f)
 *   3. BF16 page semigroup merge (`photon_semigroup_merge_bf16`)
 *   4. FP32 host reference oracle end-to-end execution across gqa=8 (Qwen4-35B) & gqa=6 (Qwen3.8-Flash-Next).
 */
#include "photon_r4d.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

RadTensor make_t4(void* p, uint32_t dt, int64_t d0, int64_t d1, int64_t d2, int64_t d3) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = 4;
    t.shape[0] = d0; t.shape[1] = d1; t.shape[2] = d2; t.shape[3] = d3;
    t.stride[3] = 1;
    t.stride[2] = d3;
    t.stride[1] = d2 * d3;
    t.stride[0] = d1 * d2 * d3;
    return t;
}

RadTensor make_t2(void* p, uint32_t dt, int64_t d0, int64_t d1) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = 2;
    t.shape[0] = d0; t.shape[1] = d1;
    t.stride[1] = 1;
    t.stride[0] = d1;
    return t;
}

RadTensor make_t1(void* p, uint32_t dt, int64_t d0) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = 1;
    t.shape[0] = d0;
    t.stride[0] = 1;
    return t;
}

PhotonSemigroupBlockF32 compute_direct(const std::vector<float>& k_rows, const std::vector<float>& v_rows, int n_tok) {
    PhotonSemigroupBlockF32 out{};
    for (int d = 0; d < PHOTON_HD; ++d) {
        double mu = 0.0, m2 = 0.0, vb = 0.0;
        float kmin = 1e30f, kmax = -1e30f;
        for (int t = 0; t < n_tok; ++t) {
            const float kv = k_rows[(size_t)t * PHOTON_HD + d];
            const float vv = v_rows[(size_t)t * PHOTON_HD + d];
            const double inv = 1.0 / (double)(t + 1);
            const double dk = (double)kv - mu;
            mu += dk * inv;
            m2 += dk * ((double)kv - mu);
            if (kv < kmin) kmin = kv;
            if (kv > kmax) kmax = kv;
            vb += ((double)vv - vb) * inv;
        }
        out.mu_k[d]  = (float)mu;
        out.var_k[d] = (float)(m2 / (double)n_tok);
        out.k_min[d] = kmin;
        out.k_max[d] = kmax;
        out.v_bar[d] = (float)vb;
    }
    return out;
}

float max_block_diff(const PhotonSemigroupBlockF32& a, const PhotonSemigroupBlockF32& b) {
    float err = 0.0f;
    for (int d = 0; d < PHOTON_HD; ++d) {
        err = std::max(err, std::fabs(a.mu_k[d]  - b.mu_k[d]));
        err = std::max(err, std::fabs(a.var_k[d] - b.var_k[d]));
        err = std::max(err, std::fabs(a.k_min[d] - b.k_min[d]));
        err = std::max(err, std::fabs(a.k_max[d] - b.k_max[d]));
        err = std::max(err, std::fabs(a.v_bar[d] - b.v_bar[d]));
    }
    return err;
}

} /* namespace */

int main() {
    std::mt19937 rng(20261213);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    /* 1. Associativity + Catastrophic-Cancellation Immunity (mu = 500.0f, sigma = 0.02f) */
    constexpr int N_BLK = 4;
    constexpr int BS = 64;
    std::vector<float> all_k((size_t)(N_BLK * BS) * PHOTON_HD);
    std::vector<float> all_v((size_t)(N_BLK * BS) * PHOTON_HD);
    for (int t = 0; t < N_BLK * BS; ++t) {
        for (int d = 0; d < PHOTON_HD; ++d) {
            all_k[(size_t)t * PHOTON_HD + d] = 500.0f + 0.02f * dist(rng);
            all_v[(size_t)t * PHOTON_HD + d] = -12.0f + 0.5f * dist(rng);
        }
    }

    PhotonSemigroupBlockF32 blks[N_BLK];
    for (int i = 0; i < N_BLK; ++i) {
        std::vector<float> sub_k(all_k.begin() + (size_t)(i * BS) * PHOTON_HD,
                                 all_k.begin() + (size_t)((i + 1) * BS) * PHOTON_HD);
        std::vector<float> sub_v(all_v.begin() + (size_t)(i * BS) * PHOTON_HD,
                                 all_v.begin() + (size_t)((i + 1) * BS) * PHOTON_HD);
        blks[i] = compute_direct(sub_k, sub_v, BS);
    }

    PhotonSemigroupBlockF32 direct_all = compute_direct(all_k, all_v, N_BLK * BS);

    PhotonSemigroupBlockF32 m01{}, m23{}, tree_merged{};
    photon_semigroup_merge_f32(BS, blks[0], BS, blks[1], &m01);
    photon_semigroup_merge_f32(BS, blks[2], BS, blks[3], &m23);
    photon_semigroup_merge_f32(2 * BS, m01, 2 * BS, m23, &tree_merged);

    PhotonSemigroupBlockF32 m123{}, right_merged{};
    photon_semigroup_merge_f32(BS, blks[1], 2 * BS, m23, &m123);
    photon_semigroup_merge_f32(BS, blks[0], 3 * BS, m123, &right_merged);

    const float assoc_err  = max_block_diff(tree_merged, right_merged);
    const float direct_err = max_block_diff(tree_merged, direct_all);
    std::printf("[1/3] Chan Semigroup Associativity (mu=500, sigma=0.02): assoc_err=%.8f direct_err=%.8f var[0]=%.6f\n",
                assoc_err, direct_err, tree_merged.var_k[0]);
    if (assoc_err > 1e-4f || direct_err > 1e-4f || tree_merged.var_k[0] < 1e-4f) {
        std::fprintf(stderr, "FAIL: Chan semigroup associativity or variance cancellation check failed\n");
        return 1;
    }

    /* 2. BF16 Page Merge Check */
    uint16_t pg_a[PHOTON_PAGE_BF16], pg_b[PHOTON_PAGE_BF16], pg_out[PHOTON_PAGE_BF16];
    for (int d = 0; d < PHOTON_HD; ++d) {
        pg_a[0 * PHOTON_HD + d] = rad_f32_to_bf16(blks[0].mu_k[d]);
        pg_a[1 * PHOTON_HD + d] = rad_f32_to_bf16(blks[0].var_k[d]);
        pg_a[2 * PHOTON_HD + d] = rad_f32_to_bf16(blks[0].k_min[d]);
        pg_a[3 * PHOTON_HD + d] = rad_f32_to_bf16(blks[0].k_max[d]);
        pg_a[4 * PHOTON_HD + d] = rad_f32_to_bf16(blks[0].v_bar[d]);

        pg_b[0 * PHOTON_HD + d] = rad_f32_to_bf16(blks[1].mu_k[d]);
        pg_b[1 * PHOTON_HD + d] = rad_f32_to_bf16(blks[1].var_k[d]);
        pg_b[2 * PHOTON_HD + d] = rad_f32_to_bf16(blks[1].k_min[d]);
        pg_b[3 * PHOTON_HD + d] = rad_f32_to_bf16(blks[1].k_max[d]);
        pg_b[4 * PHOTON_HD + d] = rad_f32_to_bf16(blks[1].v_bar[d]);
    }
    photon_semigroup_merge_bf16(BS, pg_a, BS, pg_b, pg_out);
    float bf16_kmin_err = 0.0f;
    for (int d = 0; d < PHOTON_HD; ++d) {
        bf16_kmin_err = std::max(bf16_kmin_err, std::fabs(rad_bf16_to_f32(pg_out[2 * PHOTON_HD + d]) - rad_bf16_to_f32(rad_f32_to_bf16(m01.k_min[d]))));
    }
    std::printf("[2/3] BF16 Page Semigroup Merge: kmin_err=%.8f\n", bf16_kmin_err);
    if (bf16_kmin_err > 1e-6f) return 1;

    /* 3. Schema & Host Reference End-to-End Validation (gqa=8 & gqa=6, bf16) */
    if (photon_r4d_schema_count() != 2) return 1;
    for (int gqa : {8, 6}) {
        const int n_head_kv = 2;
        const int n_head    = n_head_kv * gqa;
        const int seq_len   = 512;
        const int attn_bs   = 4;
        const int n_ab      = seq_len / attn_bs;
        const int n_pb      = seq_len / BS;

        std::vector<uint16_t> kv_attn((size_t)n_ab * n_head_kv * attn_bs * 2 * PHOTON_HD);
        for (auto& x : kv_attn) x = rad_f32_to_bf16(0.25f * dist(rng));
        std::vector<int32_t> attn_bt(n_ab), photon_bt(n_pb);
        for (int i = 0; i < n_ab; ++i) attn_bt[i] = i;
        for (int i = 0; i < n_pb; ++i) photon_bt[i] = i;
        int32_t seqused     = seq_len;
        int32_t cu_pre[2]   = {0, seq_len};
        int32_t cu_dec[2]   = {0, 2};
        std::vector<uint16_t> kv_photon((size_t)n_pb * n_head_kv * PHOTON_PAGE_BF16, 0);

        RadTensor up_t[6] = {
            make_t4(kv_attn.data(), RAD_BF16, n_ab, n_head_kv, attn_bs, 2 * PHOTON_HD),
            make_t2(attn_bt.data(), RAD_I32, 1, n_ab),
            make_t1(&seqused, RAD_I32, 1),
            make_t1(cu_pre, RAD_I32, 2),
            make_t2(photon_bt.data(), RAD_I32, 1, n_pb),
            make_t4(kv_photon.data(), RAD_BF16, n_pb, n_head_kv, BS, 20),
        };
        RadParam up_p[6] = {
            RAD_INT("max_q_len", seq_len),
            RAD_INT("block_size", BS),
            RAD_INT("attn_block_size", attn_bs),
            RAD_INT("head_dim", PHOTON_HD),
            RAD_INT("n_head_kv", n_head_kv),
            RAD_STR("kv_dtype", "bf16"),
        };
        RadArgs ua{};
        ua.t = up_t; ua.n_t = 6;
        ua.p = up_p; ua.n_p = 6;
        if (photon_ref_kv_update(&ua, nullptr) != RAD_OK) return 1;

        std::vector<uint16_t> q((size_t)2 * n_head * PHOTON_HD);
        for (auto& x : q) x = rad_f32_to_bf16(0.25f * dist(rng));
        std::vector<uint16_t> out((size_t)2 * n_head * PHOTON_HD, 0);

        RadTensor dc_t[8] = {
            make_t2(q.data(), RAD_BF16, 2, n_head * PHOTON_HD),
            make_t4(kv_attn.data(), RAD_BF16, n_ab, n_head_kv, attn_bs, 2 * PHOTON_HD),
            make_t2(attn_bt.data(), RAD_I32, 1, n_ab),
            make_t1(&seqused, RAD_I32, 1),
            make_t4(kv_photon.data(), RAD_BF16, n_pb, n_head_kv, BS, 20),
            make_t2(photon_bt.data(), RAD_I32, 1, n_pb),
            make_t1(cu_dec, RAD_I32, 2),
            make_t2(out.data(), RAD_BF16, 2, n_head * PHOTON_HD),
        };
        RadParam dc_p[14] = {
            RAD_INT("max_q_len", 2),
            RAD_INT("n_head", n_head),
            RAD_INT("n_head_kv", n_head_kv),
            RAD_INT("head_dim", PHOTON_HD),
            RAD_INT("attn_block_size", attn_bs),
            RAD_INT("photon_block_size", BS),
            RAD_STR("kv_dtype", "bf16"),
            RAD_F64("scale", 1.0 / 16.0),
            RAD_INT("n_sink", 64),
            RAD_INT("n_recent", 64),
            RAD_INT("unfold_blocks", 2),
            RAD_INT("bg_enable", 1),
            RAD_INT("cumulant_enable", 1),
            RAD_F64("tau_bg", 0.0),
        };
        RadArgs da{};
        da.t = dc_t; da.n_t = 8;
        da.p = dc_p; da.n_p = 14;
        if (photon_ref_attn_decode(&da, nullptr) != RAD_OK) return 1;
        float norm = 0.0f;
        for (auto x : out) {
            const float fv = rad_bf16_to_f32(x);
            if (!std::isfinite(fv)) return 1;
            norm += std::fabs(fv);
        }
        if (norm <= 0.0f) return 1;
    }
    std::printf("[3/3] Host Oracle E2E (gqa=8 & gqa=6, 2-tier semigroup, ABI=%u): ALL PASS\n", (unsigned)RAD_ABI_VERSION);
    return 0;
}
