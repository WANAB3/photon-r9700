/* test_photon_r4d.cpp -- Standalone GPU vs FP32 host parity test for PHOTON-R4D.
 *
 * Covers both Qwen4-35B-A3B (gqa=8, n_head=16, n_head_kv=2, attn_bs=4) and
 * Qwen3.8-Flash-Next (gqa=6, TP=2 n_head=12/2 & TP=1 n_head=24/4, attn_bs=4 & 16),
 * across bf16, i8, and rotated i4r KV caches.
 */
#include "photon_r4d.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define HIP_CHECK(expr) do { \
    hipError_t _e = (expr); \
    if (_e != hipSuccess) { \
        std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n", \
                     (int)_e, hipGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(2); \
    } \
} while (0)

static const char* dt_name(uint32_t dt) {
    if (dt == RAD_BF16) return "bf16";
    if (dt == RAD_I8)   return "i8";
    return "i4r";
}

static int64_t dt_row_elems(uint32_t dt) {
    if (dt == RAD_BF16) return 2 * PHOTON_HD;
    if (dt == RAD_I8)   return 2 * PHOTON_HD + 4;
    return PHOTON_HD + 4;
}

static int64_t dt_elem_bytes(uint32_t dt) {
    return dt == RAD_BF16 ? 2 : 1;
}

static RadTensor make_t4(void* p, uint32_t dt, int64_t d0, int64_t d1, int64_t d2, int64_t d3) {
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

static RadTensor make_t2(void* p, uint32_t dt, int64_t d0, int64_t d1) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = 2;
    t.shape[0] = d0; t.shape[1] = d1;
    t.stride[1] = 1;
    t.stride[0] = d1;
    return t;
}

static RadTensor make_t1(void* p, uint32_t dt, int64_t d0) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = 1;
    t.shape[0] = d0;
    t.stride[0] = 1;
    return t;
}

static bool run_case(uint32_t kv_dt, int n_head, int n_head_kv, int attn_bs,
                     int seq_len, int q_len,
                     int n_sink, int n_recent, int unfold, int bg, int cum,
                     void* d_scratch, int64_t scratch_bytes, uint32_t seed)
{
    constexpr int n_seq = 1;
    constexpr int ph_bs = 64;

    const int n_attn_blocks = (seq_len + attn_bs - 1) / attn_bs;
    const int n_ph_blocks   = (seq_len + ph_bs - 1) / ph_bs;
    const int64_t row_elems = dt_row_elems(kv_dt);
    const int64_t eb        = dt_elem_bytes(kv_dt);

    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<int32_t> h_attn_bt(n_attn_blocks);
    for (int i = 0; i < n_attn_blocks; ++i) h_attn_bt[i] = i;
    std::shuffle(h_attn_bt.begin(), h_attn_bt.end(), rng);

    std::vector<int32_t> h_ph_bt(n_ph_blocks);
    for (int i = 0; i < n_ph_blocks; ++i) h_ph_bt[i] = i;
    std::shuffle(h_ph_bt.begin(), h_ph_bt.end(), rng);

    std::vector<int32_t> h_seqused = { seq_len };
    std::vector<int32_t> h_cu_prefill = { 0, seq_len };
    std::vector<int32_t> h_cu_dec     = { 0, q_len };

    const size_t kv_attn_bytes = (size_t)n_attn_blocks * n_head_kv * attn_bs * row_elems * eb;
    std::vector<uint8_t> h_kv_attn(kv_attn_bytes, 0);
    float kf[PHOTON_HD], vf[PHOTON_HD];

    for (int tok = 0; tok < seq_len; ++tok) {
        const int ab = h_attn_bt[tok / attn_bs];
        const int sl = tok % attn_bs;
        for (int h = 0; h < n_head_kv; ++h) {
            const bool is_needle = (tok == seq_len / 3 + 5);
            for (int d = 0; d < PHOTON_HD; ++d) {
                kf[d] = is_needle ? ((d % 2 == 0) ? 2.5f : -2.5f) : dist(rng);
                vf[d] = is_needle ? ((d % 3 == 0) ? 1.8f : -0.9f) : dist(rng);
            }
            uint8_t* row = h_kv_attn.data()
                + (((int64_t)ab * n_head_kv + h) * attn_bs + sl) * (row_elems * eb);
            if (kv_dt == RAD_BF16) {
                uint16_t* p = reinterpret_cast<uint16_t*>(row);
                for (int d = 0; d < PHOTON_HD; ++d) {
                    p[d]             = rad_f32_to_bf16(kf[d]);
                    p[PHOTON_HD + d] = rad_f32_to_bf16(vf[d]);
                }
            } else if (kv_dt == RAD_I8) {
                float kam = 1e-6f, vam = 1e-6f;
                for (int d = 0; d < PHOTON_HD; ++d) {
                    kam = std::max(kam, std::fabs(kf[d]));
                    vam = std::max(vam, std::fabs(vf[d]));
                }
                const uint16_t ksh = rad_f32_to_f16(kam / 127.0f);
                const uint16_t vsh = rad_f32_to_f16(vam / 127.0f);
                const float ks = rad_f16_to_f32(ksh);
                const float vs = rad_f16_to_f32(vsh);
                int8_t* kp = reinterpret_cast<int8_t*>(row);
                int8_t* vp = reinterpret_cast<int8_t*>(row + PHOTON_HD);
                for (int d = 0; d < PHOTON_HD; ++d) {
                    kp[d] = (int8_t)std::max(-127.0f, std::min(127.0f, std::round(kf[d] / ks)));
                    vp[d] = (int8_t)std::max(-127.0f, std::min(127.0f, std::round(vf[d] / vs)));
                }
                std::memcpy(row + 2 * PHOTON_HD, &ksh, 2);
                std::memcpy(row + 2 * PHOTON_HD + 2, &vsh, 2);
            } else {
                rad_kv_i4r_put(row, PHOTON_HD, 0, kf);
                rad_kv_i4r_put(row, PHOTON_HD, 1, vf);
            }
        }
    }

    std::vector<uint16_t> h_q((size_t)q_len * n_head * PHOTON_HD);
    for (int r = 0; r < q_len; ++r) {
        for (int h = 0; h < n_head; ++h) {
            for (int d = 0; d < PHOTON_HD; ++d) {
                float qv = (h == 0 && r == q_len - 1) ? ((d % 2 == 0) ? 1.5f : -1.5f) : dist(rng);
                h_q[((size_t)r * n_head + h) * PHOTON_HD + d] = rad_f32_to_bf16(qv);
            }
        }
    }

    const size_t kv_ph_elems = (size_t)n_ph_blocks * n_head_kv * ph_bs * 20;
    std::vector<uint16_t> h_kv_ph_ref(kv_ph_elems, 0);
    std::vector<uint16_t> h_kv_ph_dev(kv_ph_elems, 0);
    std::vector<uint16_t> h_out_ref((size_t)q_len * n_head * PHOTON_HD, 0);
    std::vector<uint16_t> h_out_dev((size_t)q_len * n_head * PHOTON_HD, 0);

    RadTensor u_ref_t[6] = {
        make_t4(h_kv_attn.data(), kv_dt, n_attn_blocks, n_head_kv, attn_bs, row_elems),
        make_t2(h_attn_bt.data(), RAD_I32, n_seq, n_attn_blocks),
        make_t1(h_seqused.data(), RAD_I32, n_seq),
        make_t1(h_cu_prefill.data(), RAD_I32, n_seq + 1),
        make_t2(h_ph_bt.data(), RAD_I32, n_seq, n_ph_blocks),
        make_t4(h_kv_ph_ref.data(), RAD_BF16, n_ph_blocks, n_head_kv, ph_bs, 20),
    };
    RadParam u_p[6] = {
        RAD_INT("max_q_len", seq_len),
        RAD_INT("block_size", ph_bs),
        RAD_INT("attn_block_size", attn_bs),
        RAD_INT("head_dim", PHOTON_HD),
        RAD_INT("n_head_kv", n_head_kv),
        RAD_STR("kv_dtype", dt_name(kv_dt)),
    };
    RadArgs u_ref_a{};
    u_ref_a.t = u_ref_t; u_ref_a.n_t = 6;
    u_ref_a.p = u_p;     u_ref_a.n_p = 6;
    if (photon_ref_kv_update(&u_ref_a, nullptr) != RAD_OK) {
        std::fprintf(stderr, "FAIL: photon_ref_kv_update error\n");
        return false;
    }

    void *d_kv_attn = nullptr, *d_attn_bt = nullptr, *d_seqused = nullptr;
    void *d_cu_pre = nullptr, *d_cu_dec = nullptr, *d_ph_bt = nullptr;
    void *d_kv_ph = nullptr, *d_q = nullptr, *d_out = nullptr;

    HIP_CHECK(hipMalloc(&d_kv_attn, kv_attn_bytes));
    HIP_CHECK(hipMalloc(&d_attn_bt, h_attn_bt.size() * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_seqused, h_seqused.size() * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_cu_pre,  h_cu_prefill.size() * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_cu_dec,  h_cu_dec.size() * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_ph_bt,   h_ph_bt.size() * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_kv_ph,   kv_ph_elems * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_q,       h_q.size() * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_out,     h_out_dev.size() * sizeof(uint16_t)));

    HIP_CHECK(hipMemcpy(d_kv_attn, h_kv_attn.data(), kv_attn_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_attn_bt, h_attn_bt.data(), h_attn_bt.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_seqused, h_seqused.data(), h_seqused.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_cu_pre,  h_cu_prefill.data(), h_cu_prefill.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_cu_dec,  h_cu_dec.data(), h_cu_dec.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ph_bt,   h_ph_bt.data(), h_ph_bt.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_kv_ph,   0, kv_ph_elems * sizeof(uint16_t)));
    HIP_CHECK(hipMemcpy(d_q,       h_q.data(), h_q.size() * sizeof(uint16_t), hipMemcpyHostToDevice));

    RadTensor u_dev_t[6] = {
        make_t4(d_kv_attn, kv_dt, n_attn_blocks, n_head_kv, attn_bs, row_elems),
        make_t2(d_attn_bt, RAD_I32, n_seq, n_attn_blocks),
        make_t1(d_seqused, RAD_I32, n_seq),
        make_t1(d_cu_pre,  RAD_I32, n_seq + 1),
        make_t2(d_ph_bt,   RAD_I32, n_seq, n_ph_blocks),
        make_t4(d_kv_ph,   RAD_BF16, n_ph_blocks, n_head_kv, ph_bs, 20),
    };
    RadArgs u_dev_a{};
    u_dev_a.t = u_dev_t; u_dev_a.n_t = 6;
    u_dev_a.p = u_p;     u_dev_a.n_p = 6;
    int rc = photon_dev_kv_update(&u_dev_a, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    if (rc != RAD_OK) {
        std::fprintf(stderr, "FAIL: photon_dev_kv_update rc=%d\n", rc);
        return false;
    }
    HIP_CHECK(hipMemcpy(h_kv_ph_dev.data(), d_kv_ph, kv_ph_elems * sizeof(uint16_t), hipMemcpyDeviceToHost));

    float max_upd_err = 0.0f;
    for (size_t i = 0; i < kv_ph_elems; ++i) {
        float a = rad_bf16_to_f32(h_kv_ph_ref[i]);
        float b = rad_bf16_to_f32(h_kv_ph_dev[i]);
        max_upd_err = std::max(max_upd_err, std::fabs(a - b));
    }

    RadParam d_p[14] = {
        RAD_INT("max_q_len", q_len),
        RAD_INT("n_head", n_head),
        RAD_INT("n_head_kv", n_head_kv),
        RAD_INT("head_dim", PHOTON_HD),
        RAD_INT("attn_block_size", attn_bs),
        RAD_INT("photon_block_size", ph_bs),
        RAD_STR("kv_dtype", dt_name(kv_dt)),
        RAD_F64("scale", 1.0 / 16.0),
        RAD_INT("n_sink", n_sink),
        RAD_INT("n_recent", n_recent),
        RAD_INT("unfold_blocks", unfold),
        RAD_INT("bg_enable", bg),
        RAD_INT("cumulant_enable", cum),
        RAD_F64("tau_bg", 0.0),
    };
    RadTensor d_ref_t[8] = {
        make_t2(h_q.data(), RAD_BF16, q_len, n_head * PHOTON_HD),
        make_t4(h_kv_attn.data(), kv_dt, n_attn_blocks, n_head_kv, attn_bs, row_elems),
        make_t2(h_attn_bt.data(), RAD_I32, n_seq, n_attn_blocks),
        make_t1(h_seqused.data(), RAD_I32, n_seq),
        make_t4(h_kv_ph_ref.data(), RAD_BF16, n_ph_blocks, n_head_kv, ph_bs, 20),
        make_t2(h_ph_bt.data(), RAD_I32, n_seq, n_ph_blocks),
        make_t1(h_cu_dec.data(), RAD_I32, n_seq + 1),
        make_t2(h_out_ref.data(), RAD_BF16, q_len, n_head * PHOTON_HD),
    };
    RadArgs d_ref_a{};
    d_ref_a.t = d_ref_t; d_ref_a.n_t = 8;
    d_ref_a.p = d_p;     d_ref_a.n_p = 14;
    if (photon_ref_attn_decode(&d_ref_a, nullptr) != RAD_OK) {
        std::fprintf(stderr, "FAIL: photon_ref_attn_decode error\n");
        return false;
    }

    RadTensor d_dev_t[8] = {
        make_t2(d_q, RAD_BF16, q_len, n_head * PHOTON_HD),
        make_t4(d_kv_attn, kv_dt, n_attn_blocks, n_head_kv, attn_bs, row_elems),
        make_t2(d_attn_bt, RAD_I32, n_seq, n_attn_blocks),
        make_t1(d_seqused, RAD_I32, n_seq),
        make_t4(d_kv_ph,   RAD_BF16, n_ph_blocks, n_head_kv, ph_bs, 20),
        make_t2(d_ph_bt,   RAD_I32, n_seq, n_ph_blocks),
        make_t1(d_cu_dec,  RAD_I32, n_seq + 1),
        make_t2(d_out,     RAD_BF16, q_len, n_head * PHOTON_HD),
    };
    RadArgs d_dev_a{};
    d_dev_a.t = d_dev_t; d_dev_a.n_t = 8;
    d_dev_a.p = d_p;     d_dev_a.n_p = 14;
    d_dev_a.scratch = d_scratch;
    d_dev_a.scratch_bytes = scratch_bytes;
    d_dev_a.kv_used_max_h = seq_len;
    d_dev_a.wgp_count = 32;

    rc = photon_dev_attn_decode(&d_dev_a, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    if (rc != RAD_OK) {
        std::fprintf(stderr, "FAIL: photon_dev_attn_decode rc=%d\n", rc);
        return false;
    }
    HIP_CHECK(hipMemcpy(h_out_dev.data(), d_out, h_out_dev.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));

    float max_attn_err = 0.0f;
    for (size_t i = 0; i < h_out_ref.size(); ++i) {
        float a = rad_bf16_to_f32(h_out_ref[i]);
        float b = rad_bf16_to_f32(h_out_dev[i]);
        max_attn_err = std::max(max_attn_err, std::fabs(a - b));
    }

    HIP_CHECK(hipFree(d_kv_attn));
    HIP_CHECK(hipFree(d_attn_bt));
    HIP_CHECK(hipFree(d_seqused));
    HIP_CHECK(hipFree(d_cu_pre));
    HIP_CHECK(hipFree(d_cu_dec));
    HIP_CHECK(hipFree(d_ph_bt));
    HIP_CHECK(hipFree(d_kv_ph));
    HIP_CHECK(hipFree(d_q));
    HIP_CHECK(hipFree(d_out));

    const bool ok = (max_upd_err < 1.5e-2f) && (max_attn_err < 2.0e-2f);
    std::printf("[%s] gqa=%d(%2d/%d) bs=%-2d dt=%-4s seq=%-5d q=%d unfold=%-2d bg=%d cum=%d | kv_upd_err=%.6f attn_err=%.6f\n",
                ok ? "PASS" : "FAIL", n_head / n_head_kv, n_head, n_head_kv, attn_bs,
                dt_name(kv_dt), seq_len, q_len, unfold, bg, cum, max_upd_err, max_attn_err);
    return ok;
}

int main() {
    HIP_CHECK(hipSetDevice(0));
    const int64_t scratch_bytes = photon_dev_attn_scratch(nullptr);
    void* d_scratch = nullptr;
    HIP_CHECK(hipMalloc(&d_scratch, (size_t)scratch_bytes));

    bool all_ok = true;
    const uint32_t dts[3] = { RAD_BF16, RAD_I8, RAD_I4R };
    uint32_t seed = 42;

    /* 1. Qwen4-35B-A3B geometry (gqa=8, 16/2, attn_bs=4) across all 3 KV dtypes */
    for (uint32_t dt : dts) {
        all_ok &= run_case(dt, 16, 2, 4, 256,   1, 128, 512, 8, 1, 1, d_scratch, scratch_bytes, seed++);
        all_ok &= run_case(dt, 16, 2, 4, 1024,  8, 128, 512, 8, 1, 1, d_scratch, scratch_bytes, seed++);
        all_ok &= run_case(dt, 16, 2, 4, 8192,  1, 128, 512, 8, 1, 1, d_scratch, scratch_bytes, seed++);
        all_ok &= run_case(dt, 16, 2, 4, 8192,  8, 128, 512, 8, 1, 1, d_scratch, scratch_bytes, seed++);
        all_ok &= run_case(dt, 16, 2, 4, 32768, 1, 128, 512, 8, 1, 1, d_scratch, scratch_bytes, seed++);
    }
    /* Ablation modes on i4r gqa=8 */
    all_ok &= run_case(RAD_I4R, 16, 2, 4, 8192, 1, 128, 512, 8, 0, 1, d_scratch, scratch_bytes, seed++);
    all_ok &= run_case(RAD_I4R, 16, 2, 4, 8192, 1, 128, 512, 0, 1, 1, d_scratch, scratch_bytes, seed++);
    all_ok &= run_case(RAD_I4R, 16, 2, 4, 8192, 1, 128, 512, 8, 1, 0, d_scratch, scratch_bytes, seed++);

    /* 2. Qwen3.8-Flash-Next geometry (r9700x2-extreme: gqa=6, TP=2 12/2 & TP=1 24/4, attn_bs=4 & 16) */
    all_ok &= run_case(RAD_BF16, 12, 2,  4,  1024, 8, 128, 512, 8, 1, 1, d_scratch, scratch_bytes, seed++);
    all_ok &= run_case(RAD_BF16, 12, 2,  4, 16384, 1, 128, 512, 8, 1, 1, d_scratch, scratch_bytes, seed++);
    all_ok &= run_case(RAD_BF16, 12, 2,  4, 16384, 8, 128, 512, 8, 1, 1, d_scratch, scratch_bytes, seed++);
    all_ok &= run_case(RAD_BF16, 24, 4, 16, 16384, 8, 128, 512, 8, 1, 1, d_scratch, scratch_bytes, seed++);
    all_ok &= run_case(RAD_I4R,  12, 2,  4, 16384, 8, 128, 512, 8, 1, 1, d_scratch, scratch_bytes, seed++);
    all_ok &= run_case(RAD_I8,   12, 2,  4, 16384, 8, 128, 512, 8, 1, 1, d_scratch, scratch_bytes, seed++);

    HIP_CHECK(hipFree(d_scratch));
    std::printf("\nOVERALL: %s\n", all_ok ? "ALL PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
