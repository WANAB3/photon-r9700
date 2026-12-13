/* photon_r4d_ref.cpp -- Schemas, constraints, argument parsers, and FP32 host reference oracles
 * for PHOTON-R4D (photon_kv_update + photon_attn_decode).
 */
#include "photon_r4d.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace {

#define PI(k)  { (k), RAD_P_INT, RAD_REQUIRED, 0 }
#define PF(k)  { (k), RAD_P_F64, RAD_REQUIRED, 0 }
#define PS(k)  { (k), RAD_P_STR, RAD_REQUIRED, 0 }

const RadParamSpec kKvUpdateParams[] = {
    PI("max_q_len"),
    PI("block_size"),
    PI("attn_block_size"),
    PI("head_dim"),
    PI("n_head_kv"),
    PS("kv_dtype"),
};

const RadOperandSpec kKvUpdateOperands[] = {
    { "kv_attn",    RAD_OPD_IN,  0 },
    { "attn_bt",    RAD_OPD_IN,  0 },
    { "seqused",    RAD_OPD_IN,  0 },
    { "cu_seqlens", RAD_OPD_IN,  0 },
    { "photon_bt",  RAD_OPD_IN,  0 },
    { "kv_photon",  RAD_OPD_OUT, 0 },
};

const RadParamSpec kAttnDecodeParams[] = {
    PI("max_q_len"),
    PI("n_head"),
    PI("n_head_kv"),
    PI("head_dim"),
    PI("attn_block_size"),
    PI("photon_block_size"),
    PS("kv_dtype"),
    PF("scale"),
    PI("n_sink"),
    PI("n_recent"),
    PI("unfold_blocks"),
    PI("bg_enable"),
    PI("cumulant_enable"),
    PF("tau_bg"),
};

const RadOperandSpec kAttnDecodeOperands[] = {
    { "q",          RAD_OPD_IN,  0 },
    { "kv_attn",    RAD_OPD_IN,  0 },
    { "attn_bt",    RAD_OPD_IN,  0 },
    { "seqused",    RAD_OPD_IN,  0 },
    { "kv_photon",  RAD_OPD_IN,  0 },
    { "photon_bt",  RAD_OPD_IN,  0 },
    { "cu_seqlens", RAD_OPD_IN,  0 },
    { "out",        RAD_OPD_OUT, 0 },
};

#undef PI
#undef PF
#undef PS

const RadOpSchema kSchemas[PHOTON_N_OPS] = {
    {
        "photon_kv_update",
        kKvUpdateParams, (int)(sizeof kKvUpdateParams / sizeof kKvUpdateParams[0]),
        kKvUpdateOperands, (int)(sizeof kKvUpdateOperands / sizeof kKvUpdateOperands[0]),
        "PHOTON-R4D semigroup summary update: reduces completed 64-token coarse KV blocks "
        "from kv_attn (bf16/i8/i4r) into kv_photon [mu_k, var_k, k_min, k_max, v_bar] (5 x 256 bf16)."
    },
    {
        "photon_attn_decode",
        kAttnDecodeParams, (int)(sizeof kAttnDecodeParams / sizeof kAttnDecodeParams[0]),
        kAttnDecodeOperands, (int)(sizeof kAttnDecodeOperands / sizeof kAttnDecodeOperands[0]),
        "PHOTON-R4D exact (<= budget) and 2-tier semigroup (> budget) GQA decode/verify attention: "
        "Tier 1 exact sink + recent + verify-batched Quest AABB top-K unfolded blocks, Tier 2 semigroup "
        "background with 2nd-cumulant correction inside the same unified online softmax."
    },
};

const RadConstraint kKvUpdateC[] = {
    RAD_CGE("max_q_len", 1),
    RAD_CEQ("block_size", 64),
    RAD_CGE("attn_block_size", 4),
    RAD_CLE("attn_block_size", 16),
    RAD_CEQ("head_dim", 256),
    RAD_CGE("n_head_kv", 1),
    RAD_CLE("n_head_kv", 8),
    RAD_CIN("kv_dtype", "bf16,i8,i4r"),
};

const RadConstraint kAttnDecodeC[] = {
    RAD_CGE("max_q_len", 1),
    RAD_CLE("max_q_len", 16),
    RAD_CGE("n_head", 1),
    RAD_CLE("n_head", 64),
    RAD_CGE("n_head_kv", 1),
    RAD_CLE("n_head_kv", 8),
    RAD_CEQ("head_dim", 256),
    RAD_CGE("attn_block_size", 4),
    RAD_CLE("attn_block_size", 16),
    RAD_CEQ("photon_block_size", 64),
    RAD_CIN("kv_dtype", "bf16,i8,i4r"),
};

inline int photon_args_getf64(const RadArgs* a, const char* key, double* out) {
    if (!a || !key) return 0;
    for (int i = 0; i < a->n_p; ++i)
        if (a->p[i].kind == RAD_P_F64 && std::strcmp(a->p[i].key, key) == 0) {
            if (out) *out = a->p[i].dval;
            return 1;
        }
    return 0;
}

inline uint32_t parse_kv_dtype_str(const char* s) {
    if (!s) return 0;
    if (std::strcmp(s, "bf16") == 0) return RAD_BF16;
    if (std::strcmp(s, "i8")   == 0) return RAD_I8;
    if (std::strcmp(s, "i4r")  == 0) return RAD_I4R;
    return 0;
}

inline int64_t kv_elem_bytes(uint32_t dt) {
    return dt == RAD_BF16 ? 2 : 1;
}

inline int64_t kv_expected_row_elems(uint32_t dt, int64_t hd) {
    if (dt == RAD_BF16) return 2 * hd;
    if (dt == RAD_I8)   return 2 * hd + 4;
    if (dt == RAD_I4R)  return hd + 4;
    return 0;
}

inline void decode_kv_row_host(const uint8_t* row, uint32_t dt, float* k_out, float* v_out) {
    constexpr int HD = PHOTON_HD;
    if (dt == RAD_BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(row);
        for (int d = 0; d < HD; ++d) {
            k_out[d] = rad_bf16_to_f32(p[d]);
            v_out[d] = rad_bf16_to_f32(p[HD + d]);
        }
    } else if (dt == RAD_I8) {
        const int8_t* kp = reinterpret_cast<const int8_t*>(row);
        const int8_t* vp = reinterpret_cast<const int8_t*>(row + HD);
        uint16_t ksh = 0, vsh = 0;
        std::memcpy(&ksh, row + 2 * HD, 2);
        std::memcpy(&vsh, row + 2 * HD + 2, 2);
        const float ks = rad_f16_to_f32(ksh);
        const float vs = rad_f16_to_f32(vsh);
        for (int d = 0; d < HD; ++d) {
            k_out[d] = (float)kp[d] * ks;
            v_out[d] = (float)vp[d] * vs;
        }
    } else { /* RAD_I4R */
        uint16_t ksh = 0, vsh = 0;
        std::memcpy(&ksh, row + HD, 2);
        std::memcpy(&vsh, row + HD + 2, 2);
        const float ks = rad_f16_to_f32(ksh);
        const float vs = rad_f16_to_f32(vsh);
        for (int j = 0; j < HD / 2; ++j) {
            const uint8_t kb = row[j];
            const uint8_t vb = row[HD / 2 + j];
            const int k_lo = (int)((int8_t)(kb << 4) >> 4);
            const int k_hi = (int)((int8_t)kb >> 4);
            const int v_lo = (int)((int8_t)(vb << 4) >> 4);
            const int v_hi = (int)((int8_t)vb >> 4);
            k_out[2 * j]     = (ks == 0.0f) ? 0.0f : ((float)k_lo + 0.5f) * ks;
            k_out[2 * j + 1] = (ks == 0.0f) ? 0.0f : ((float)k_hi + 0.5f) * ks;
            v_out[2 * j]     = (vs == 0.0f) ? 0.0f : ((float)v_lo + 0.5f) * vs;
            v_out[2 * j + 1] = (vs == 0.0f) ? 0.0f : ((float)v_hi + 0.5f) * vs;
        }
    }
}

} /* namespace */

int photon_r4d_schema_count() { return PHOTON_N_OPS; }

const RadOpSchema* photon_r4d_schema_at(int i) {
    return (i >= 0 && i < PHOTON_N_OPS) ? &kSchemas[i] : nullptr;
}

RadKernelInfo photon_r4d_row(int i, RadLaunchFn launch, RadScratchFn scratch) {
    RadKernelInfo r{};
    if (i == 0) {
        r.name = "photon_r4d_kv_update";
        r.op = "photon_kv_update";
        r.family = "kv";
        r.computes = "PHOTON-R4D 16-token coarse block semigroup summary update "
                     "[mu_k, var_k, k_min, k_max, v_bar] into kv_photon (bf16/i8/i4r)";
        r.shape = "head_dim=256, block_size=16, attn_block_size in {4,16}, n_head_kv in 1..8";
        r.dtypes = "kv_attn in {bf16,i8,i4r}, kv_photon bf16";
        r.domain = RAD_DOMAIN_DEVICE;
        r.priority = 100;
        r.constraints = kKvUpdateC;
        r.n_constraints = (int)(sizeof kKvUpdateC / sizeof kKvUpdateC[0]);
        r.launch = launch;
        r.scratch = nullptr;
    } else if (i == 1) {
        r.name = "photon_r4d_attn_decode";
        r.op = "photon_attn_decode";
        r.family = "attn";
        r.computes = "PHOTON-R4D exact (<= budget) and 2-tier semigroup (> budget) GQA decode/verify "
                     "attention with verify-batched Quest AABB top-K unfolding and 2nd-cumulant background";
        r.shape = "head_dim=256, max_q_len<=16, photon_block_size=16, attn_block_size in {4,16}";
        r.dtypes = "bf16 q/out, kv_attn in {bf16,i8,i4r}, kv_photon bf16, f32 softmax";
        r.domain = RAD_DOMAIN_DEVICE;
        r.priority = 100;
        r.constraints = kAttnDecodeC;
        r.n_constraints = (int)(sizeof kAttnDecodeC / sizeof kAttnDecodeC[0]);
        r.launch = launch;
        r.scratch = scratch;
    }
    return r;
}

int photon_parse_kv_update(const RadArgs* a, PhotonKvUpdateCall* out) {
    if (!a || !out || a->n_t < 6) return RAD_E_INVAL;
    for (int i = 0; i < 6; ++i)
        if (!a->t[i].data) return RAD_E_INVAL;

    const RadTensor& kv_attn = a->t[0];
    const RadTensor& attn_bt = a->t[1];
    const RadTensor& seqused = a->t[2];
    const RadTensor& cu      = a->t[3];
    const RadTensor& ph_bt   = a->t[4];
    const RadTensor& kv_ph   = a->t[5];

    long long max_q_len = 0, ph_bs = 0, attn_bs = 0, hd = 0, n_hkv = 0;
    if (!rad_args_geti(a, "max_q_len", &max_q_len) ||
        !rad_args_geti(a, "block_size", &ph_bs) ||
        !rad_args_geti(a, "attn_block_size", &attn_bs) ||
        !rad_args_geti(a, "head_dim", &hd) ||
        !rad_args_geti(a, "n_head_kv", &n_hkv))
        return RAD_E_INVAL;

    const uint32_t kv_dt = parse_kv_dtype_str(rad_args_gets(a, "kv_dtype"));
    if (!kv_dt || hd != PHOTON_HD || ph_bs != PHOTON_COARSE_BS ||
        (attn_bs != 4 && attn_bs != 16) || n_hkv < 1 || n_hkv > 8 || max_q_len < 1)
        return RAD_E_SHAPE;

    if (kv_attn.dtype != kv_dt || kv_ph.dtype != RAD_BF16 ||
        attn_bt.dtype != RAD_I32 || seqused.dtype != RAD_I32 ||
        cu.dtype != RAD_I32 || ph_bt.dtype != RAD_I32)
        return RAD_E_DTYPE;

    if (kv_attn.rank != 4 || kv_ph.rank != 4 || attn_bt.rank != 2 || ph_bt.rank != 2 ||
        seqused.rank != 1 || cu.rank != 1)
        return RAD_E_SHAPE;

    const int64_t n_seq = seqused.shape[0];
    if (n_seq <= 0 || attn_bt.shape[0] != n_seq || ph_bt.shape[0] != n_seq || cu.shape[0] != n_seq + 1)
        return RAD_E_SHAPE;
    if (kv_attn.shape[1] != n_hkv || kv_attn.shape[2] != attn_bs ||
        kv_attn.shape[3] != kv_expected_row_elems(kv_dt, hd) || kv_attn.stride[3] != 1)
        return RAD_E_SHAPE;
    if (kv_ph.shape[1] != n_hkv || kv_ph.shape[2] != PHOTON_COARSE_BS ||
        kv_ph.shape[3] != 20 || kv_ph.stride[3] != 1)
        return RAD_E_SHAPE;
    if (attn_bt.stride[1] != 1 || ph_bt.stride[1] != 1 || seqused.stride[0] != 1 || cu.stride[0] != 1)
        return RAD_E_STRIDE;

    const int64_t eb = kv_elem_bytes(kv_dt);
    PhotonKvUpdateCall c{};
    c.kv_attn    = kv_attn.data;
    c.attn_bt    = (const int32_t*)attn_bt.data;
    c.seqused    = (const int32_t*)seqused.data;
    c.cu_seqlens = (const int32_t*)cu.data;
    c.photon_bt  = (const int32_t*)ph_bt.data;
    c.kv_photon  = (uint16_t*)kv_ph.data;

    c.n_seq          = n_seq;
    c.max_q_len      = max_q_len;
    c.n_head_kv      = n_hkv;
    c.head_dim       = hd;
    c.attn_bs        = attn_bs;
    c.photon_bs      = ph_bs;
    c.attn_bt_ld     = attn_bt.stride[0];
    c.attn_bt_cols   = attn_bt.shape[1];
    c.photon_bt_ld   = ph_bt.stride[0];
    c.photon_bt_cols = ph_bt.shape[1];
    c.kv_attn_block_stride_bytes   = kv_attn.stride[0] * eb;
    c.kv_attn_head_stride_bytes    = kv_attn.stride[1] * eb;
    c.kv_attn_slot_stride_bytes    = kv_attn.stride[2] * eb;
    c.kv_photon_block_stride_elems = kv_ph.stride[0];
    c.kv_photon_head_stride_elems  = kv_ph.stride[1];
    c.kv_dtype = kv_dt;

    *out = c;
    return RAD_OK;
}

int photon_parse_attn_decode(const RadArgs* a, PhotonAttnDecodeCall* out) {
    if (!a || !out || a->n_t < 8) return RAD_E_INVAL;
    for (int i = 0; i < 8; ++i)
        if (!a->t[i].data) return RAD_E_INVAL;

    const RadTensor& q       = a->t[0];
    const RadTensor& kv_attn = a->t[1];
    const RadTensor& attn_bt = a->t[2];
    const RadTensor& seqused = a->t[3];
    const RadTensor& kv_ph   = a->t[4];
    const RadTensor& ph_bt   = a->t[5];
    const RadTensor& cu      = a->t[6];
    const RadTensor& o       = a->t[7];

    long long max_q_len = 0, n_head = 0, n_hkv = 0, hd = 0, attn_bs = 0, ph_bs = 0;
    long long n_sink = 0, n_recent = 0, unfold = 0, bg = 1, cum = 1;
    double scale = 0.0, tau_bg = 0.0;
    if (!rad_args_geti(a, "max_q_len", &max_q_len) ||
        !rad_args_geti(a, "n_head", &n_head) ||
        !rad_args_geti(a, "n_head_kv", &n_hkv) ||
        !rad_args_geti(a, "head_dim", &hd) ||
        !rad_args_geti(a, "attn_block_size", &attn_bs) ||
        !rad_args_geti(a, "photon_block_size", &ph_bs) ||
        !photon_args_getf64(a, "scale", &scale) ||
        !rad_args_geti(a, "n_sink", &n_sink) ||
        !rad_args_geti(a, "n_recent", &n_recent) ||
        !rad_args_geti(a, "unfold_blocks", &unfold) ||
        !rad_args_geti(a, "bg_enable", &bg) ||
        !rad_args_geti(a, "cumulant_enable", &cum) ||
        !photon_args_getf64(a, "tau_bg", &tau_bg))
        return RAD_E_INVAL;

    const uint32_t kv_dt = parse_kv_dtype_str(rad_args_gets(a, "kv_dtype"));
    if (!kv_dt || hd != PHOTON_HD || ph_bs != PHOTON_COARSE_BS ||
        (attn_bs != 4 && attn_bs != 16) || n_hkv < 1 || n_hkv > 8 ||
        n_head < n_hkv || (n_head % n_hkv) != 0 || max_q_len < 1 || max_q_len > 16 ||
        !std::isfinite(scale) || scale <= 0.0 || !std::isfinite(tau_bg) ||
        n_sink < 0 || n_recent < 0 || unfold < 0 || unfold > PHOTON_MAX_UNFOLD)
        return RAD_E_SHAPE;

    const int64_t gqa = n_head / n_hkv;
    if (gqa < 1 || gqa > 16) return RAD_E_SHAPE;

    if (q.dtype != RAD_BF16 || o.dtype != RAD_BF16 ||
        kv_attn.dtype != kv_dt || kv_ph.dtype != RAD_BF16 ||
        attn_bt.dtype != RAD_I32 || seqused.dtype != RAD_I32 ||
        ph_bt.dtype != RAD_I32 || cu.dtype != RAD_I32)
        return RAD_E_DTYPE;

    if (q.rank < 2 || o.rank < 2 || kv_attn.rank != 4 || kv_ph.rank != 4 ||
        attn_bt.rank != 2 || ph_bt.rank != 2 || seqused.rank != 1 || cu.rank != 1)
        return RAD_E_SHAPE;

    const int64_t total_q = q.shape[0];
    const int64_t n_seq   = seqused.shape[0];
    if (total_q <= 0 || n_seq <= 0 || o.shape[0] != total_q ||
        attn_bt.shape[0] != n_seq || ph_bt.shape[0] != n_seq || cu.shape[0] != n_seq + 1)
        return RAD_E_SHAPE;

    int64_t q_row_stride = 0, o_row_stride = 0;
    if (q.rank == 2) {
        if (q.shape[1] != n_head * hd || q.stride[1] != 1) return RAD_E_SHAPE;
        q_row_stride = q.stride[0];
    } else if (q.rank == 3) {
        if (q.shape[1] != n_head || q.shape[2] != hd || q.stride[2] != 1 || q.stride[1] != hd)
            return RAD_E_SHAPE;
        q_row_stride = q.stride[0];
    } else {
        return RAD_E_SHAPE;
    }

    if (o.rank == 2) {
        if (o.shape[1] != n_head * hd || o.stride[1] != 1) return RAD_E_SHAPE;
        o_row_stride = o.stride[0];
    } else if (o.rank == 3) {
        if (o.shape[1] != n_head || o.shape[2] != hd || o.stride[2] != 1 || o.stride[1] != hd)
            return RAD_E_SHAPE;
        o_row_stride = o.stride[0];
    } else {
        return RAD_E_SHAPE;
    }

    if (kv_attn.shape[1] != n_hkv || kv_attn.shape[2] != attn_bs ||
        kv_attn.shape[3] != kv_expected_row_elems(kv_dt, hd) || kv_attn.stride[3] != 1)
        return RAD_E_SHAPE;
    if (kv_ph.shape[1] != n_hkv || kv_ph.shape[2] != PHOTON_COARSE_BS ||
        kv_ph.shape[3] != 20 || kv_ph.stride[3] != 1)
        return RAD_E_SHAPE;
    if (attn_bt.stride[1] != 1 || ph_bt.stride[1] != 1 || seqused.stride[0] != 1 || cu.stride[0] != 1)
        return RAD_E_STRIDE;

    const int64_t eb = kv_elem_bytes(kv_dt);
    PhotonAttnDecodeCall c{};
    c.q          = (const uint16_t*)q.data;
    c.kv_attn    = kv_attn.data;
    c.attn_bt    = (const int32_t*)attn_bt.data;
    c.seqused    = (const int32_t*)seqused.data;
    c.kv_photon  = (const uint16_t*)kv_ph.data;
    c.photon_bt  = (const int32_t*)ph_bt.data;
    c.cu_seqlens = (const int32_t*)cu.data;
    c.out        = (uint16_t*)o.data;

    c.total_q        = total_q;
    c.max_q_len      = max_q_len;
    c.n_seq          = n_seq;
    c.n_head         = n_head;
    c.n_head_kv      = n_hkv;
    c.gqa            = gqa;
    c.head_dim       = hd;
    c.attn_bs        = attn_bs;
    c.photon_bs      = ph_bs;
    c.q_row_stride   = q_row_stride;
    c.out_row_stride = o_row_stride;
    c.attn_bt_ld     = attn_bt.stride[0];
    c.attn_bt_cols   = attn_bt.shape[1];
    c.photon_bt_ld   = ph_bt.stride[0];
    c.photon_bt_cols = ph_bt.shape[1];
    c.kv_attn_block_stride_bytes   = kv_attn.stride[0] * eb;
    c.kv_attn_head_stride_bytes    = kv_attn.stride[1] * eb;
    c.kv_attn_slot_stride_bytes    = kv_attn.stride[2] * eb;
    c.kv_photon_block_stride_elems = kv_ph.stride[0];
    c.kv_photon_head_stride_elems  = kv_ph.stride[1];

    c.kv_dtype        = kv_dt;
    c.scale           = (float)scale;
    c.n_sink          = (int32_t)n_sink;
    c.n_recent        = (int32_t)n_recent;
    c.unfold_blocks   = (int32_t)unfold;
    c.bg_enable       = (int32_t)(bg != 0 ? 1 : 0);
    c.cumulant_enable = (int32_t)(cum != 0 ? 1 : 0);
    c.tau_bg          = (float)tau_bg;
    c.kv_used_max_h   = a->kv_used_max_h;
    c.wgp_count       = a->wgp_count > 0 ? a->wgp_count : 32;

    *out = c;
    return RAD_OK;
}

void photon_semigroup_merge_f32(
    int64_t n_a, const PhotonSemigroupBlockF32& a,
    int64_t n_b, const PhotonSemigroupBlockF32& b,
    PhotonSemigroupBlockF32* out)
{
    if (!out) return;
    if (n_a <= 0) { *out = b; return; }
    if (n_b <= 0) { *out = a; return; }
    const double na = (double)n_a;
    const double nb = (double)n_b;
    const double nab = na + nb;
    const double wb = nb / nab;
    const double w_cross = (na * nb) / (nab * nab);
    const double wa = na / nab;

    PhotonSemigroupBlockF32 res{};
    for (int d = 0; d < PHOTON_HD; ++d) {
        const double dk = (double)b.mu_k[d] - (double)a.mu_k[d];
        const double mu = (double)a.mu_k[d] + wb * dk;
        const double var = wa * (double)a.var_k[d] + wb * (double)b.var_k[d] + w_cross * (dk * dk);
        res.mu_k[d]  = (float)mu;
        res.var_k[d] = (float)std::max(0.0, var);
        res.k_min[d] = std::min(a.k_min[d], b.k_min[d]);
        res.k_max[d] = std::max(a.k_max[d], b.k_max[d]);
        res.v_bar[d] = (float)((double)a.v_bar[d] + wb * ((double)b.v_bar[d] - (double)a.v_bar[d]));
    }
    *out = res;
}

void photon_semigroup_merge_bf16(
    int64_t n_a, const uint16_t* page_a,
    int64_t n_b, const uint16_t* page_b,
    uint16_t* page_out)
{
    if (!page_a || !page_b || !page_out) return;
    PhotonSemigroupBlockF32 a{}, b{}, m{};
    for (int d = 0; d < PHOTON_HD; ++d) {
        a.mu_k[d]  = rad_bf16_to_f32(page_a[0 * PHOTON_HD + d]);
        a.var_k[d] = rad_bf16_to_f32(page_a[1 * PHOTON_HD + d]);
        a.k_min[d] = rad_bf16_to_f32(page_a[2 * PHOTON_HD + d]);
        a.k_max[d] = rad_bf16_to_f32(page_a[3 * PHOTON_HD + d]);
        a.v_bar[d] = rad_bf16_to_f32(page_a[4 * PHOTON_HD + d]);

        b.mu_k[d]  = rad_bf16_to_f32(page_b[0 * PHOTON_HD + d]);
        b.var_k[d] = rad_bf16_to_f32(page_b[1 * PHOTON_HD + d]);
        b.k_min[d] = rad_bf16_to_f32(page_b[2 * PHOTON_HD + d]);
        b.k_max[d] = rad_bf16_to_f32(page_b[3 * PHOTON_HD + d]);
        b.v_bar[d] = rad_bf16_to_f32(page_b[4 * PHOTON_HD + d]);
    }
    photon_semigroup_merge_f32(n_a, a, n_b, b, &m);
    for (int d = 0; d < PHOTON_HD; ++d) {
        page_out[0 * PHOTON_HD + d] = rad_f32_to_bf16(m.mu_k[d]);
        page_out[1 * PHOTON_HD + d] = rad_f32_to_bf16(m.var_k[d]);
        page_out[2 * PHOTON_HD + d] = rad_f32_to_bf16(m.k_min[d]);
        page_out[3 * PHOTON_HD + d] = rad_f32_to_bf16(m.k_max[d]);
        page_out[4 * PHOTON_HD + d] = rad_f32_to_bf16(m.v_bar[d]);
    }
}

extern "C" int photon_ref_kv_update(const RadArgs* a, RadStream) {
    PhotonKvUpdateCall c{};
    const int rc = photon_parse_kv_update(a, &c);
    if (rc != RAD_OK) return rc;

    const uint8_t* kv_base = (const uint8_t*)c.kv_attn;
    float k_buf[PHOTON_HD], v_buf[PHOTON_HD];

    for (int64_t s = 0; s < c.n_seq; ++s) {
        const int64_t L = c.seqused[s];
        const int64_t q_len = c.cu_seqlens[s + 1] - c.cu_seqlens[s];
        if (L <= 0 || q_len <= 0) continue;
        int64_t b_start = (L - q_len) / PHOTON_COARSE_BS;
        if (b_start < 0) b_start = 0;
        int64_t b_end = L / PHOTON_COARSE_BS;
        if (b_end > c.photon_bt_cols) b_end = c.photon_bt_cols;

        for (int64_t b = b_start; b < b_end; ++b) {
            const int32_t pblock = c.photon_bt[s * c.photon_bt_ld + b];
            if (pblock < 0) continue;

            for (int64_t h = 0; h < c.n_head_kv; ++h) {
                /* Numerically stable Chan / Welford online monoid accumulation (zero catastrophic
                 * cancellation when |mu| >> sigma, associative across power-of-two sub-blocks). */
                float mu[PHOTON_HD]  = {};
                float m2[PHOTON_HD]  = {};
                float k_min[PHOTON_HD];
                float k_max[PHOTON_HD];
                float vb[PHOTON_HD]  = {};
                for (int d = 0; d < PHOTON_HD; ++d) {
                    k_min[d] =  std::numeric_limits<float>::infinity();
                    k_max[d] = -std::numeric_limits<float>::infinity();
                }

                for (int t_off = 0; t_off < PHOTON_COARSE_BS; ++t_off) {
                    const int64_t tok = b * PHOTON_COARSE_BS + t_off;
                    const int64_t ab_idx = tok / c.attn_bs;
                    const int64_t slot   = tok % c.attn_bs;
                    const int32_t ablock = c.attn_bt[s * c.attn_bt_ld + ab_idx];
                    const uint8_t* row = kv_base
                        + (int64_t)ablock * c.kv_attn_block_stride_bytes
                        + h * c.kv_attn_head_stride_bytes
                        + slot * c.kv_attn_slot_stride_bytes;
                    decode_kv_row_host(row, c.kv_dtype, k_buf, v_buf);
                    const float inv_n = 1.0f / (float)(t_off + 1);
                    for (int d = 0; d < PHOTON_HD; ++d) {
                        const float kv = k_buf[d];
                        const float dk = kv - mu[d];
                        mu[d] += dk * inv_n;
                        m2[d] += dk * (kv - mu[d]);
                        if (kv < k_min[d]) k_min[d] = kv;
                        if (kv > k_max[d]) k_max[d] = kv;
                        vb[d] += (v_buf[d] - vb[d]) * inv_n;
                    }
                }

                uint16_t* dst = c.kv_photon
                    + (int64_t)pblock * c.kv_photon_block_stride_elems
                    + h * c.kv_photon_head_stride_elems;
                constexpr float inv64 = 1.0f / 64.0f;
                for (int d = 0; d < PHOTON_HD; ++d) {
                    const float var = std::max(0.0f, m2[d] * inv64);
                    dst[0 * PHOTON_HD + d] = rad_f32_to_bf16(mu[d]);
                    dst[1 * PHOTON_HD + d] = rad_f32_to_bf16(var);
                    dst[2 * PHOTON_HD + d] = rad_f32_to_bf16(k_min[d]);
                    dst[3 * PHOTON_HD + d] = rad_f32_to_bf16(k_max[d]);
                    dst[4 * PHOTON_HD + d] = rad_f32_to_bf16(vb[d]);
                }
            }
        }
    }
    return RAD_OK;
}

extern "C" int photon_ref_attn_decode(const RadArgs* a, RadStream) {
    PhotonAttnDecodeCall c{};
    const int rc = photon_parse_attn_decode(a, &c);
    if (rc != RAD_OK) return rc;

    const uint8_t* kv_base = (const uint8_t*)c.kv_attn;
    const int rot_mask = (c.kv_dtype == RAD_I4R) ? rad_kv_i4r_rot_mask() : 0;
    const bool rot_k = (rot_mask & RAD_KV_I4R_ROT_K) != 0;
    const bool rot_v = (rot_mask & RAD_KV_I4R_ROT_V) != 0;

    float k_buf[PHOTON_HD], v_buf[PHOTON_HD];
    const float log64 = std::log(64.0f);

    for (int64_t s = 0; s < c.n_seq; ++s) {
        const int64_t r0 = c.cu_seqlens[s];
        const int64_t r1 = c.cu_seqlens[s + 1];
        const int64_t q_len_s = r1 - r0;
        const int64_t seq_L   = c.seqused[s];
        if (q_len_s <= 0) continue;

        const int64_t L_min = std::max<int64_t>(0, seq_L - q_len_s + 1);
        const int64_t n_complete_common = L_min / PHOTON_COARSE_BS;
        const int64_t sink_blocks = c.n_sink / PHOTON_COARSE_BS;
        const int64_t recent_blocks = c.n_recent / PHOTON_COARSE_BS;
        const int64_t mid_start = std::min(sink_blocks, n_complete_common);
        const int64_t mid_end   = std::max(mid_start, n_complete_common - recent_blocks);
        const int64_t n_mid     = mid_end - mid_start;
        const bool exact_mode   = (n_mid <= c.unfold_blocks);

        for (int64_t h_kv = 0; h_kv < c.n_head_kv; ++h_kv) {
            std::vector<float> q_rot((size_t)q_len_s * (size_t)c.gqa * PHOTON_HD);
            for (int64_t qi = 0; qi < q_len_s; ++qi) {
                const int64_t r = r0 + qi;
                for (int64_t g = 0; g < c.gqa; ++g) {
                    const int64_t h_q = h_kv * c.gqa + g;
                    const uint16_t* qp = c.q + r * c.q_row_stride + h_q * PHOTON_HD;
                    float* qr = q_rot.data() + ((size_t)qi * (size_t)c.gqa + (size_t)g) * PHOTON_HD;
                    for (int d = 0; d < PHOTON_HD; ++d) qr[d] = rad_bf16_to_f32(qp[d]);
                    if (rot_k) rad_kv_i4r_fwd(qr, PHOTON_HD);
                }
            }

            std::vector<uint8_t> is_unfolded;
            std::vector<int32_t> selected;
            if (!exact_mode) {
                is_unfolded.assign((size_t)n_mid, 0);
                if (c.unfold_blocks > 0) {
                    std::vector<std::pair<float, int32_t>> scored((size_t)n_mid);
                    for (int64_t m = 0; m < n_mid; ++m) {
                        const int64_t b = mid_start + m;
                        const int32_t pblock = c.photon_bt[s * c.photon_bt_ld + b];
                        const uint16_t* pg = c.kv_photon
                            + (int64_t)pblock * c.kv_photon_block_stride_elems
                            + h_kv * c.kv_photon_head_stride_elems;
                        const uint16_t* kmin_p = pg + 2 * PHOTON_HD;
                        const uint16_t* kmax_p = pg + 3 * PHOTON_HD;
                        float best_ub = -std::numeric_limits<float>::infinity();
                        for (int64_t qi = 0; qi < q_len_s; ++qi) {
                            for (int64_t g = 0; g < c.gqa; ++g) {
                                const float* qr = q_rot.data() + ((size_t)qi * (size_t)c.gqa + (size_t)g) * PHOTON_HD;
                                float ub = 0.0f;
                                for (int d = 0; d < PHOTON_HD; ++d) {
                                    const float qv = qr[d];
                                    const float a0 = qv * rad_bf16_to_f32(kmin_p[d]);
                                    const float a1 = qv * rad_bf16_to_f32(kmax_p[d]);
                                    ub += (a0 > a1) ? a0 : a1;
                                }
                                ub *= c.scale;
                                if (ub > best_ub) best_ub = ub;
                            }
                        }
                        scored[(size_t)m] = { best_ub, (int32_t)b };
                    }
                    std::partial_sort(
                        scored.begin(), scored.begin() + c.unfold_blocks, scored.end(),
                        [](const auto& x, const auto& y) {
                            if (x.first != y.first) return x.first > y.first;
                            return x.second < y.second;
                        });
                    selected.reserve((size_t)c.unfold_blocks);
                    for (int k = 0; k < c.unfold_blocks; ++k) {
                        const int32_t b = scored[(size_t)k].second;
                        selected.push_back(b);
                        is_unfolded[(size_t)(b - mid_start)] = 1;
                    }
                }
            }

            for (int64_t qi = 0; qi < q_len_s; ++qi) {
                const int64_t r = r0 + qi;
                const int64_t L = seq_L - q_len_s + 1 + qi;
                if (L <= 0) {
                    for (int64_t g = 0; g < c.gqa; ++g) {
                        uint16_t* dst = c.out + r * c.out_row_stride + (h_kv * c.gqa + g) * PHOTON_HD;
                        std::memset(dst, 0, PHOTON_HD * sizeof(uint16_t));
                    }
                    continue;
                }

                for (int64_t g = 0; g < c.gqa; ++g) {
                    const int64_t h_q = h_kv * c.gqa + g;
                    const float* qr = q_rot.data() + ((size_t)qi * (size_t)c.gqa + (size_t)g) * PHOTON_HD;
                    float m_max = -std::numeric_limits<float>::infinity();
                    float l_sum = 0.0f;
                    float acc[PHOTON_HD] = {};

                    auto attend_token = [&](int64_t tok) {
                        const int64_t ab_idx = tok / c.attn_bs;
                        const int64_t slot   = tok % c.attn_bs;
                        const int32_t ablock = c.attn_bt[s * c.attn_bt_ld + ab_idx];
                        const uint8_t* row = kv_base
                            + (int64_t)ablock * c.kv_attn_block_stride_bytes
                            + h_kv * c.kv_attn_head_stride_bytes
                            + slot * c.kv_attn_slot_stride_bytes;
                        decode_kv_row_host(row, c.kv_dtype, k_buf, v_buf);
                        float dot = 0.0f;
                        for (int d = 0; d < PHOTON_HD; ++d) dot += qr[d] * k_buf[d];
                        const float logit = dot * c.scale;
                        const float new_m = std::max(m_max, logit);
                        const float alpha = (l_sum == 0.0f) ? 0.0f : std::exp(m_max - new_m);
                        const float p     = std::exp(logit - new_m);
                        l_sum = l_sum * alpha + p;
                        for (int d = 0; d < PHOTON_HD; ++d) acc[d] = acc[d] * alpha + p * v_buf[d];
                        m_max = new_m;
                    };

                    if (exact_mode) {
                        for (int64_t tok = 0; tok < L; ++tok) attend_token(tok);
                    } else {
                        const int64_t sink_end = std::min(L, mid_start * PHOTON_COARSE_BS);
                        for (int64_t tok = 0; tok < sink_end; ++tok) attend_token(tok);

                        const int64_t recent_start = mid_end * PHOTON_COARSE_BS;
                        for (int64_t tok = recent_start; tok < L; ++tok) attend_token(tok);

                        for (int32_t b : selected) {
                            const int64_t t0 = (int64_t)b * PHOTON_COARSE_BS;
                            for (int64_t tok = t0; tok < t0 + PHOTON_COARSE_BS; ++tok)
                                attend_token(tok);
                        }

                        if (c.bg_enable) {
                            for (int64_t m = 0; m < n_mid; ++m) {
                                if (is_unfolded[(size_t)m]) continue;
                                const int64_t b = mid_start + m;
                                const int32_t pblock = c.photon_bt[s * c.photon_bt_ld + b];
                                const uint16_t* pg = c.kv_photon
                                    + (int64_t)pblock * c.kv_photon_block_stride_elems
                                    + h_kv * c.kv_photon_head_stride_elems;
                                const uint16_t* mu_p  = pg + 0 * PHOTON_HD;
                                const uint16_t* var_p = pg + 1 * PHOTON_HD;
                                const uint16_t* vb_p  = pg + 4 * PHOTON_HD;

                                float dot = 0.0f;
                                float q2v = 0.0f;
                                for (int d = 0; d < PHOTON_HD; ++d) {
                                    const float qv = qr[d];
                                    dot += qv * rad_bf16_to_f32(mu_p[d]);
                                    if (c.cumulant_enable)
                                        q2v += (qv * qv) * rad_bf16_to_f32(var_p[d]);
                                }
                                float cum = 0.0f;
                                if (c.cumulant_enable) {
                                    cum = 0.5f * c.scale * c.scale * q2v;
                                    if (cum < 0.0f) cum = 0.0f;
                                    if (cum > 4.0f) cum = 4.0f;
                                }
                                const float logit = dot * c.scale + log64 + cum + c.tau_bg;
                                const float new_m = std::max(m_max, logit);
                                const float alpha = (l_sum == 0.0f) ? 0.0f : std::exp(m_max - new_m);
                                const float p     = std::exp(logit - new_m);
                                l_sum = l_sum * alpha + p;
                                for (int d = 0; d < PHOTON_HD; ++d)
                                    acc[d] = acc[d] * alpha + p * rad_bf16_to_f32(vb_p[d]);
                                m_max = new_m;
                            }
                        }
                    }

                    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                    for (int d = 0; d < PHOTON_HD; ++d) acc[d] *= inv_l;
                    if (rot_v) rad_kv_i4r_inv(acc, PHOTON_HD);

                    uint16_t* dst = c.out + r * c.out_row_stride + h_q * PHOTON_HD;
                    for (int d = 0; d < PHOTON_HD; ++d) dst[d] = rad_f32_to_bf16(acc[d]);
                }
            }
        }
    }
    return RAD_OK;
}
