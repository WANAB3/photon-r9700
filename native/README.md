# PHOTON-R4D Native Plugins (`native/`)

Standalone RDNA4 (`gfx1201`) in-engine KV-layer 2-Tier Semigroup Attention plugins for **Radiance 2.5 (`RAD_ABI_VERSION = 47`) and Radiance 2.9+ (`RAD_ABI_VERSION = 50`)**. Loaded out-of-tree via `RADIANCE_HOME="$ROOT/native/dist:$RADIANCE_DIR/build/radiance_home"` without modifying upstream Radiance binaries, `.rad` model containers, or `.gguf` weights.

## Directory Layout

- `photon_r4d/` -> `dist/kernels/photon_r4d.so` + `photon_r4d/build/{test_photon_r4d,test_photon_r4d_host}`
  - `photon_r4d.h`: ABI structs, constants (`PHOTON_HD = 256`, `PHOTON_COARSE_BS = 64`), Chan semigroup merge prototypes (`photon_semigroup_merge_{f32,bf16}`), and entry prototypes.
  - `photon_r4d_ref.cpp`: Op schemas, constraints, `RadArgs` parsers, associative Chan parallel-variance semigroup operators, and exact FP32 host reference oracles (`photon_ref_kv_update`, `photon_ref_attn_decode`).
  - `photon_r4d_kernels.hip`: Zero-spill Wave32 RDNA4 HIP device kernels across `bf16`, `i8`, and rotated `i4r` KV caches, including GQA-Folded cooperative WGP kernels (`photon_two_tier_gqa_k<8|6, 1|2>`) and Chan/Welford `photon_kv_update_k`.
  - `photon_r4d_exports.cpp`: Radiance plugin ABI exports (`rad_plugin_abi_version`, `rad_plugin_kernels`, `rad_plugin_schemas`).
  - `test_photon_r4d.cpp`: 24-case GPU vs FP32 host parity test suite (`gqa=8` Qwen4-35B + `gqa=6` Qwen3.8-Flash-Next).
  - `test_photon_r4d_host.cpp`: Standalone GPU-free C++20 CPU test suite verifying Chan semigroup associativity ($|\mu| = 500 \gg \sigma = 0.02$), Welford cancellation immunity, and `gqa=8` / `gqa=6` rotated-`i4r` decode invariants (`build.sh --cpu-only`).
- `arch/` -> `dist/architectures/qwen4exp_fp8.so` (Dual-ABI auto-selected by `arch/build.sh` via `RAD_ABI_VERSION`)
  - `qwen4exp_fp8.cpp`, `rad_block_attn_gated_q.h`: Radiance `v2.5.0` (`RAD_ABI_VERSION < 50`) architecture plugin with `RADIANCE_PHOTON_KV=1` hooks.
  - `v29/qwen4exp_fp8.cpp`, `v29/rad_block_attn_gated_q.h`: Radiance `v2.9.0+` (`RAD_ABI_VERSION >= 50`) architecture plugin combining upstream `op_qkv_multi` (rotated-INT8 `i8a8h` fused QKV), `hc_write_read` (fused HyperConnection write+read), DFlash2 `has_tail_tap`, multi-token gate `cvec_has_pid`, and direct `.gguf` loading (`configs/1gpu_qwen4_gguf_v29.yaml`) with `RADIANCE_PHOTON_KV=1` hooks.
- `NOTICE`: Third-party attributions (`StillDeadcode/radiance` on Codeberg, `WANAB3/r9700x2-extreme`, `Altena-Works/Lux`, `kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver`).

## Mathematical & Memory Design

### 1. `kv_photon` Semigroup State (`800 B/tok` across 10 Full-Attention Layers)

Each Full-Attention layer declares a `RAD_KV_FULL` KV group `kv_photon` with `block_size = 64`, `head_dim = 10` (2 planes × 10 dims × 64 tokens = `1,280` BF16 elements = `5 × 256` BF16 = `2,560 B` per `(coarse_block, kv_head)`):

| Plane | Offset (BF16) | Symbol | Definition over $t \in B$ ($|B| = 64$) |
|---|---:|---|---|
| 0 | `0..255` | $\mu_B$ | $\frac{1}{64}\sum_{t \in B} k_t$ (mean key) |
| 1 | `256..511` | $\sigma_B^2$ | $\max\!\left(0, \frac{1}{64}\sum_{t \in B} (k_t - \mu_B)^2\right)$ (per-dim key variance) |
| 2 | `512..767` | $k_{B,\min}$ | $\min_{t \in B} k_t$ (Quest AABB lower bound) |
| 3 | `768..1023` | $k_{B,\max}$ | $\max_{t \in B} k_t$ (Quest AABB upper bound) |
| 4 | `1024..1279` | $\bar{v}_B$ | $\frac{1}{64}\sum_{t \in B} v_t$ (mean value) |

For `n_head_kv = 2` (`Qwen4-35B-A3B` TP=1 or `Qwen3.8-Flash-Next` TP=2), one 64-token page across all 10 Full-Attention layers occupies `10 × 2 × 2,560 B = 50.00 KiB` (**`800 B/tok`**, `200 MiB` per 262K session).

### 2. Rotated `i4r` Orthogonal Basis Invariance

Radiance's `RAD_I4R` KV cache stores $\tilde{k} = R k$ and $\tilde{v} = R v$ under the normalized Walsh-Hadamard transform $R = H D / \sqrt{256}$ ($R^\top R = I_{256}$). Because $R$ is orthogonal:
- `photon_kv_update` computes $[\mu_{\tilde{k}}, \sigma_{\tilde{k}}^2, \tilde{k}_{\min}, \tilde{k}_{\max}, \bar{\tilde{v}}]$ **directly in the rotated basis** with **zero FWHT per token**.
- `photon_attn_decode` applies a single in-wave butterfly FWHT $\tilde{q} = R q$ once per query head (`8 dims/lane` across 32 lanes), evaluates both Tier 1 ($\tilde{q} \cdot \tilde{k}_t$) and Tier 2 ($\tilde{q} \cdot \mu_{\tilde{k}}$ + 2nd cumulant) in rotated coordinates, and applies $R^\top$ to the final accumulator `out`.

### 3. Unified 2-Tier Online Softmax (`> 2,051` tokens)

- **Below budget (`<= qsa_exact_to` = `2,051` tokens) or tree-speculative steps (`spec_parent != nullptr`)**: `AttnGatedQ::photon_decode_on()` delegates decode/verify directly to stock `libr4d`, guaranteeing **100% bit-identical output** and full RheoSampling MTP tree-verify speed while `photon_kv_update` keeps `kv_photon` hot in the background.
- **Above budget (`> 2,051` tokens, linear decode / verify chain `q_len <= 16`)**:
  1. **Quest AABB Union Scoring (`photon_aabb_score_k`)**: Scores middle coarse blocks $b \in [b_{\text{mid,start}}, b_{\text{mid,end}})$ across all query rows in the step and all GQA heads (`gqa = 6` or `8`):
     $$s(b) = \max_{q_i, h \in \text{GQA}} \sum_{d=1}^{256} \max\!\left(\tilde{q}_{i,h,d} \cdot k_{b,\min,d},\; \tilde{q}_{i,h,d} \cdot k_{b,\max,d}\right)$$
  2. **Register-Cached 4-Pass Radix Top-K (`photon_topk_select_k`)**: Selects exact top-`UNFOLD` coarse blocks in register-cached `rk[16]` keys (zero global re-reads up to 4,096 blocks = 256K tokens).
  3. **GQA-Folded Cooperative WGP Two-Tier Online Softmax (`photon_two_tier_gqa_k<8|6, 1|2>`, with `photon_two_tier_attn_k<1|2>` fallback)**:
     - On `gqa = 8` (`Qwen4-35B-A3B`) and `gqa = 6` (`Qwen3.8-Flash-Next`), all `GQA` query heads sharing `(seq, kv_head, split)` execute inside **one cooperative WGP** (`GQA × 32` threads). Each wave loads and dequantizes a *distinct* Tier-1 KV token (`bf16` / `i8` / rotated `i4r`) or Tier-2 `kv_photon` block into shared `PhotonGqaLds<GQA>` (`16,448 B` for `GQA=8`, `12,336 B` for `GQA=6`), synchronized with LDS-only `r4d_lds_barrier()`, cutting global VMEM traffic and dequantization VALU work by **`8×` (`gqa=8`) / `6×` (`gqa=6`)**.
     - Folds **Tier 1** (exact tokens: `n_sink` + `n_recent` + `UNFOLD × 64` unfolded blocks) and **Tier 2** (remaining middle coarse blocks) into a **single `exp2f` online softmax**:
       $$\ell_B(q) = (q \cdot \mu_B)\,\text{scale} + \ln(64) + \operatorname{clip}\!\left(\tfrac{1}{2}\,\text{scale}^2 \sum_{d=1}^{256} q_d^2 \sigma_{B,d}^2,\; 0,\; 4\right) + \tau_{\text{bg}}$$

### 4. Chan's Associative Parallel-Variance Semigroup (`photon_semigroup_merge_{f32,bf16}`)

Both `photon_kv_update_k` (online Welford recurrence on GPU) and `photon_semigroup_merge_{f32,bf16}` avoid $E[X^2] - E[X]^2$ catastrophic cancellation when $|\mu| \gg \sigma$, forming an exact associative monoid $(S, \oplus)$ over arbitrary sub-blocks $A, B$ of counts $n_A, n_B$ ($\delta = \mu_B - \mu_A$, $N = n_A + n_B$):

$$\mu_{A \cup B} = \mu_A + \delta \frac{n_B}{N}, \qquad \sigma_{A \cup B}^2 = \frac{n_A \sigma_A^2 + n_B \sigma_B^2 + \delta^2 \frac{n_A n_B}{N}}{N}$$

$$k_{\min, A \cup B} = \min(k_{\min, A}, k_{\min, B}), \quad k_{\max, A \cup B} = \max(k_{\max, A}, k_{\max, B}), \quad \bar{v}_{A \cup B} = \bar{v}_A + (\bar{v}_B - \bar{v}_A)\frac{n_B}{N}$$

## RDNA4 (`gfx1201`) AMDGPU ELF Resource Verification (`v1.3.0`)

Verified via AMDGPU ELF `.note` MsgPack kernel metadata (`priv_spill = 0 B`, `vgpr_spill = 0`, `sgpr_spill = 0` across all **11** compiled `gfx1201` kernels):

| Kernel | Wave / Threads | LDS Bytes | Private Spill | VGPRs | Key RDNA4 Optimizations |
|---|---:|---:|---:|---:|---|
| `photon_kv_update_k` | 1 wave (32) | **`0 B`** | **`0 B`** | 72 | Online Welford variance + 8 dims/lane vectorized `uint4` BF16 stores |
| `photon_aabb_score_k<1>` | 6–8 waves | `32 B` | **`0 B`** | 48 | Register-direct `uint4` + 1-step prefetch + `r4d_lds_barrier()` |
| `photon_aabb_score_k<4>` | 6–8 waves | `32 B` | **`0 B`** | 83 | 4-query unrolled union reduction (`gqa=6` & `gqa=8`) |
| `photon_topk_select_k` | 8 waves (256) | `1,040 B` | **`0 B`** | 28 | Register-cached `rk[16]` 4-pass 8-bit radix Top-K |
| `photon_two_tier_gqa_k<8, 1>` | 8 waves (256) | `16,448 B` | **`0 B`** | 69 | **`8×` KV BW savings** (`Qwen4-35B`), cooperative WGP LDS tile + `exp2f()` |
| `photon_two_tier_gqa_k<8, 2>` | 8 waves (256) | `16,448 B` | **`0 B`** | 110 | **`8×` KV BW savings**, 2-query unrolled DFlash2/MTP linear verify |
| `photon_two_tier_gqa_k<6, 1>` | 6 waves (192) | `12,336 B` | **`0 B`** | 71 | **`6×` KV BW savings** (`Qwen3.8-Flash-Next`), cooperative WGP LDS tile |
| `photon_two_tier_gqa_k<6, 2>` | 6 waves (192) | `12,336 B` | **`0 B`** | 110 | **`6×` KV BW savings**, 2-query unrolled linear verify (`always_inline` lambdas) |
| `photon_two_tier_attn_k<1>` | 1 wave (32) | **`0 B`** | **`0 B`** | 78 | Zero-LDS fallback for arbitrary `gqa`, vectorized lane-8 loads, `exp2f()` |
| `photon_two_tier_attn_k<2>` | 1 wave (32) | **`0 B`** | **`0 B`** | 114 | Zero-LDS 2-query unrolled fallback, 1-step Tier-2 prefetch, `exp2f()` |
| `photon_split_merge_k` | 1 wave (32) | **`0 B`** | **`0 B`** | 26 | Up to 32 KV splits merged in FP32 with `exp2f()` |

> **Alignment Invariant on `RAD_I8`**: `RAD_I8` KV rows are `516` bytes (`4 B` FP16 scale + `256 B` K + `256 B` V; `516 % 8 == 4`). `photon_r4d` loads `i8` rows via dual 4-byte-aligned `uint32_t` loads (never 8-byte `uint2`), preventing misaligned GPU bus errors (`NEW_BUS_ERR = 0`).

## Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `RADIANCE_PHOTON_KV` | `0` | Set `1` to enable `kv_photon` allocation, `photon_kv_update`, and `photon_attn_decode` |
| `RADIANCE_PHOTON_SINK` | `128` | Exact initial sink tokens preserved in Tier 1 |
| `RADIANCE_PHOTON_RECENT` | `512` | Exact trailing recent window tokens preserved in Tier 1 |
| `RADIANCE_PHOTON_UNFOLD` | `22` | Number of 64-token middle blocks unfolded exactly via Quest AABB Top-K (`0..256`) |
| `RADIANCE_PHOTON_BG` | `1` | `1` = include Tier 2 semigroup background; `0` = hard eviction ablation |
| `RADIANCE_PHOTON_CUMULANT` | `1` | `1` = add clipped 2nd-cumulant variance correction $\frac{1}{2}s^2 \sum q_d^2 \sigma_{B,d}^2$ |
| `RADIANCE_PHOTON_TAU_BG` | `0.0` | Optional additive scalar bias $\tau_{\text{bg}}$ (in nats) on Tier 2 semigroup logits |
| `RADIANCE_PHOTON_ALWAYS` | `0` | `1` = force `photon_attn_decode` even below `qsa_exact_to` (for parity debugging) |

## Building & Running Parity Tests

```bash
export RADIANCE_DIR=/path/to/radiance   # Auto-detects ABI 47 (v2.5) or ABI 50 (v2.9+)
export ROCM_DIR=/path/to/rocm-sdk
./native/build_all.sh

# GPU-free host CPU Chan semigroup associativity & rotated-i4r oracle tests (3/3)
./native/photon_r4d/build/test_photon_r4d_host

# Run all 24 GPU vs FP32 host reference parity tests on R9700
HIP_VISIBLE_DEVICES=0 ./native/photon_r4d/build/test_photon_r4d
```
