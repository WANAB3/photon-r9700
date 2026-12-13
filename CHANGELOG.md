# Changelog

All notable changes to `photon-r9700` (**PHOTON-R4D** / **PHOTON-Ω**) are documented in this file.

## [1.3.0] - 2026-12-13

### Added & Improved — Radiance `v2.9.0` Dual-ABI, GQA-Folded WGP Semigroup Kernels, PHOTON `α1.4` & YASAKANI `v0.7.4` Agent Parity
- **Dual-ABI Architecture Plugin for Radiance `v2.5.0` (`ABI 47`) & `v2.9.0+` (`ABI 50`) (`native/arch/`, `configs/1gpu_qwen4_gguf_v29.yaml`, `native/NOTICE`)**:
  - Added `native/arch/v29/{qwen4exp_fp8.cpp,rad_block_attn_gated_q.h}` rebased onto upstream Codeberg `StillDeadcode/radiance` `v2.9.0` (`RAD_ABI_VERSION = 50u`), combining upstream `op_qkv_multi` (rotated-INT8 `i8a8h` fused QKV projection for `M <= 16` decode/verify), `hc_write_read` (`b_inj2` fused HyperConnection write+read), DFlash2 `has_tail_tap`, ABI 50 multi-token-gate `cvec_has_pid`, and direct `.gguf` (`blk.<l>.*`) model loading with `RADIANCE_PHOTON_KV=1` 2-tier semigroup hooks.
  - Updated `native/arch/build.sh` to auto-select `native/arch/v29/` (`ABI >= 50`) or `native/arch/` (`ABI < 50`, `r9700x2-extreme` `v2.5.0` compatibility) from `$RADIANCE_DIR/abi/rad_abi.h`, with macOS `-Wl,-undefined,dynamic_lookup` host-compile portability.
  - Added `configs/1gpu_qwen4_gguf_v29.yaml` for zero-conversion `.gguf` serving on Radiance `v2.9.0+`, and updated `native/NOTICE` with Codeberg `StillDeadcode/radiance`, `Altena-Works/Lux`, and `kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver` attributions.
- **GQA-Folded Cooperative WGP Kernels & Chan Parallel-Variance Semigroup (`native/photon_r4d/`, inspired by `Altena-Works/Lux v1.0`)**:
  - Added `photon_two_tier_gqa_k<GQA, QCNT>` (`GQA ∈ {6, 8}`, `QCNT ∈ {1, 2}`): folds all GQA query heads sharing a KV head into one cooperative WGP where each wave loads and dequantizes a distinct Tier-1 KV token (`bf16` / `i8` / rotated `i4r`) or Tier-2 `kv_photon` coarse block into shared WGP LDS (`16,448 B` for `GQA=8`, `12,336 B` for `GQA=6`), cutting global KV memory traffic and dequantization VALU work by **`8×` on `Qwen4-35B` (`gqa=8`)** and **`6×` on `Qwen3.8-Flash-Next` (`gqa=6`)** while keeping `photon_two_tier_attn_k<1|2>` as arbitrary-`gqa` fallback.
  - Upgraded `photon_kv_update_k` (GPU) and `photon_ref_kv_update` (CPU) to numerically stable online Welford/Chan variance (eliminating $E[X^2] - E[X]^2$ cancellation when $|\mu| \gg \sigma$) and exported associative monoid merge operators `photon_semigroup_merge_f32` and `photon_semigroup_merge_bf16`.
  - Added `--cpu-only` mode in `native/photon_r4d/build.sh` and GPU-free C++20 verification suite `native/photon_r4d/test_photon_r4d_host.cpp` (**`3/3 ALL PASS`** on both `ABI 47` and `ABI 50`).
  - Static AMDGPU ELF `.note` MsgPack inspection on `gfx1201` confirmed **`priv_spill = 0 B`, `vgpr_spill = 0`, `sgpr_spill = 0` across all 11 compiled kernels** (`vgprs = 26..114`).
- **`PHOTON Rebuilt α1.3–α1.4` Recall & Boundary Enhancements (`photon_r9700/chunker.py`, `photon_r9700/proxy.py`)**:
  - Protected trailing-newline prompts and single-newline merged instruction tails in `_split_document_and_query`, snapped structured indented continuation lines in `_slice_utf8_line_bounded`, added `only` / `のみ` / `だけ` scope prioritization (`_extract_only_scope_terms`) within unchanged token budget, and added `--header-first` / `X-Photon-Header-First: 1` (`header_first=True`, preserving warm `_DocIndex` cache hits).
- **`YASAKANI v0.7.3–v0.7.4` Coding-Agent Multi-Turn & Anthropic API Parity (`photon_r9700/proxy.py`)**:
  - Added `_canonicalize_agent_messages` to strip empty/whitespace `reasoning_content` on historical assistant turns and deterministically serialize `tool_calls[].function.arguments` JSON for `>16`-turn prefix-cache symmetry.
  - Added coding-agent tool-history prefix compression (`>= 24,000` chars in older turns compressed while keeping the active trailing `assistant(tool_calls) <-> tool` loop intact as valid OpenAI messages).
  - Hardened SSE streaming against premature client disconnects (`client_disconnects` metric, zero leaked `backend.inflight`) and added Anthropic `POST /v1/messages` compression + `tool_use` canonicalization route.

## [1.2.0] - 2026-12-12

### Fixed & Improved — Proxy/Cognitive Multi-Turn Correctness, Unified Launchers, Native Spec & Offline CI Suite
- **Cognitive & Multi-Turn Routing Bug Fixes (`photon_r9700/proxy.py`, `photon_r9700/cognitive.py`, `photon_r9700/chunker.py`)**:
  - Unified message normalization (`_replace_message_text` + `eff_messages` / `base_cog_messages`) across all routes so long multi-turn `messages[]` conversations (`>= 12,000` chars) and OpenAI array-of-parts (`[{"type": "text", ...}]`) messages compress properly on **both** standard `direct` and cognitive (`anneal`, live SSE `anneal_stream`, `scout_thinker`, and `mapreduce`) routes instead of forwarding uncompressed multi-turn arrays or overlooking list-content parts.
  - Fixed `dual_phase_anneal_call` `usage.total_tokens` accounting to include `think_tokens` (`prompt_tokens + think_tokens + answer_tokens`), added `usage.prompt_tokens` decompression patching across cognitive JSON and live SSE `dual_phase_anneal_stream` responses, and preserved `system` / `developer` messages in `mapreduce_2gpu` Reduce calls.
  - Keyed `PhotonV2Chunker`'s default 256-dim orthogonal projection disk cache (`/tmp/photon_r9700_proj256_<sha256[:10]>.npy`) by `(abspath(embed_path), raw_hidden_size)` to prevent cross-model cache collisions when switching between `Qwen4-35B` and `Qwen3.8-Flash-Next`.
  - Exposed `photon_r9700.__version__` (`1.2.0`) on `/health` and registered the `photon-proxy` CLI entrypoint in `pyproject.toml`.
- **Unified Launcher Library, `1× R9700` Flash-Next Launcher & Secondary Config Modernization (`scripts/`, `configs/`)**:
  - Added `scripts/lib_photon_env.sh` shared across all 8 `scripts/start_*.sh` launchers (`--lv 0|1|2`, `--photon|--no-photon`, `--proxy|--no-proxy`, `--help`, `jq`-free Python fallback for `RADIANCE_KEY_FILE`, safe multi-path `LD_LIBRARY_PATH`, and fast-fail early-exit detection in `photon_wait_radiance`).
  - Added `scripts/start_1gpu_flashnext_photon.sh` for `1× R9700` `Qwen3.8-Flash-Next` AVX-512 hybrid MoE + `PHOTON-R4D`.
  - Upgraded `configs/2gpu_cog_{scout,thinker}.yaml`, `configs/2gpu_dp2_gpu{0,1}.yaml`, and `configs/2gpu_fp8_looped_t3.yaml` to `max-num-batched-tokens: 4096`, `prefill-span: 2` (`step` / `0`), `draft-hybrid: on` (`match: 4`), and `gpu-headroom-mib: 1024` on GPU 0 Scout.
- **Native Architecture Guide & Reproducible Benchmark Runners (`native/`, `benchmarks/`, `tests/`, `scripts/verify_repo.sh`)**:
  - Added `native/README.md` documenting the `kv_photon` `C = 64` BF16 monoid layout (`800 B/tok`), rotated `i4r` orthogonal basis invariance, 2-tier `exp2f` online softmax equations, environment variables, and verified RDNA4 AMDGPU ELF register/LDS metrics; synced `C = 64` docstrings in `photon_r4d.h` and `photon_r4d_ref.cpp`.
  - Added 0-PII reproducible runners `benchmarks/bench_photon_r4d_proof.py`, `benchmarks/bench_photon_r4d_speed.py`, and `benchmarks/bench_vs_yasakani.py` with active-port collision guards (never killing external processes).
  - Added offline CPU test suite (`tests/test_repo_integrity.py`, `tests/test_chunker_and_proxy.py`) and one-command verifier (`scripts/verify_repo.sh`).

## [1.1.0] - 2026-12-12

### Added & Improved — `r9700x2-extreme` RDNA4 Wave32 Kernel Optimizations & Cross-Model Maintenance
- **Zero-LDS, Zero-Barrier Vectorized Wave32 Two-Tier Attention (`native/photon_r4d/photon_r4d_kernels.hip`)**:
  - Upgraded `photon_two_tier_attn_k<1/2>` to eliminate LDS staging and workgroup barriers completely (**`lds = 0 B`, `priv_spill = 0 B`, `vgprs = 78 / 114`**), using alignment-safe vectorized lane-8 global loads (`uint4` 128-bit for `bf16` & `kv_photon`, dual 4-byte-aligned `uint32_t` for 516-byte `i8` rows, and single `uint32_t` nibble dwords for `i4r`), 1-step Tier-2 software prefetching, and single-instruction RDNA4 `exp2f()` online softmax (`photon_split_merge_k` also migrated to `exp2f()`).
  - Upgraded `photon_kv_update_k` to a single-wave (`blockDim = 32`, 8 dims/lane) vectorized kernel with 128-bit `uint4` BF16 stores (`lds = 0 B, priv_spill = 0 B, vgprs = 67`).
  - Adopted `r4d_lds_barrier()` (LDS-only workgroup fence avoiding VMEM wait stalls, adapted from `WANAB3/r9700x2-extreme`), register-cached `uint32_t rk[16]` radix Top-K selection in `photon_topk_select_k` (zero global score re-reads across all 4 radix passes up to 4,096 blocks / 256K tokens), and `gqa=6` (`Qwen3.8-Flash-Next`) + `gqa=8` (`Qwen4-35B-A3B`) union reduction in `photon_aabb_score_k`.
  - Expanded `test_photon_r4d` to **24 GPU vs FP32 host parity cases** (`18` `gqa=8` + `6` `gqa=6` across `bf16` / `i8` / rotated `i4r`, `q = 1, 8`, up to `32K`): **`24/24 ALL PASS`** (`kv_upd_err = 0.000000`, max `attn_err = 0.000122`, `NEW_BUS_ERR = 0`).
- **`Qwen3.8-Flash-Next IQR-V4` Profiles, Host Tuner & Launcher Maintenance (`configs/`, `scripts/`, `.env.example`)**:
  - Added `configs/2gpu_flashnext_photon.yaml`, `configs/1gpu_flashnext_photon.yaml`, and `scripts/start_2gpu_flashnext_photon.sh` (`--lv 0|1|2`, `--no-photon`, `--proxy`) combining `r9700x2-extreme` RheoSampling MTP tree verification (`<= 2,051` tok lossless delegation) with `PHOTON-R4D` 2-tier semigroup attention (`> 2,051` tok).
  - Ported `scripts/tune-os-r9700.sh` (`--check` / `--apply` Linux host THP, `ttm.pages_limit`, PCIe ASPM, and R9700 COMPUTE DPM tuner, Apache-2.0 attribution in `native/NOTICE`).
  - Added `prefill-span-pass: step` and `prefill-span-min: 0` across existing Radiance 2.5 profiles (plus `tp-wire: exact` on `configs/2gpu_uncensored_iq8r.yaml`), automatic `PHOTON_R4D=1` plugin overlay wiring, `RADIANCE_LV=0|1|2` presets, `PHOTON_PROXY=0|1` direct-mode toggle, and clean `PHOTON_TOKENIZER` / `PHOTON_EMBED` passthrough across `scripts/start_{1gpu,1gpu_maxquality,2gpu_uncensored}.sh` (all 5 YAML configs validated via `radiance --check`).

## [1.0.0] - 2026-12-09

### Added — True In-Engine KV-Layer 2-Tier Semigroup PHOTON (`PHOTON-R4D`)
- **Standalone RDNA4 (`gfx1201`) Radiance 2.5 Kernel Plugin (`native/photon_r4d/`)**:
  - Exports two native Radiance ops (`photon_kv_update` and `photon_attn_decode`) with both zero-spill Wave32 HIP device kernels (`priv_spill = 0 B`, `C = 64` coarse semigroup blocks, compile-time-unrolled `template<int QCNT>` decode/verify paths, shared per-sequence union Quest AABB scoring, exact 4-pass 8-bit radix Top-K selection, 4-token-tiled Tier 1 + 2-block-tiled Tier 2 online softmax, up to 32 splits, zero dynamic allocation / zero host sync / HIP-graph-replay safe) and FP32 host reference oracles across `bf16`, `i8`, and rotated `i4r` KV caches.
  - Dedicated `kv_photon` `RAD_KV_FULL` group (`block_size = 64`, `head_dim = 10` -> `5 × 256` BF16 = `[mu_k, var_k, k_min, k_max, v_bar]` = `800 B/tok` across all 10 Full-Attention layers, `200 MiB` per 262K session; `1.16 GiB` for `1.56M` tokens on `1× R9700` and `400 MiB/card` for `1.05M` tokens on `2× R9700 TP=2`).
  - Rotated `i4r` semigroup statistics live natively in the orthogonal basis $R = H D / \sqrt{256}$ (zero FWHT in `photon_kv_update`, single in-wave FWHT on `q` and inverse FWHT on `out`).
- **Standalone Architecture Plugin (`native/arch/`)**:
  - Clean out-of-tree `qwen4exp_fp8.so` loaded ahead of stock via `RADIANCE_HOME`, gated by `RADIANCE_PHOTON_KV=1` with zero edits to upstream Radiance trees or `.rad` containers (Apache-2.0 upstream attribution in `native/NOTICE`).
  - Delegates `<= 2048` tok decode/verify to stock `libr4d` while maintaining `kv_photon` continuously, guaranteeing **5/5 SHA-256 bit-exact parity** below budget and seamless mid-stream handoff above budget.
- **Verified End-to-End Proofs (`benchmarks/results_photon_r4d_{proof,speed}.json`, `NEW_BUS_ERR = 0`)**:
  - **Gate 1 (`test_photon_r4d`)**: `18/18 ALL PASS` (`kv_upd_err = 0.000000`, max `attn_err = 0.000122`, `priv_spill = 0 B`).
  - **Gate 3A (`<= 2048` tok)**: `5/5` SHA-256 bit-exact match vs stock Radiance 2.5.
  - **Gate 3B (4-mode ablation, 24K–48K directly on `:8187`)**: `M3_photon_u8` (`8/8`) & `M3_photon_u22` (`8/8`) match Stock (`8/8`) and recover 5-hop Variable Tracking lost by Hard Eviction `BG=0` (`7/8`), while Pure Semigroup `UNFOLD=0` (`3/8`) preserves global 24K/48K theme synthesis.
  - **Gate 3C (Speed & 64K–240K Scaling on `1× R9700 w4nl-i8trunk`, `i4r`)**: Prefill 8K–128K `10,715 / 10,180 / 10,054 / 9,820 tok/s`, 240K `9,314 tok/s` (`3/3` needles PASS), DFlash2 `232.1`, Code `398.7`, 140-line Edit `462.9`, Post-8K/128K `156.2 / 106.2 tok/s`.
  - **TP=2 `Uncensored IQ8R` (`i8` KV)**: verified both ranks (`244.1 tok/s` short, `12,130 tok/s` prefill / `203.0 tok/s` decode / needle PASS at 13K, `NEW_BUS_ERR = 0`).

## [0.3.1] - 2026-12-08

### Added & Improved
- **Real Multi-Turn `messages[]` Auto-Compression (`photon_r9700/proxy.py`)**: Automatically flattens and compresses long multi-turn text conversations (`>= 12,000` chars across non-system turns, safely bypassing tool-call and media conversations) using the final `user` message as the query, achieving **`10/10 PASS`** on the 31K–541K Japanese passphrase long-chat suite (including 100K / 877-message real `messages[]` in `0.18 s`, `60.3×` compression).
- **27.5× Vectorized Hopfield Chunk Aggregation (`photon_r9700/chunker.py`)**: Replaced the per-chunk Python loop in `_hopfield_dynamic_chunk` with exact vectorized NumPy `reduceat` operations (`50.0 ms → 1.8 ms` at 9K chunks, bit-exact indices & peaks).
- **1× R9700 Max-Quality Profile & Lossless Radiance 2.5 Tuning (`configs/1gpu_maxquality_w4nl.yaml`, `scripts/start_1gpu_maxquality.sh`, `configs/1gpu_qwen4_1m.yaml`, `configs/2gpu_uncensored_iq8r.yaml`)**: Added `prefill-span: 2` (`4096` prefill chunks), `draft-hybrid: on` (`draft-hybrid-match: 4`, lossless DFlash2 + Prompt-Copy hybrid), `i4r` KV on 1-GPU, and `gpu-headroom-mib: 1024` (eliminating 1-GPU VRAM contention with `gpu_256` proxy):
  - `1× R9700` `w4nl-i8trunk` (`18.38 GiB` VRAM): raw Prefill `8K–128K` `10,564 / 10,245 / 9,990 / 9,801 tok/s`, DFlash2 `233.6 tok/s`, Post-8K/128K `201.7 / 175.3` (PHOTON `200.7 / 201.9`), Code `417.9`, 140-line Edit `527.1` (`719.2` at `spec=15`).
  - `1× R9700` `iq3w4-df2`: raw Prefill `8K–128K` `10,697 / 10,347 / 10,164 / 9,961 tok/s`, Plain `M=1` `166.7`, DFlash2 `230.5`, Post-8K/128K `218.5 / 197.0` (PHOTON `225.6 / 230.0`), Code `433.1`, 140-line Edit `581.5 tok/s`.
  - `2× R9700 TP=2` `Uncensored IQ8R`: raw Prefill `8K/32K` `14,056 / 13,729 tok/s`, DFlash2 `280.4`, Code `491.1`, 140-line Edit `601.5 tok/s`.

## [0.3.0] - 2026-12-07

### Added
- **PHOTON-Ω 4-Zone Static Slot-Budgeted Stream Arena** (`photon_r9700/chunker.py`):
  - Zone 0 `Sink` (`<= 120` raw tokens)
  - Zone 1 `Global Hopfield Semigroup Skeleton` (100% question-invariant prefix enabling Prefix-Cache-Anchored Co-Refresh on Warm turns)
  - Zone 2 `Dispersed-Quota Promoted Tier-0 Gap-Bridged Micro-Spans` (two-pass admission, UTF-8-safe newline-snapped line boundaries)
  - Zone 3 `Recent O(1) Window + Question`
  - **0.00 GiB Host RAM KV Offload** (`512K`: `317.1×`, `0.35s` Cold / `0.21s` Warm; `1M`: `592.0×`, `0.51s` Cold / `0.24s` Warm; `336–569 tok/s` Decode; `3/3` NIAH at every length `16K–1M`).
- **Dispersed Quota Router** (`8` positional bins + Greedy NMS + Late-Interaction `MaxSim` over mean & peak chunk vectors + Distinct-Engram `Freq Boost` + sub-gram pruning + piecewise-exact 0-drift slice byte↔token mapping).
- **First-Class Uncensored Profile** (`configs/2gpu_uncensored_iq8r.yaml`, `scripts/start_2gpu_uncensored.sh`) for `Qwen4-35B-A3B-Uncensored` (`IQ8R + DFlash2`, TP=2, `checkpoint-slots: 0`), plus `--force-model` and OpenAI array-content support in `proxy.py`.
- **Full 253-Task Benchmark Suite** (`benchmarks/bench_full_253_vs_transformer.py`): canonical HumanEval (50), MBPP (50), GSM8K (100), Japanese Deliverables (12), Long-Context Multi-Needle Retrieval (12), Long-Context Summary (12), Long-Context Synthesis (12), and Japanese Business Handover Memos (5) — achieving **`239/253 (94.5%)`** vs `Transformer (Full-KV)` `241/253 (95.3%)` with **`6.1×`** faster long-context execution (`267.0s → 43.9s`) and **0% refusal** on uncensored 500K/1M prompts.
- **BetterBench v0.6.1 Phase-by-Phase Benchmark (`--prefill` / `--decode` / `--concurrency`)**: Added official `GGZ14/BetterBench` phase-by-phase results (`benchmarks/betterbench/`, `figures/betterbench_phase_summary.png`) comparing Original Full-KV vs `PHOTON-Ω v0.3` on `Qwen4-35B-A3B-Uncensored` IQ8R+DFlash2 TP=2 (`60K` cold prefill `3,075.3ms → 118.8ms` / `25.96×`, `1M` cold prefill `346.5ms` / `2.12M tok/s`; single-stream decode `358.5 t/s` with `0 ms` TTFT and `0.0 ms` update p99 jitter overhead; concurrency `c=8` `807.3 tok/s` aggregate, `24/24` pass).
- **Proxy BetterBench Compatibility (`photon_r9700/proxy.py`)**: Advertises `max_model_len: 1048576` on `/v1/models` and reports full original `usage.prompt_tokens` (plus `photon_comp_tokens`) in streaming SSE and JSON responses.
- **License & Governance**: Adopted `photon-r9700 (PHOTON-Ω) Noncommercial No-Fee License 1.2`, added `SECURITY.md`, `CONTRIBUTING.md`, `.env.example`, and 300 DPI benchmark figures (`scripts/generate_figures.py` → `figures/`).

## [0.2.2] - 2026-12-07

### Added
- **64-bit FNV-1a UTF-8 Byte-Engram + Quadratic IDF (`idf^2`) + Japanese 2-Hop Bridge Expansion** (`photon_r9700/chunker.py`): domain-agnostic multilingual indexing (Kanji/Katakana/Hiragana 2/3/4-grams + ASCII words, zero stopwords).
- Verified **`10/10 (100%)`** Japanese Hard Suite (`24K / 80K / 500K Cold & Warm`, including `蒼穹計画→白虎基盤→石狩第三拠点` 2-hop chain and `草案→改訂→最終承認` revision disambiguation).

## [0.2.1] - 2026-12-07

### Added
- **Exact SSE `</think>` Cutoff** for both JSON and live `stream: true` Dual-Phase Temperature Annealing (`think T=0.75 → answer T=0.0`), eliminating wasted Phase 1 answer tokens and duplicate SSE text (`271.5 ms` live stream smoke PASS).
- **Prefix-Cache-Preserving Concise Discipline** (`max_tokens <= 220`), **Protected Tier-0 Eviction**, **Multi-Turn Working Memory**, and **Query-Aware 8-Section 2-GPU Map-Reduce**.
- Achieved **`17/17 (100%)`** on the English Hard Quality Suite (surpassing uncompressed Vanilla `15/17`), **`3.57s` 1M Cold**, **`1.76s` 1M Warm**, and exact Global Count PASS.

## [0.2.0] - 2026-12-07

### Added
- **Adaptive 2-GPU Cognitive Proxy** (`photon_r9700/cognitive.py`, `scripts/start_2gpu_cognitive.sh`): GPU 0 Scout (`T=1`) × GPU 1 Thinker (`Looped T=3`) with cognitive routing (`entropy`, `lex_peak_z`, `conflict_score`) and Dual-Phase Temperature Annealing.

## [0.1.0] - 2026-12-07

### Added
- Initial standalone `photon-r9700` repository with async OpenAI-compatible proxy (`photon_r9700/proxy.py`), 32-core parallel Rust tokenization, 256-dim orthogonal projected Ramsauer Global Modern Hopfield chunker (`cpu_256` 0 VRAM / `gpu_256` 121 MiB / `gpu_2048` 970 MiB), question-invariant LRU document cache, 3 hardware profiles (`1gpu`, `2gpu-fp8-looped`, `2gpu-dp2` up to `923.7 tok/s`), and pure Full-Attention PyTorch Plan B proof (`photon_r9700/pure_transformer/engine.py`).
