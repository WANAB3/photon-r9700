# Changelog

All notable changes to `photon-r9700` (**PHOTON-Ω**) are documented in this file.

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
