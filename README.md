# photon-r9700

1× / 2× AMD Radeon AI PRO R9700（`gfx1201`, 32 GiB × 2）上の `Qwen4-35B-A3B` および `Qwen3.8-Flash-Next`（Radiance 2.5）向けに、**エンジン内蔵 KV 層 2-Tier Semigroup Attention プラグイン（`PHOTON-R4D v1.2.0`）**と、任意の超長文高速圧縮プロキシ（`PHOTON-Ω`）を同梱した個人実験リポジトリです。

富士通の PHOTON 論文（`arXiv:2512.20687`）、`Altena-Works/Lux` の 2-Tier Semigroup 設計、および [`WANAB3/r9700x2-extreme`](https://github.com/WANAB3/r9700x2-extreme) の RDNA4 Wave32 最適化を取り入れており、Radiance 本体や `.rad` モデルを一切改変せず `RADIANCE_HOME` の独立プラグイン（`kernels/photon_r4d.so` + `architectures/qwen4exp_fp8.so`）として組み込みます。**[Noncommercial No-Fee License 1.2](LICENSE)**（非商用・無償利用専用）の下で公開しています。

## `v1.1.0` メンテナンス内容（`r9700x2-extreme` 最適化移植）

- **RDNA4 (`gfx1201`) Wave32 カーネル強化（`native/photon_r4d/photon_r4d_kernels.hip`）**：
  - `photon_two_tier_attn_k<1/2>` を **Zero-LDS（`lds = 0 B`）・バリアゼロ** のベクトル化レーン 8 ロード（`bf16`/`kv_photon`: 128-bit `uint4`、`i8`: 4-B 整列 `2×uint32_t`、`i4r`: `uint32_t` ニブルパック）＋ Tier 2 1-step ソフトウェアプリフェッチ＋単一命令 `exp2f()` に刷新。
  - `photon_kv_update_k` を 1-wave（`blockDim=32`, 8 dims/lane）`uint4` ベクトル化ストア化（`lds = 0 B`）。
  - `r4d_lds_barrier()`（VMEM 待機を伴わない LDS 専用フェンス）、`photon_topk_select_k` のレジスタキャッシュ `rk[16]`（最大 256K ctx までグローバル再読込ゼロの 4-pass 基数ソート）、および `gqa=6`（`Qwen3.8-Flash-Next`）/ `gqa=8`（`Qwen4-35B-A3B`）両対応を追加。
  - AMDGPU ELF 検証で **全 7 カーネル `priv_spill = 0 B`**、`test_photon_r4d` 単体パリティ **`24/24 PASS`**（`gqa=8` 18 件 + `gqa=6` 6 件、`kv_upd=0.000000`, `attn<=0.000122`, `NEW_BUS_ERR=0`）を確認。
- **`r9700x2-extreme` プロファイル・OS チューナ・起動スクリプト統合**：
  - `Qwen3.8-Flash-Next IQR-V4`（`bf16` KV, `gqa=6`）向け `configs/2gpu_flashnext_photon.yaml` / `configs/1gpu_flashnext_photon.yaml` / `scripts/start_2gpu_flashnext_photon.sh`（`<= 2,051` tok で RheoSampling MTP 木検証を無劣化維持、`> 2,051` tok で `PHOTON-R4D` 自動遷移、`--lv 0|1|2` 対応）を追加。
  - ホスト OS & RDNA4 DPM/PCIe ASPM 診断・適用スクリプト `scripts/tune-os-r9700.sh`（`--check` / `--apply`）を同梱し、既存全プロファイルに `prefill-span-pass: step` / `prefill-span-min: 0` / `tp-wire: exact`（TP=2）および `PHOTON_R4D=1` 自動配線を追加（全 5 設定 `radiance --check` 通過）。

## 実測サマリー（`PHOTON-R4D`）

全実行 `NEW_BUS_ERR=0`・全 7 カーネル `priv_spill=0B`・`1× R9700` は GPU 1 完全アイドル。テキスト圧縮プロキシを通さず **推論エンジン直結（`:8187`）** で検証しています（Gate 1 は `v1.1.0` 実測、E2E 速度・アブレーションは `v1.0.0` ベースライン実測）。

| 検証項目 | `PHOTON-R4D` (`C=64, UNFOLD=22, BG=1`) | 比較基準（Stock / 比較モード） | 備考 |
|---|---:|---:|---|
| **Gate 1: GPU vs CPU 厳密一致** (`test_photon_r4d`, `v1.1.0`) | **`24/24 PASS`** (`kv_upd=0.000000`, `attn<=0.000122`) | FP32 ホスト参照実装 | `gqa=8` & `gqa=6`, `bf16` / `i8` / `i4r`, `q=1,8`, 32K |
| **Gate 3A: 予算内（`<= 2048` tok）完全一致** | **`5/5 SHA-256 一致`** | Stock Radiance 2.5 | `<= 2048` は Stock `libr4d` へ無劣化委譲 |
| **Gate 3B: 4 モードアブレーション**（24K〜48K 直結） | **`8/8 PASS`** (`u8` / `u22` 両方) | Hard Evict `BG=0`: **`7/8`** *(VarTrk 失敗)*<br>Pure Semi `UNFOLD=0`: **`3/8`** *(大域要約のみ維持)* | 同一 `UNFOLD=8` で `BG=1` が 5-hop 変数追跡を回復 |
| **生 Prefill 8K / 32K / 64K / 128K / 240K** (`1× R9700`) | **`10,715 / 10,180 / 10,054 / 9,820 / 9,314 t/s`** | Stock: `10,564 / 10,245 / 9,990 / 9,801 / 9,317` | オーバーヘッド `< 0.2%`（240K 針抽出 PASS） |
| **生成速度** (`<= 2K` DFlash2 / コード / 140行編集) | **`232.1`** / **`398.7`** / **`462.9 t/s`** | YASAKANI v0.7.2: `228.1 / 298.2 / 547.2` | 140行編集は生成途中で 2048 境界を自動遷移 |
| **長文生成速度** (24–32K `u8` / `u22`, 128K `u22`, `v1.0.0`) | **`227–293`** (`u8`) / **`215–220`** (`u22`) / `106.2 t/s` | Stock: `251–292` / `158.0–175.3 t/s` | `kv_photon` VRAM: `800 B/tok`（262K=`200 MiB`） |
| **TP=2 `Uncensored IQ8R` (`i8` KV)** | **`244.1 t/s`** (短文) / **`12,130` PP · `203.0` dec** (13K) | `kv_photon`: **`400 MiB/card`** (1.05M tok) | 2 枚並列・`i8` KV 動作確認済 |

詳細な実測テーブル（Gate 1 / 3A / 3B / 3C、YASAKANI v0.7.2 同格比較、BetterBench v0.6.1、16K〜1M スケーリング、253 問品質、合言葉マルチターン）は **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** を、ネイティブプラグインのメモリ設計・直交 `i4r` 不変性・AMDGPU ELF レジスタ表は **[`native/README.md`](native/README.md)** を参照してください。

## ビルド・起動

### 1. OS チューニング診断 & `PHOTON-R4D` ネイティブプラグイン（RDNA4 `gfx1201`）

```bash
# Linux ホスト設定（THP / ttm.pages_limit / PCIe ASPM / R9700 COMPUTE DPM）の確認
./scripts/tune-os-r9700.sh --check

export RADIANCE_DIR=/path/to/radiance
export ROCM_DIR=/path/to/rocm-sdk   # bin/hipcc を含むディレクトリ

./native/build_all.sh
# 出力: native/dist/kernels/photon_r4d.so, native/dist/architectures/qwen4exp_fp8.so

# 単体 GPU vs CPU パリティ検証 (24 ケース: gqa=8 Qwen4-35B + gqa=6 Qwen3.8-Flash-Next)
HIP_VISIBLE_DEVICES=0 ./native/photon_r4d/build/test_photon_r4d
```

### 2. プロファイル別起動（`.env.local` でパス指定）

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env.local

# 2-GPU TP=2 / 1-GPU TP=1 Qwen3.8-Flash-Next IQR-V4 (BF16 KV, gqa=6, RheoSampling MTP + PHOTON-R4D 直結)
./scripts/start_2gpu_flashnext_photon.sh            # Lv 0 (デフォルト・無劣化)
./scripts/start_2gpu_flashnext_photon.sh --lv 1     # Lv 1 (r9700x2-extreme バランス高速化)
./scripts/start_1gpu_flashnext_photon.sh            # 1x R9700 AVX-512 Hybrid MoE + PHOTON-R4D

# 1-GPU 高品位 (w4nl-i8trunk) / 高速 (iq3w4) / 2-GPU 無検閲 (Qwen4-35B IQ8R TP=2)
# 全起動スクリプト共通: [--lv 0|1|2] [--photon|--no-photon] [--proxy|--no-proxy]
./scripts/start_1gpu_maxquality.sh
./scripts/start_1gpu.sh
PHOTON_HOST=0.0.0.0 PHOTON_PORT=8080 ./scripts/start_2gpu_uncensored.sh

# オフライン単体・結合・0-PII 整合テスト（GPU / 実モデル不要）
python3 -m unittest discover -s tests -v
```

## ライセンス

リポジトリ本体および `native/photon_r4d/*` は **[photon-r9700 Noncommercial No-Fee License 1.2](LICENSE)**（非商用・無償利用専用）で公開しています。`native/arch/{qwen4exp_fp8.cpp,rad_block_attn_gated_q.h}`（`StillDeadcode/radiance` 由来）および `scripts/tune-os-r9700.sh`・Flash-Next 設定群（`WANAB3/r9700x2-extreme` 由来）は Apache-2.0 に基づく独立ファイルです（詳細は [native/NOTICE](native/NOTICE) · [LICENSE](LICENSE) · [CHANGELOG.md](CHANGELOG.md) · [SECURITY.md](SECURITY.md) を参照）。
