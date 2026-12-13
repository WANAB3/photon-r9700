# photon-r9700

1× / 2× AMD Radeon AI PRO R9700（`gfx1201`, 32 GiB × 2）上の `Qwen4-35B-A3B` および `Qwen3.8-Flash-Next`（**Radiance `2.5` & `2.9+` Dual-ABI 対応**）向けに、**エンジン内蔵 KV 層 2-Tier Semigroup Attention プラグイン（`PHOTON-R4D v1.3.0`）**と、任意の超長文高速圧縮プロキシ（`PHOTON-Ω`）を同梱した個人実験リポジトリです。

富士通の PHOTON 論文（`arXiv:2512.20687`）、`Altena-Works/Lux`（GQA-Folded 2-Tier Semigroup & Chan 半群）、`kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver`（`α1.4`）、`yasakani-dev/yasakani`（`v0.7.4` エージェント運用知見）、および [`WANAB3/r9700x2-extreme`](https://github.com/WANAB3/r9700x2-extreme) の RDNA4 Wave32 最適化を取り入れており、Radiance 本体やモデルを一切改変せず `RADIANCE_HOME` の独立プラグイン（`kernels/photon_r4d.so` + `architectures/qwen4exp_fp8.so`）として組み込みます。**[Noncommercial No-Fee License 1.2](LICENSE)**（非商用・無償利用専用）の下で公開しています。

## `v1.3.0` アップデート（上流 4 系統合 & RDNA4 GQA-Folded 半群カーネル）

- **Radiance `v2.5.0` (`ABI 47`) & `v2.9.0+` (`ABI 50`) Dual-ABI 対応（`native/arch/`, `configs/1gpu_qwen4_gguf_v29.yaml`）**：
  - `native/arch/build.sh` が `$RADIANCE_DIR/abi/rad_abi.h` の `RAD_ABI_VERSION` を自動判定し、`v2.5.0`（`r9700x2-extreme`）と上流最新 `v2.9.0+`（`native/arch/v29/`）の双方に対応。
  - `v2.9.0+` 側では上流の **`op_qkv_multi`**（回転 INT8 `i8a8h` 融合 QKV 射影）、**`hc_write_read`**（融合 HyperConnection 読み書き）、DFlash2 `tail_tap`、および **`.rad` 変換不要の `.gguf` 直読み**（`configs/1gpu_qwen4_gguf_v29.yaml`）を取り込みつつ `RADIANCE_PHOTON_KV=1` フックを完全統合。
- **GQA-Folded 協調 WGP カーネル & Chan 並列分散半群（`native/photon_r4d/`、`Lux v1.0` 着想）**：
  - `photon_two_tier_gqa_k<8|6, 1|2>` を新設：同一 KV ヘッドを共有する GQA 全クエリヘッド（`Qwen4-35B` `gqa=8` / `Qwen3.8-Flash-Next` `gqa=6`）を 1 WGP 内に束ね、各 Wave が異なる KV トークン／Tier-2 半群ブロックを並列ロード＆逆量子化して LDS（`16,448 B` / `12,336 B`）で共有することで、**KV グローバルメモリ帯域と `i4r`/`i8` 逆量子化命令を 6〜8 倍削減**。
  - `photon_kv_update` を数値安定な **Chan / Welford オンライン分散**（$|\mu| \gg \sigma$ での桁落ち解消）に刷新し、任意ブロック幅の結合則を満たす半群マージ API `photon_semigroup_merge_{f32,bf16}` と GPU 不要の CPU 単体検証 `test_photon_r4d_host`（`3/3 PASS`）を追加。
  - RDNA4 (`gfx1201`) AMDGPU ELF 検証で **全 11 カーネルすべて `priv_spill = 0 B`（レジスタスピル完全ゼロ）** を確認。
- **`PHOTON Rebuilt α1.3–α1.4` & `YASAKANI v0.7.3–v0.7.4` プロキシ改善（`photon_r9700/chunker.py`, `proxy.py`）**：
  - **チャンク境界・再現率強化（`α1.4`）**：末尾改行・単一改行結合プロンプトの指示保護、インデント継続行スナップ、`only` / `のみ` / `だけ` スコープ優先選抜、および `--header-first` / `X-Photon-Header-First: 1` オプションを追加。
  - **コーディングエージェント・Anthropic API 対応（`v0.7.4`）**：`tool_calls` 引数 JSON の正規化と過去ターンの空 `reasoning_content` 除去（16+ ターン KV キャッシュ対称化）、末尾の進行中 `assistant(tool_calls) <-> tool` チェーンを壊さない古いツール履歴プレフィックス圧縮（`>= 24,000` 字）、SSE クライアント切断時の即時解放、および `POST /v1/messages` エンドポイントを追加。

## 実測サマリー（`PHOTON-R4D`）

全実行 `NEW_BUS_ERR=0`・`v1.3.0` 全 11 カーネル `priv_spill=0B`・`1× R9700` は GPU 1 完全アイドル。テキスト圧縮プロキシを通さず **推論エンジン直結（`:8187`）** で検証しています（実機 GPU パリティは `v1.1.0`・E2E 速度/アブレーションは `v1.0.0` 実測、`v1.3.0` は `ABI 47/50` 両ビルド・ELF `0 B` スピル・CPU テスト `11/11` & `3/3` 検証済）。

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

export RADIANCE_DIR=/path/to/radiance   # Radiance v2.5 (ABI 47) または v2.9+ (ABI 50) を自動判定
export ROCM_DIR=/path/to/rocm-sdk       # bin/hipcc を含むディレクトリ

./native/build_all.sh
# 出力: native/dist/kernels/photon_r4d.so, native/dist/architectures/qwen4exp_fp8.so

# GPU 不要のホスト CPU 半群結合則・オラクル検証 / 実機 GPU vs CPU パリティ検証 (24 ケース)
./native/photon_r4d/build/test_photon_r4d_host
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
