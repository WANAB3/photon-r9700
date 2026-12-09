# photon-r9700

1× / 2× AMD Radeon AI PRO R9700（`gfx1201`, 32 GiB × 2）上の `Qwen4-35B-A3B`（Radiance 2.5）向けに、**エンジン内蔵 KV 層 2-Tier Semigroup Attention プラグイン（`PHOTON-R4D v1.0.0`）**と、任意の超長文高速圧縮プロキシ（`PHOTON-Ω`）を同梱した個人実験リポジトリです。

富士通の PHOTON 論文（`arXiv:2512.20687`）および `Altena-Works/Lux` の 2-Tier Semigroup 設計に着想を得ており、Radiance 本体や `.rad` モデルを一切改変せず `RADIANCE_HOME` の独立プラグイン（`kernels/photon_r4d.so` + `architectures/qwen4exp_fp8.so`）として組み込みます。**[Noncommercial No-Fee License 1.2](LICENSE)**（非商用・無償利用専用）の下で公開しています。

## 実測サマリー（`PHOTON-R4D v1.0.0`）

全実行 `NEW_BUS_ERR=0`・スタックスピル `0 B`（`priv_spill=0B`）・`1× R9700` は GPU 1 完全アイドル。テキスト圧縮プロキシを通さず **推論エンジン直結（`:8187`）** で検証しています。

| 検証項目 | `PHOTON-R4D v1.0.0` (`C=64, UNFOLD=22, BG=1`) | 比較基準（Stock / 比較モード） | 備考 |
|---|---:|---:|---|
| **Gate 1: GPU vs CPU 厳密一致** (`test_photon_r4d`) | **`18/18 PASS`** (`kv_upd=0.000000`, `attn<=0.000122`) | FP32 ホスト参照実装 | `bf16` / `i8` / 回転 `i4r`, `q=1,8`, 32K |
| **Gate 3A: 予算内（`<= 2048` tok）完全一致** | **`5/5 SHA-256 一致`** | Stock Radiance 2.5 | `<= 2048` は Stock `libr4d` へ無劣化委譲 |
| **Gate 3B: 4 モードアブレーション**（24K〜48K 直結） | **`8/8 PASS`** (`u8` / `u22` 両方) | Hard Evict `BG=0`: **`7/8`** *(VarTrk 失敗)*<br>Pure Semi `UNFOLD=0`: **`3/8`** *(大域要約のみ維持)* | 同一 `UNFOLD=8` で `BG=1` が 5-hop 変数追跡を回復 |
| **生 Prefill 8K / 32K / 64K / 128K / 240K** (`1× R9700`) | **`10,715 / 10,180 / 10,054 / 9,820 / 9,314 t/s`** | Stock: `10,564 / 10,245 / 9,990 / 9,801 / 9,317` | オーバーヘッド `< 0.2%`（240K 針抽出 PASS） |
| **生成速度** (`<= 2K` DFlash2 / コード / 140行編集) | **`232.1`** / **`398.7`** / **`462.9 t/s`** | YASAKANI v0.7.2: `228.1 / 298.2 / 547.2` | 140行編集は生成途中で 2048 境界を自動遷移 |
| **長文生成速度** (24–32K `u8` / `u22`, 128K `u22`) | **`227–293`** (`u8`) / **`215–220`** (`u22`) / `106.2 t/s` | Stock: `251–292` / `158.0–175.3 t/s` | `kv_photon` VRAM: `800 B/tok`（262K=`200 MiB`） |
| **TP=2 `Uncensored IQ8R` (`i8` KV)** | **`244.1 t/s`** (短文) / **`12,130` PP · `203.0` dec** (13K) | `kv_photon`: **`400 MiB/card`** (1.05M tok) | 2 枚並列・`i8` KV 動作確認済 |

### 仕組み（`PHOTON-R4D` + 任意 `PHOTON-Ω`）

- **`PHOTON-R4D`（`native/photon_r4d/`, `native/arch/`）**：10 層の Full-Attention に対して専用 KV グループ `kv_photon`（`block_size=64`, `5×256` BF16 = `[mu_k, var_k, k_min, k_max, v_bar]`, 10 層計 `800 B/tok`）を常時維持。予算超過時（`> 2048` tok）に **Tier 1（Sink + Recent + Quest AABB Top-K 展開ブロック）** と **Tier 2（未展開ブロックの 2 次キュムラント補正付き半群要約）** を同一 Online Softmax 内で統合します（回転 `i4r` KV は直交基底 $R = HD/\sqrt{256}$ のまま統計保持し更新時 FWHT 不要）。
- **正直なトレードオフ**：`PHOTON-R4D` は生 Prefill 速度・短文品質を損なわず真の KV 層 2-Tier Semigroup Attention を実現しますが、64K〜240K の純粋デコード速度は現状の Wave32 スカラーカーネル（`93–117 t/s`）が Stock `libr4d` の FP16 WMMA 融合カーネル（`158–174 t/s`）に及びません。超長文の体感をさらに詰めたい場合はプロキシ層の `PHOTON-Ω`（1M `0.35–0.51 s`、`10/10` 合言葉チャット）も併用できます。

詳細な実測テーブル（Gate 1 / 3A / 3B / 3C、YASAKANI v0.7.2 同格比較、BetterBench v0.6.1、16K〜1M スケーリング、253 問品質、合言葉マルチターン）は **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** を参照してください。

## ビルド・起動

### 1. `PHOTON-R4D` ネイティブプラグイン（RDNA4 `gfx1201`）

```bash
export RADIANCE_DIR=/path/to/radiance
export ROCM_DIR=/path/to/rocm-sdk   # bin/hipcc を含むディレクトリ

./native/build_all.sh
# 出力: native/dist/kernels/photon_r4d.so, native/dist/architectures/qwen4exp_fp8.so

# 単体 GPU vs CPU パリティ検証 (18 ケース)
HIP_VISIBLE_DEVICES=0 ./native/photon_r4d/build/test_photon_r4d

# Radiance 2.5 で有効化して起動（本体ソース・.rad 無改変）
RADIANCE_HOME="$PWD/native/dist:$RADIANCE_DIR/build/radiance_home" \
RADIANCE_PHOTON_KV=1 \
RADIANCE_PHOTON_SINK=128 RADIANCE_PHOTON_RECENT=512 RADIANCE_PHOTON_UNFOLD=22 \
RADIANCE_PHOTON_BG=1 RADIANCE_PHOTON_CUMULANT=1 \
  "$RADIANCE_DIR/build/bin/radiance" --config configs/1gpu_maxquality_w4nl.yaml
```

### 2. Python プロキシ（任意・`PHOTON-Ω` 併用時）

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env.local

# 1-GPU 高品位 (w4nl-i8trunk) / 高速 (iq3w4) / 2-GPU 無検閲 (IQ8R TP=2)
./scripts/start_1gpu_maxquality.sh
./scripts/start_1gpu.sh
PHOTON_HOST=0.0.0.0 PHOTON_PORT=8080 PHOTON_R4D=1 ./scripts/start_2gpu_uncensored.sh
```

## ライセンス

リポジトリ本体および `native/photon_r4d/*` は **[photon-r9700 Noncommercial No-Fee License 1.2](LICENSE)**（非商用・無償利用専用）で公開しています。`native/arch/{qwen4exp_fp8.cpp,rad_block_attn_gated_q.h}` は Apache-2.0 の `StillDeadcode/radiance` 由来ファイルを最小フック拡張した独立プラグインです（詳細は [native/NOTICE](native/NOTICE) · [LICENSE](LICENSE) · [CHANGELOG.md](CHANGELOG.md) · [SECURITY.md](SECURITY.md) を参照）。
