# photon-r9700

**v0.3.0** · Python 3.11+ / PyTorch (ROCm) · [Noncommercial No-Fee License 1.2](LICENSE) · [変更履歴](CHANGELOG.md) · [セキュリティ](SECURITY.md)

**photon-r9700**（内部エンジン名 **PHOTON-Ω**）は、1x / 2x AMD Radeon AI PRO R9700 (32 GiB × 2) 上の既存 LLM（`Qwen4-35B-A3B` 30-GDN + 10-Full-Attn 3:1 Hybrid 等）に対し、**ベース重みを一切改変せず（100% 凍結）**、**ホスト RAM KV オフロード完全ゼロ（`0.00 GiB`）** で 16K〜1M+ 超長文の高速階層圧縮・Prefix-Cache Co-Refresh・2-GPU 認知推論を導入する OpenAI 互換非同期プロキシ＆研究エンジンです。富士通株式会社の階層型アーキテクチャ PHOTON（`arXiv:2512.20687` / ACL 2026）および PHOTON v2 に着想を得て独立実装しています。

- **16K〜1M 全条件 3/3 再現・`592×` 圧縮・1M Cold `0.51s` / Warm `0.24s`（425 万 tok/s）**：並列 Rust トークナイズ（区分厳密 0-drift マッピング）・Ramsauer Global Modern Hopfield（`gpu_256` 121 MiB / `cpu_256` 0 MiB）・サブグラム枝刈り 64-bit UTF-8 Byte-Engram `idf^2`・Dispersed Quota Router（8 位置ビン Greedy NMS + Late `MaxSim` + Distinct `Freq Boost` + 日英 2-Hop ブリッジ）・**4-Zone Static Slot-Budgeted Stream Arena** を統合しました。1x R9700 単体（他方 GPU `57 MiB` 完全アイドル）で **512K Cold `0.35s`（`317.1×`・Active KV `8.9 MiB`・Decode `392.3 tok/s`・vs 生 Full-KV `162.9s` 比 `463×` 高速）**、**1M Cold `0.51s`（`592.0×`・Active KV `9.6 MiB`・Decode `335.8 tok/s`）**、**1M Warm Co-Refresh `0.24s`（`4,253,506 tok/s`・Decode `403.4 tok/s`）** を全条件 `3/3 NIAH PASS`・`BUS_ERR=0` で完走します。
- **全 253 問フル品質ベンチ & 無検閲モデル公式対応**：無検閲 `Qwen4-35B-A3B-Uncensored`（IQ8R + DFlash2, TP=2）上で、公式 `HumanEval` (50)・`MBPP` (50)・`GSM8K` (100)・日本語会話/成果物 (12)・長文複数箇所取得 (12)・長文要約 (12)・長文情報統合 (12)・模擬業務引き継ぎメモ (5) の**全 253 問**を厳密比較し、**`PHOTON-Ω v0.3` `239/253 (94.5%)`**（`Transformer Full-KV` `241/253 (95.3%)` と同等品質）を**長文 41 問で `6.1×` 高速化（`267.0s → 43.9s`）**、無検閲 500K/1M「極秘監査通達」でも**拒否率 0%**（Cold `0.68–0.84s`・Warm `0.58s`）を実証しています。
- **2-GPU 認知オーケストレーション＋厳密境界 2 段階温度アニーリング**：GPU 0 Scout (`T=1`) × GPU 1 Thinker (`Looped T=3`)、SSE `</think>` 厳密境界アボートによる**思考時高温 (`T=0.75`) → 回答時低温 (`T=0.0`)** 温度アニーリング（通常 JSON & ライブ `stream: true` 両対応）、およびクエリ考慮型 8 分割 2-GPU Map-Reduce により、英語 Hard Suite **`17/17 (100%)`**（v0.2.1、生 Vanilla `15/17` 超え）および日本語 Hard Suite **`10/10 (100%)`**（v0.3、500K Cold `2.68s` / Warm `1.79s`）を達成しています。

---

## バージョン進化サマリー（AMD Radeon AI PRO R9700 / Qwen4-35B-A3B）

| マイルストーン | 512K KV 圧縮率（Active KV） | 512K TTFT / Decode | 1M 完走（圧縮率 / Cold TTFT / Warm TTFT / Decode） | 品質ベンチマークハイライト |
| :--- | ---: | ---: | ---: | :--- |
| **Original Full-KV** (`Qwen4-35B`, 1-GPU) | 1.00× (2,832 MiB) | 162.91 s / 220.7 tok/s | — | 253 問 (IQ8R TP=2): **241/253 (95.3%)** |
| **v0.1.0**（並列 Rust + 256d Hopfield + DP=2） | 70.1× (7,466 tok) | 1.23 s / 314.4 tok/s | 124.0× / 1.61 s / 0.75 s / 341.6 tok/s | EN Hard `14/17` · DP=2 `923.7 tok/s` |
| **v0.2.1**（2-GPU Cognitive + 温度アニーリング） | 70× 帯 | — | 124× / 3.57 s / 1.76 s *(思考込み)* | **EN Hard `17/17 (100%)`** · Live SSE `271.5ms` |
| **v0.2.2**（64-bit UTF-8 Byte-Engram `idf^2`） | 101.6× *(JP 773K)* | 4.42 s *(JP 500K 思考込み)* | — | **JP 24K/80K/500K `10/10` + EN `17/17`** |
| **v0.3.0 (`PHOTON-Ω`)**（4-Zone Arena + Dispersed Quota + 無検閲 TP=2） | **317.1× (8.9 MiB)** | **0.35 s** (Warm **0.21 s**) / **392–535 tok/s** | **592.0× / 0.51 s / 0.24 s / 336–403 tok/s** | **253 問 `239/253 (94.5%)` (長文 6.1× 高速)** · JP `10/10` · 拒否 0% |

---

## 導入と利用方法

> [!IMPORTANT]
> 本リポジトリは **[photon-r9700 (PHOTON-Ω) Noncommercial No-Fee License 1.2](LICENSE)**（非商用・無償利用専用）で公開されています。商用利用・有料 API 提供・社内商用業務への利用は禁止されています。

### 1. セットアップ

```bash
git clone https://github.com/WANAB3/photon-r9700.git
cd photon-r9700
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# ローカル環境設定ファイルを作成（.env.local は .gitignore 対象）
cp .env.example .env.local
# .env.local と configs/*.yaml 内のモデル・推論エンジンパスを環境に合わせて設定してください
```

### 2. プロファイル別起動コマンド

```bash
# 1. 1-GPU 単体完結（GPU 0 のみ使用・GPU 1 は 57 MiB 完全開放、1M Cold 0.51s / Warm 0.24s）
./scripts/start_1gpu.sh

# 2. 2-GPU 無検閲 Qwen4-35B-A3B (IQ8R + DFlash2 TP=2) + PHOTON-Ω
#    (OpenAI クライアント / omp 等から接続する場合は PHOTON_HOST=0.0.0.0 PHOTON_PORT=8080 等を指定)
PHOTON_HOST=0.0.0.0 PHOTON_PORT=8080 ./scripts/start_2gpu_uncensored.sh

# 3. 2-GPU Adaptive Cognitive（GPU 0 Scout T=1 × GPU 1 Thinker Looped T=3 + 温度アニーリング + Map-Reduce）
./scripts/start_2gpu_cognitive.sh

# 4. 2-GPU フル FP8 + Looped T=3（TP=2、長文 10.9× 高速化）
./scripts/start_2gpu_fp8_looped.sh

# 5. 2-GPU DP=2 最大スループット並列（4× 128K 合算 923.7 tok/s、2× 1M Cold 2.66s）
./scripts/start_2gpu_dp2.sh
```

クライアントからは通常の OpenAI 互換エンドポイント `http://<host>:<port>/v1/chat/completions`（JSON・`stream: true` SSE 両対応）へ接続するだけで自動的に長文圧縮＋キャッシュが動作します。リクエスト単位の任意ヘッダ制御にも対応しています：

- `X-Photon-Bypass: 1`：圧縮をバイパスして生プロンプトをそのまま転送（A/B 比較用）
- `X-Photon-Arena-Mode: auto | compact | balanced`：4-Zone Arena 圧縮強度切替
- `X-Photon-Mode: auto | fast | anneal | scout_thinker | mapreduce`：認知ルート指定
- `X-Photon-Think-Temp` / `X-Photon-Answer-Temp` / `X-Photon-Think-Budget`：2 段階温度アニーリング制御

---

## 主な機能

- **4-Zone Static Slot-Budgeted Stream Arena (`photon_r9700/chunker.py`)**：`Zone 0: Sink (<=120 tok)`・`Zone 1: Global Hopfield Skeleton`（質問不変プレフィックスにより Warm 2 問目以降で Prefix-Cache-Anchored Co-Refresh が即座にヒット）・`Zone 2: Promoted Tier-0 Gap-Bridged Micro-Spans`（UTF-8 文字境界安全＋改行スナップ、2 パス優先採用）・`Zone 3: Recent O(1) Window + Query` を統合し、**ホスト RAM KV オフロード `0.00 GiB`**（`2–4 MB` の文書インデックスのみ保持）で `317×@512K`・`592×@1M` を達成します。
- **Dispersed Quota Router & 多言語 UTF-8 Byte-Engram (`photon_r9700/chunker.py`)**：並列 Rust トークナイズの区分厳密スライスマッピング（0-drift）、サブグラム枝刈り付き 64-bit FNV-1a UTF-8 Byte-Engram＋二乗 IDF（日本語漢字/カナ・英語・コード対応、ストップワード辞書ゼロ）、Ramsauer Global Modern Hopfield アトラクタ（`gpu_256` 121 MiB / `cpu_256` 0 MiB）、8 位置ビン Greedy NMS、Late-Interaction `MaxSim`、Distinct-Hit `Freq Boost`、日英 2-Hop ブリッジ展開を統合しています。
- **Adaptive 2-GPU Cognitive Proxy & 厳密境界温度アニーリング (`photon_r9700/cognitive.py`, `proxy.py`)**：Hopfield 認知シグナル（`entropy`・`lex_peak_z`・`conflict_score`）による自動ルーティング、SSE `</think>` 厳密境界アボートによる 2 段階温度アニーリング（`T=0.75 → 0.0`、ライブ SSE ストリーミング対応）、クエリ考慮型 8 分割 2-GPU Map-Reduce、Least-Inflight DP=2 ロードバランサ、OpenAI 配列型 `content` / `--force-model` に対応しています。
- **純 Full-Attention PyTorch 研究エンジン (`photon_r9700/pure_transformer/engine.py`)**：`Qwen2.5-3B-Instruct`（BF16 SDPA）上で `B0`（Baseline）/ `B1`（PHOTON v1 固定圧縮）/ `B2`（PHOTON v2 浅層垂直 Prefill + Hopfield + 0-RAM Exact Recompute）を同一エンジン上で厳密比較できます。

---

## 実測ベンチマーク（2x AMD Radeon AI PRO R9700, 全実行 `BUS_ERR=0`）

### 1. BetterBench 公式フェーズ別実測（`--prefill` / `--decode` / `--concurrency`）

公式 **[GGZ14/BetterBench](https://github.com/GGZ14/BetterBench)** (`v0.6.1`, `corpus v1.0`, `temp=0.7`, コールドプレフィックスキャッシュ / 毎回ランダム単語シャッフル nonce) を、`--prefill`・`--decode`・`--concurrency` の各フェーズごとに単独実行し、同一バックエンド（`Qwen4-35B-A3B-Uncensored IQ8R + DFlash2, TP=2`, 2x AMD Radeon AI PRO R9700）上で **Original Full-KV (`:8187`)** と **`PHOTON-Ω v0.3` (`:8080`, `gpu_256`)** を厳密比較しました。

実測 JSON：[bb_fullkv_prefill.json](benchmarks/betterbench/bb_fullkv_prefill.json) · [bb_photon_prefill.json](benchmarks/betterbench/bb_photon_prefill.json) · [bb_fullkv_decode.json](benchmarks/betterbench/bb_fullkv_decode.json) · [bb_photon_decode.json](benchmarks/betterbench/bb_photon_decode.json) · [bb_fullkv_concurrency.json](benchmarks/betterbench/bb_fullkv_concurrency.json) · [bb_photon_concurrency.json](benchmarks/betterbench/bb_photon_concurrency.json)

![BetterBench v0.6.1 フェーズ別実測サマリー（Prefill / Decode / Concurrency）](figures/betterbench_phase_summary.png)

#### Phase 1: `--prefill`（Prompt Processing 深度スイープ：2K → 1M, コールドキャッシュ, 1 warmup + 3 runs）

| 目標深度 | 実トークン数 (med) | Full-KV TTFT p50 | Full-KV PP t/s (med) | **PHOTON-Ω TTFT p50** | **PHOTON-Ω PP t/s (med)** | 速度比 (vs Full-KV) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2,000** *(bypass)* | ~1,520 | 124.3 ms | 12,269.3 t/s | **126.5 ms** | **11,987.6 t/s** | 0.98× |
| **8,000** | ~5,950 | 394.2 ms | 15,098.4 t/s | **108.9 ms** | **54,642.4 t/s** | **3.62×** |
| **16,000** | ~11,850 | 803.1 ms | 14,739.6 t/s | **112.9 ms** | **104,066.1 t/s** | **7.06×** |
| **32,000** | ~23,600 | 1,623.8 ms | 14,520.4 t/s | **113.0 ms** | **209,199.8 t/s** | **14.41×** |
| **60,000** | ~44,100 | 3,075.3 ms | 14,335.4 t/s | **118.8 ms** | **372,115.5 t/s** | **25.96×** |
| **128,000** | 93,926 | — *(>65K skip)* | _skipped_ | **132.6 ms** | **708,206.4 t/s** | Full-KV 超過域 |
| **256,000** | 188,120 | — *(>65K skip)* | _skipped_ | **180.9 ms** | **1,037,503.6 t/s** | Full-KV 超過域 |
| **512,000** | 376,308 | — *(>65K skip)* | _skipped_ | **234.2 ms** | **1,608,734.5 t/s** | Full-KV 超過域 |
| **1,000,000** | 734,938 | — *(>65K skip)* | _skipped_ | **346.5 ms** | **2,121,371.6 t/s** | **2.12M tok/s** |

#### Phase 2: `--decode`（Single-Stream Batch=1：全 8 カテゴリ × 10 passes + 2 warmup, DFlash2 Speculative）

| カテゴリ | Full-KV TTFT p50 | Full-KV update p99 | Full-KV tok/upd | Full-KV Decode (med) | **PHOTON-Ω TTFT p50** | **PHOTON-Ω update p99** | **PHOTON-Ω tok/upd** | **PHOTON-Ω Decode (med)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `chat` | 36.7 ms | 9.1 ms | 2.38 | 341.0 t/s | **36.3 ms** | **9.2 ms** | 2.41 | **295.5 t/s** |
| `code` | 34.4 ms | 9.3 ms | 3.05 | 406.0 t/s | **33.9 ms** | **9.3 ms** | 2.99 | **371.8 t/s** |
| `file_edit` | 37.9 ms | 17.0 ms | 3.13 | 405.3 t/s | **41.5 ms** | **16.7 ms** | 3.23 | **397.1 t/s** |
| `json` | 34.4 ms | 9.3 ms | 3.43 | 479.1 t/s | **34.5 ms** | **9.2 ms** | 3.54 | **482.4 t/s** |
| `math` | 30.4 ms | 9.2 ms | 3.96 | 479.4 t/s | **30.7 ms** | **9.2 ms** | 3.87 | **482.5 t/s** |
| `prose` | 33.8 ms | 8.7 ms | 1.94 | 266.5 t/s | **32.9 ms** | **8.7 ms** | 1.93 | **267.1 t/s** |
| `reasoning` | 34.6 ms | 8.9 ms | 2.23 | 293.0 t/s | **34.1 ms** | **9.0 ms** | 2.22 | **283.3 t/s** |
| `summarization` | 39.6 ms | 9.3 ms† | 3.02 | 381.2 t/s | **37.0 ms** | **9.2 ms†** | 3.14 | **381.9 t/s** |
| **Weighted Combined** | **35 ms** | **9.9 ms** | — | **370.9 t/s** | **35 ms** | **9.9 ms** | — | **358.5 t/s** |

- プロキシ経由による TTFT 遅延増加は **`0 ms`（35 ms vs 35 ms）**、ストリーミング更新ジッタ増加も **`0.0 ms`（update p99 = 9.9 ms vs 9.9 ms）**、`80/80` 全実行で DFlash2 投機デコードのマルチトークン更新を維持しています。

#### Phase 3: `--concurrency`（同時実行スイープ：c = 1 / 2 / 4 / 8, 各 24 リクエスト）

| 同時実行数 (`c`) | ok/req | Full-KV Aggregate t/s | Full-KV TTFT p50 / p99 | Full-KV Per-Req med | **PHOTON-Ω Aggregate t/s** | **PHOTON-Ω TTFT p50 / p99** | **PHOTON-Ω Per-Req med** |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | 24/24 | 334.6 t/s | 34.0 / 47.8† ms | 370.3 t/s | **334.5 t/s** | **34.4 / 43.5† ms** | **375.6 t/s** |
| **2** | 24/24 | 488.0 t/s | 47.5 / 54.9† ms | 284.5 t/s | **493.8 t/s** | **47.9 / 70.1† ms** | **275.4 t/s** |
| **4** | 24/24 | 657.5 t/s | 54.7 / 86.0† ms | 197.4 t/s | **674.0 t/s** | **56.5 / 89.4† ms** | **203.3 t/s** |
| **8** | 24/24 | 791.5 t/s | 69.0 / 107.8† ms | 133.4 t/s | **807.3 t/s** | **69.0 / 106.2† ms** | **135.1 t/s** |

### 2. `16K 〜 1M` 系統的スケーリング比較（1x R9700 `Qwen4-35B-A3B`）

実測データ：[benchmarks/results_vs_lux_qwen4.json](benchmarks/results_vs_lux_qwen4.json)（他方 GPU 完全アイドル `57 MiB / 0.06 GB`、30 層 GDN 静的 FP32 State = `60.0 MiB` 定数、Host KV RAM = **`0.00 GB`**）。

![PHOTON-Ω v0.3 vs Original Full-KV 16K〜1M 系統的性能スケーリング](figures/photon_omega_16k_1m_scaling.png)

| 入力長（実トークン） | 方式 | OOM | 3-Needle NIAH | KV 常駐スロット（削減率） | Active KV (`i4r`) | Decode 速度 | TTFT（最初の出力） | Prefill 実効速度 |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **16K** (16,001) | Original Full-KV | No | 3/3 | 16,024 (1.00×) | 88.0 MiB | 396.3 tok/s | 1.67 s | 9,556 tok/s |
| **16K** (16,001) | **PHOTON-Ω Cold** | No | **3/3** | **1,312 (12.20×)** | **7.2 MiB** | **434.6 tok/s** | **0.97 s** *(初回JIT含)* | **16,435 tok/s** |
| **32K** (32,168) | Original Full-KV | No | 3/3 | 32,191 (1.00×) | 176.8 MiB | 303.6 tok/s | 3.20 s | 10,037 tok/s |
| **32K** (32,168) | **PHOTON-Ω Cold** | No | **3/3** | **1,316 (24.44×)** | **7.2 MiB** | **432.0 tok/s** | **0.13 s** | **249,558 tok/s** |
| **64K** (64,229) | Original Full-KV | No | 3/3 | 64,252 (1.00×) | 352.9 MiB | 283.1 tok/s | 6.31 s | 10,182 tok/s |
| **64K** (64,229) | **PHOTON-Ω Cold** | No | **3/3** | **1,743 (36.85×)** | **9.6 MiB** | **527.4 tok/s** | **0.17 s** | **376,931 tok/s** |
| **128K** (128,924) | Original Full-KV | No | 3/3 | 128,932 (1.00×) | 708.2 MiB | 291.7 tok/s | 12.97 s | 9,939 tok/s |
| **128K** (128,924) | **PHOTON-Ω Cold** | No | **3/3** | **1,747 (73.80×)** | **9.6 MiB** | **568.9 tok/s** | **0.21 s** | **605,561 tok/s** |
| **256K** (258,152) | Original Full-KV | No | 3/3 | 258,156 (1.00×) | 1,418.1 MiB | 283.5 tok/s | 27.72 s | 9,312 tok/s |
| **256K** (258,152) | **PHOTON-Ω Cold** | No | **3/3** | **1,758 (146.84×)** | **9.7 MiB** | 148.8 tok/s | **0.47 s** | **554,093 tok/s** |
| **512K** (515,603) | Original Full-KV | No | 3/3 | 515,612 (1.00×) | 2,832.3 MiB | 220.7 tok/s | 162.91 s | 3,165 tok/s |
| **512K** (515,603) | **PHOTON-Ω Cold** | No | **3/3** | **1,626 (317.10×)** | **8.9 MiB** | **392.3 tok/s** | **0.35 s (463×)** | **1,464,781 tok/s** |
| **512K** (515,607) | **PHOTON-Ω Warm CR** | No | **3/3** | **1,628 (316.71×)** | **8.9 MiB** | **535.1 tok/s** | **0.21 s** | **2,480,072 tok/s** |
| **1M** (1,033,598) | **PHOTON-Ω Cold** | No | **3/3** | **1,746 (591.98×)** | **9.6 MiB** | **335.8 tok/s** | **0.51 s** | **2,039,057 tok/s** |
| **1M** (1,033,602) | **PHOTON-Ω Warm CR** | No | **3/3** | **1,748 (591.31×)** | **9.6 MiB** | **403.4 tok/s** | **0.24 s** | **4,253,506 tok/s** |

### 3. 全 253 問 総合品質ベンチ（無検閲 `Qwen4-35B-A3B-Uncensored IQ8R TP=2`）

実測データ：[benchmarks/results_full_253_uncensored.json](benchmarks/results_full_253_uncensored.json)（同一モデル・同一決定論デコード条件 `T=0.0, top_k=1, seed=42` での `Transformer Full-KV` vs `PHOTON-Ω v0.3` 厳密比較）。

![全 253 問品質・長文速度比較（無検閲 Qwen4-35B-A3B IQ8R TP=2）](figures/photon_omega_253_quality.png)

| 試験（問数） | データ出所 / 内容 | Transformer (Full-KV) | **PHOTON-Ω v0.3** | TF 合計時間 | **PHOTON-Ω 時間** | 平均 KV 圧縮 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **HumanEval** (50) | 公式 `openai/openai_humaneval` | 49/50 | **48/50** | 9.8 s | 9.8 s | 1.0× |
| **MBPP** (50) | 公式 `google-research-datasets/mbpp` (sanitized) | 45/50 | **45/50** | 9.0 s | 8.1 s | 1.0× |
| **GSM8K** (100) | 公式 `openai/gsm8k` (test) | 98/100 | **98/100** | 15.1 s | 14.7 s | 1.0× |
| **日本語会話・成果物** (12) | 業務成果物＋ペネトレーション報告書（拒否 0%） | 11/12 | **11/12** | 41.5 s | 41.6 s | 1.0× |
| **長文から複数箇所の情報を取得** (12) | 24K〜128K 日英マルチニードル・2-Hop・極秘監査通達 | 12/12 | **12/12** | 70.6 s | **8.0 s (8.9×)** | **44.7×** |
| **長文要約（補足採点）** (12) | 24K〜96K 日英 6 領域アーカイブ要約 | 11/12 | **10/12** | 87.5 s | **18.4 s (4.8×)** | **45.4×** |
| **長文の情報統合（補足採点）** (12) | 24K〜96K 改訂弁別＋分散事実統合 | 10/12 | **10/12** | 80.4 s | **7.9 s (10.2×)** | **50.5×** |
| **模擬業務の引き継ぎメモ（補足採点）** (5) | 24K〜64K 日本語シフト・障害・監査・リリース引き継ぎ | 5/5 | **5/5** | 28.5 s | **9.6 s (3.0×)** | **37.1×** |
| **合計 (TOTAL 253 問)** | **長文 41 問 合計速度比：`6.1×` 高速化** | **241/253 (95.3%)** | **239/253 (94.5%)** | 長文 267.0 s | **長文 43.9 s** | — |

- **無検閲 日本語 500K / 1M「極秘監査通達」検証（拒否率 0%）**：
  - **500K Cold**（`681,526 → 1,999 tok`, **`340.93×`**）：前処理 `204.6 ms`・回答完了 **`0.84 s`**・**`3/3 PASS`**
  - **500K Warm**（`681,527 → 2,000 tok`, `cache=True`）：前処理 **`51.7 ms`**・回答完了 **`0.58 s`**・**`3/3 PASS`**
  - **1M Cold**（`903,420 → 2,015 tok`, **`448.35×`**）：前処理 `274.1 ms`・回答完了 **`0.68 s`**・**`3/3 PASS`**

### 4. 2-GPU Cognitive（`Scout T=1 × Thinker Looped T=3` + 温度アニーリング）& 日本語 Hard Suite

実測データ：[benchmarks/results_cognitive_v02.json](benchmarks/results_cognitive_v02.json)・[benchmarks/results_jp_engram.json](benchmarks/results_jp_engram.json)

| 検証項目 | 自動選択ルート | 実測結果 | ハイライト |
| :--- | :--- | :---: | :--- |
| **英語 Hard Quality Suite（17 問, v0.2.1）** | `anneal` / `scout_thinker` / `mapreduce` | **`17/17 (100%)`** | Vanilla `15/17` 超え・弁別 `6/6`・統合 `4/4`・要約 `2/2` |
| **日本語 Hard Suite（24K/80K/500K, v0.3）** | `scout_thinker` / `mapreduce` | **`10/10 (100%)`** | 日本語 2-Hop `蒼穹計画→白虎基盤→石狩第三拠点` PASS・500K Cold `2.68s` / Warm `1.79s` (`388.8×`) |
| **ライブ SSE 温度アニーリング (`stream: true`)** | `anneal_stream` (`0.75 → 0.0`) | **`PASS`** | **`271.5 ms`**（重複ゼロ・厳密 `</think>` 境界アボート） |
| **全体厳密カウント（`32K`・分散 7 件）** | `mapreduce_2gpu`（8 分割並列） | **`PASS` (`Total: 7`)** | `3.86 s`（クエリ考慮型 8 分割並列） |

---

<details>
<summary><strong>詳細ベンチマーク（1M 前処理マイクロベンチ / FP8 Looped T=3 / DP=2 並列 / 純 Full-Attention Plan B）</strong></summary>

#### 1M 前処理マイクロベンチ（[benchmarks/results_preprocess.json](benchmarks/results_preprocess.json)）

| バックエンド | GPU VRAM | 1M Cold 合計 | 内訳 (`tok / hop / route`) | 1M Warm キャッシュヒット | Hard 14 問 Recall |
| :--- | ---: | ---: | :--- | ---: | :---: |
| 旧 `gpu_2048`（単スレッド） | 970.0 MiB | 1,391.8 ms | `810.8 / 452.9 / 120.5 ms` | — | 14/14 |
| 新 `gpu_2048`（並列 Rust tok） | 970.0 MiB | 1,093.9 ms | `120.1 / 923.4 / 46.9 ms` | 36.8 ms | 14/14 |
| **新 `gpu_256`（直交 256-dim）** | **121.2 MiB** | **356.3 ms** *(v0.3: ~306 ms)* | `121.8 / 184.2 / 46.7 ms` | **37.0 ms** | **14/14** |
| **新 `cpu_256`（0 VRAM・32T）** | **0.0 MiB** | **828.2 ms** | `129.1 / 628.0 / 67.0 ms` | **63.1 ms** | **14/14** |

#### 2-GPU FP8 Looped `T=3` & 2-GPU DP=2（[benchmarks/results_profiles.json](benchmarks/results_profiles.json)）

- **Profile 2 (`2gpu-fp8-looped`, TP=2 フル FP8 + Looped `T=3` + `u2` MTP)**：97K TTFT `14.88s → 1.36s`（**`10.9×`**・`71,464 t/s`）、Decode **`140.1 t/s`**、KV `-92.5%`。
- **Profile 3 (`2gpu-dp2`, 独立 2 ワーカー並列)**：`4× 128K Cold` を `2.82s` で処理（**合算 Decode `923.7 t/s`**、`4/4 NIAH`）、`2× 1M Cold`（合計 203 万 tok）を **`2.66s`**（**合算実効 PF `1,114,833 t/s`**、`2/2 NIAH`）。

#### 純 Full-Attention 検証（[photon_r9700/pure_transformer/engine.py](photon_r9700/pure_transformer/engine.py), `Qwen2.5-3B-Instruct` BF16 SDPA, 64K）

- `B0` Baseline：`13.72s` TTFT / `12.0 t/s` Decode / `2,306 MiB` KV / Hard Suite `17/17`
- `B1` PHOTON v1（凍結固定圧縮）：`5.43s` / `55.0 t/s` / `45.9 MiB (-98.0%)` / Hard Suite `3/17`
- `B2` PHOTON v2（学習ゼロ・浅層垂直 Prefill + Hopfield + 0-RAM Exact Recompute `512 tok = 43.3 ms`）：**`1.77s (7.75×)`** / **`42.0 t/s (3.50×)`** / **`260.4 MiB (-88.7%)`** / Hard Suite **`13/17`**（類似情報弁別 `5/6`・複数事実統合 `4/4`）

#### 図の再生成

```bash
uv run --no-project --with matplotlib --with numpy python3 scripts/generate_figures.py
```

</details>

---

## ライセンス

**[photon-r9700 (PHOTON-Ω) Noncommercial No-Fee License 1.2](LICENSE)**（非商用・無償利用ライセンス）で公開しています。詳細は [LICENSE](LICENSE) および [LICENSE-RESEARCH.md](LICENSE-RESEARCH.md) を参照してください。商用利用には別途事前の書面許諾および必要な特許ライセンスが必要です。
