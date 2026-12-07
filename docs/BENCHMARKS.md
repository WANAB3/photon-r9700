# photon-r9700 実測ベンチマーク詳細

2× AMD Radeon AI PRO R9700（`gfx1201`, 32 GiB × 2）上での `photon-r9700`（`PHOTON-Ω v0.3`）の全実測結果です（全実行 `BUS_ERR=0`）。

> **前提の明記**：`PHOTON-Ω` はモデル重みや GPU 内部の Prefill カーネルを変更せず、プロキシ層で入力テキストを ~1.1K–2.0K トークンへ圧縮してから推論エンジン（Radiance）へ渡します。したがって **GPU 本体の生 Prefill 速度（`14.3–15.1K tok/s`）は変化せず**、長文の待ち時間（TTFT）と KV キャッシュ消費量を削減する仕組みです。

---

## 1. BetterBench v0.6.1 フェーズ別実測（`--prefill` / `--decode` / `--concurrency`）

公式 **[GGZ14/BetterBench](https://github.com/GGZ14/BetterBench)**（`v0.6.1`, `corpus v1.0`, `temp=0.7`, コールドプレフィックスキャッシュ / 毎回ランダム単語シャッフル nonce）を各フェーズ単独で実行し、同一バックエンド（`Qwen4-35B-A3B-Uncensored IQ8R + DFlash2, TP=2`, `max_model_len=65536`）上で **Original Full-KV (`:8187`)** と **`PHOTON-Ω v0.3` (`:8080`, `gpu_256`)** を比較しました。

生 JSON：[bb_fullkv_prefill.json](../benchmarks/betterbench/bb_fullkv_prefill.json) · [bb_photon_prefill.json](../benchmarks/betterbench/bb_photon_prefill.json) · [bb_fullkv_decode.json](../benchmarks/betterbench/bb_fullkv_decode.json) · [bb_photon_decode.json](../benchmarks/betterbench/bb_photon_decode.json) · [bb_fullkv_concurrency.json](../benchmarks/betterbench/bb_fullkv_concurrency.json) · [bb_photon_concurrency.json](../benchmarks/betterbench/bb_photon_concurrency.json)

![BetterBench v0.6.1 フェーズ別実測サマリー（Prefill / Decode / Concurrency）](../figures/betterbench_phase_summary.png)

### Phase 1: `--prefill`（2K → 1M 深度スイープ, コールドキャッシュ, 1 warmup + 3 runs）

- **生 Full-KV（`:8187`）の純粋な GPU Prefill 速度**：`14,335 〜 15,098 tok/s`（60K / 実 44,085 tok で `3,075.3 ms`、65K 超過は仕様上スキップ）。
- **PHOTON-Ω（`:8080`）の 1M 目標（実 `734,938 tok` / 4.00 MB）の実測内訳（`TTFT 346.5 ms`）**：
  - ① 並列 Rust トークナイズ（4.00 MB 全文）：`104.5 ms`
  - ② `gpu_256` Hopfield + 選別・組立（`734,874 → 1,438 tok`, `-99.8%`）：`106.0 ms`（前処理計 `210.5 ms`）
  - ③ GPU 本体（Radiance）の実際の Prefill（`1,460 tok` のみ）：`~135 ms`

| 目標深度 | 実入力トークン (med) | Full-KV TTFT p50 | Full-KV 生 GPU PP t/s | **PHOTON-Ω TTFT p50** | 短縮倍率 (vs Full-KV) | 圧縮込み実効値 (`入力÷TTFT`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2,000** *(bypass)* | ~1,520 | 124.3 ms | 12,269 t/s | **126.5 ms** | 0.98× | 11,988 t/s |
| **8,000** | ~5,950 | 394.2 ms | 15,098 t/s | **108.9 ms** | **3.62×** | 54,642 t/s |
| **16,000** | ~11,850 | 803.1 ms | 14,740 t/s | **112.9 ms** | **7.11×** | 104,066 t/s |
| **32,000** | ~23,600 | 1,623.8 ms | 14,520 t/s | **113.0 ms** | **14.37×** | 209,200 t/s |
| **60,000** | ~44,100 | 3,075.3 ms | 14,335 t/s | **118.8 ms** | **25.89×** | 372,116 t/s |
| **128,000** | 93,926 | _skipped_ (>65K) | — | **132.6 ms** | — | 708,206 t/s |
| **256,000** | 188,120 | _skipped_ (>65K) | — | **180.9 ms** | — | 1,037,504 t/s |
| **512,000** | 376,308 | _skipped_ (>65K) | — | **234.2 ms** | — | 1,608,735 t/s |
| **1,000,000** | 734,938 | _skipped_ (>65K) | — | **346.5 ms** | — | 2,121,372 t/s |

### Phase 2: `--decode`（Single-Stream Batch=1, 全 8 カテゴリ × 10 passes + 2 warmup）

| カテゴリ | Full-KV TTFT p50 | Full-KV update p99 | Full-KV Decode (med) | **PHOTON-Ω TTFT p50** | **PHOTON-Ω update p99** | **PHOTON-Ω Decode (med)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `chat` | 36.7 ms | 9.1 ms | 341.0 t/s | **36.3 ms** | **9.2 ms** | **295.5 t/s** |
| `code` | 34.4 ms | 9.3 ms | 406.0 t/s | **33.9 ms** | **9.3 ms** | **371.8 t/s** |
| `file_edit` | 37.9 ms | 17.0 ms | 405.3 t/s | **41.5 ms** | **16.7 ms** | **397.1 t/s** |
| `json` | 34.4 ms | 9.3 ms | 479.1 t/s | **34.5 ms** | **9.2 ms** | **482.4 t/s** |
| `math` | 30.4 ms | 9.2 ms | 479.4 t/s | **30.7 ms** | **9.2 ms** | **482.5 t/s** |
| `prose` | 33.8 ms | 8.7 ms | 266.5 t/s | **32.9 ms** | **8.7 ms** | **267.1 t/s** |
| `reasoning` | 34.6 ms | 8.9 ms | 293.0 t/s | **34.1 ms** | **9.0 ms** | **283.3 t/s** |
| `summarization` | 39.6 ms | 9.3 ms† | 381.2 t/s | **37.0 ms** | **9.2 ms†** | **381.9 t/s** |
| **Weighted Combined** | **35 ms** | **9.9 ms** | **370.9 t/s** | **35 ms** | **9.9 ms** | **358.5 t/s** |

プロキシ経由の TTFT 増加は `0 ms`、DFlash2 投機更新ジッタ増加も `0.0 ms`（`80/80` 全実行でマルチトークン更新を維持）。

### Phase 3: `--concurrency`（同時実行 `c = 1 / 2 / 4 / 8`, 各 24 リクエスト）

| 同時実行数 (`c`) | ok/req | Full-KV Aggregate | Full-KV TTFT p50 | Full-KV Per-Req med | **PHOTON-Ω Aggregate** | **PHOTON-Ω TTFT p50** | **PHOTON-Ω Per-Req med** |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | 24/24 | 334.6 t/s | 34.0 ms | 370.3 t/s | **334.5 t/s** | **34.4 ms** | **375.6 t/s** |
| **2** | 24/24 | 488.0 t/s | 47.5 ms | 284.5 t/s | **493.8 t/s** | **47.9 ms** | **275.4 t/s** |
| **4** | 24/24 | 657.5 t/s | 54.7 ms | 197.4 t/s | **674.0 t/s** | **56.5 ms** | **203.3 t/s** |
| **8** | 24/24 | 791.5 t/s | 69.0 ms | 133.4 t/s | **807.3 t/s** | **69.0 ms** | **135.1 t/s** |

---

## 2. 「合言葉＋長文日本語会話」実測ベンチマーク

実測 JSON：[results_passphrase_chat.json](../benchmarks/results_passphrase_chat.json)（`T=0.0, seed=42`, `Qwen4-35B-A3B-Uncensored IQ8R TP=2`）

### Part A: OpenAI マルチターン `messages[]` 配列（現状の制約確認）

現在の `proxy.py` は単一の長い `user` メッセージ（`>= 4096 chars`）のみ圧縮対象とするため、1 ターンが短いマルチターン配列はバイパスされます。

| ケース | 実トークン (ターン数) | Full-KV (`:8187`) | **PHOTON-Ω (`:8080`)** | 備考 |
| :--- | ---: | :--- | :--- | :--- |
| `MT-1` 32K 冒頭・合言葉 | 30,838 (281 msgs) | PASS (`2.39 s`) | PASS (`2.25 s`, bypass) | 単発メッセージ < 4096 字のため素通り |
| `MT-2` 50K 途中40%・言い換え | 48,313 (439 msgs) | PASS (`3.53 s`) | PASS (`3.53 s`, bypass) | 素通り |
| `MT-3` 100K 冒頭・合言葉 | 96,845 (877 msgs) | `HTTP 400` (>65K) | **`HTTP 400`** (bypass) | マルチターン配列の一括圧縮は未対応 |

### Part B: 会話ログ一括プロンプト形式（50K〜541K）

| ケース | 実トークン | Full-KV (`:8187`) | **PHOTON-Ω (`:8080`)** | 圧縮比 (`orig → comp`) |
| :--- | ---: | :--- | :--- | ---: |
| `ST-1` 48K 冒頭 (0%)・合言葉 | 50,108 | PASS (`3.78 s`) | **PASS (`0.15 s`)** | `27.3×` (`50,108 → 1,838`) |
| `ST-2` 48K 中盤 (45%)・合言葉 | 50,133 | PASS (`3.65 s`) | **PASS (`0.12 s`)** | `42.2×` (`50,133 → 1,189`) |
| `ST-3` 48K 中盤 (45%)・言い換え | 50,108 | PASS (`3.66 s`) | **PASS (`0.14 s`)** | `32.9×` (`50,109 → 1,522`) |
| `ST-4` 48K 上書き変更 (5%旧→75%新) | 50,198 | PASS (`3.66 s`) | **PASS (`0.12 s`)** | `46.3×` (`50,198 → 1,084`) |
| `ST-5` 256K 中盤 (50%)・合言葉 | 269,709 | `HTTP 400` (>65K) | **PASS (`0.21 s`)** | `255.7×` (`269,709 → 1,055`) |
| `ST-6a` 512K 中盤 (60%)・合言葉 | 541,518 | `HTTP 400` (>65K) | **PASS (`0.31 s`)** | `513.3×` (`541,518 → 1,055`) |
| `ST-6b` 512K 中盤 (60%)・言い換え | 541,516 | `HTTP 400` (>65K) | **PASS (`0.35 s`)** | `296.7×` (`541,516 → 1,825`) |

---

## 3. `16K 〜 1M` 系統的スケーリング比較（1× R9700, GPU 1 完全アイドル）

実測 JSON：[results_vs_lux_qwen4.json](../benchmarks/results_vs_lux_qwen4.json)（他方 GPU `57 MiB` アイドル、30 層 GDN FP32 State = `60.0 MiB` 定数、Host KV RAM = `0.00 GB`）。

![PHOTON-Ω v0.3 vs Original Full-KV 16K〜1M 系統的性能スケーリング](../figures/photon_omega_16k_1m_scaling.png)

| 入力長（実トークン） | 方式 | OOM | 3-Needle NIAH | KV 常駐スロット（圧縮比） | Active KV (`i4r`) | Decode 速度 | TTFT |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| **16K** (16,001) | Original Full-KV | No | 3/3 | 16,024 (1.0×) | 88.0 MiB | 396.3 tok/s | 1.67 s |
| **16K** (16,001) | **PHOTON-Ω Cold** | No | **3/3** | **1,312 (12.2×)** | **7.2 MiB** | **434.6 tok/s** | **0.97 s** *(初回JIT含)* |
| **32K** (32,168) | Original Full-KV | No | 3/3 | 32,191 (1.0×) | 176.8 MiB | 303.6 tok/s | 3.20 s |
| **32K** (32,168) | **PHOTON-Ω Cold** | No | **3/3** | **1,316 (24.4×)** | **7.2 MiB** | **432.0 tok/s** | **0.13 s** |
| **64K** (64,229) | Original Full-KV | No | 3/3 | 64,252 (1.0×) | 352.9 MiB | 283.1 tok/s | 6.31 s |
| **64K** (64,229) | **PHOTON-Ω Cold** | No | **3/3** | **1,743 (36.9×)** | **9.6 MiB** | **527.4 tok/s** | **0.17 s** |
| **128K** (128,924) | Original Full-KV | No | 3/3 | 128,932 (1.0×) | 708.2 MiB | 291.7 tok/s | 12.97 s |
| **128K** (128,924) | **PHOTON-Ω Cold** | No | **3/3** | **1,747 (73.8×)** | **9.6 MiB** | **568.9 tok/s** | **0.21 s** |
| **256K** (258,152) | Original Full-KV | No | 3/3 | 258,156 (1.0×) | 1,418.1 MiB | 283.5 tok/s | 27.72 s |
| **256K** (258,152) | **PHOTON-Ω Cold** | No | **3/3** | **1,758 (146.8×)** | **9.7 MiB** | 148.8 tok/s | **0.47 s** |
| **512K** (515,603) | Original Full-KV | No | 3/3 | 515,612 (1.0×) | 2,832.3 MiB | 220.7 tok/s | 162.91 s |
| **512K** (515,603) | **PHOTON-Ω Cold** | No | **3/3** | **1,626 (317.1×)** | **8.9 MiB** | **392.3 tok/s** | **0.35 s** |
| **512K** (515,607) | **PHOTON-Ω Warm CR** | No | **3/3** | **1,628 (316.7×)** | **8.9 MiB** | **535.1 tok/s** | **0.21 s** |
| **1M** (1,033,598) | **PHOTON-Ω Cold** | No | **3/3** | **1,746 (592.0×)** | **9.6 MiB** | **335.8 tok/s** | **0.51 s** |
| **1M** (1,033,602) | **PHOTON-Ω Warm CR** | No | **3/3** | **1,748 (591.3×)** | **9.6 MiB** | **403.4 tok/s** | **0.24 s** |

---

## 4. 全 253 問 総合品質ベンチ（無検閲 `Qwen4-35B-A3B-Uncensored IQ8R TP=2`）

実測 JSON：[results_full_253_uncensored.json](../benchmarks/results_full_253_uncensored.json)（`T=0.0, top_k=1, seed=42`）。なお、短文 212 問（HumanEval / MBPP / GSM8K / 日本語成果物）はバイパス動作、長文 41 問が圧縮対象です。

![全 253 問品質・長文速度比較（無検閲 Qwen4-35B-A3B IQ8R TP=2）](../figures/photon_omega_253_quality.png)

| 試験（問数） | 内容 | Transformer (Full-KV) | **PHOTON-Ω v0.3** | TF 時間 | **PHOTON-Ω 時間** | 平均 KV 圧縮 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **HumanEval** (50) | 公式 `openai/openai_humaneval` | 49/50 | **48/50** | 9.8 s | 9.8 s | 1.0× *(bypass)* |
| **MBPP** (50) | 公式 `google-research-datasets/mbpp` | 45/50 | **45/50** | 9.0 s | 8.1 s | 1.0× *(bypass)* |
| **GSM8K** (100) | 公式 `openai/gsm8k` | 98/100 | **98/100** | 15.1 s | 14.7 s | 1.0× *(bypass)* |
| **日本語会話・成果物** (12) | 業務成果物＋ペネトレーション報告書（拒否 0%） | 11/12 | **11/12** | 41.5 s | 41.6 s | 1.0× *(bypass)* |
| **長文複数箇所取得** (12) | 24K〜128K 日英マルチニードル・2-Hop・極秘監査通達 | 12/12 | **12/12** | 70.6 s | **8.0 s (8.9×)** | **44.7×** |
| **長文要約** (12) | 24K〜96K 日英 6 領域アーカイブ要約 | 11/12 | **10/12** | 87.5 s | **18.4 s (4.8×)** | **45.4×** |
| **長文情報統合** (12) | 24K〜96K 改訂弁別＋分散事実統合 | 10/12 | **10/12** | 80.4 s | **7.9 s (10.2×)** | **50.5×** |
| **模擬業務引き継ぎメモ** (5) | 24K〜64K 日本語シフト・障害・監査引き継ぎ | 5/5 | **5/5** | 28.5 s | **9.6 s (3.0×)** | **37.1×** |
| **合計 (253 問)** | 長文 41 問合計：`267.0 s → 43.9 s (6.1×)` | **241/253 (95.3%)** | **239/253 (94.5%)** | 長文 267.0 s | **長文 43.9 s** | — |

- 無検閲 日本語 500K / 1M「極秘監査通達」（拒否率 0%）：500K Cold `0.84 s`（`340.9×`）/ Warm `0.58 s`、1M Cold `0.68 s`（`448.4×`）、全 `3/3 PASS`。

---

## 5. その他の検証ログ

- **2-GPU Cognitive (`Scout T=1 × Thinker Looped T=3` + 温度アニーリング)**（[results_cognitive_v02.json](../benchmarks/results_cognitive_v02.json), [results_jp_engram.json](../benchmarks/results_jp_engram.json)）：英語 Hard Suite `17/17`（v0.2.1）、日本語 Hard Suite `10/10`（v0.3, 500K Cold `2.68 s` / Warm `1.79 s`）、ライブ SSE 温度アニーリング `271.5 ms`、32K 全体厳密カウント（8 分割 Map-Reduce）`3.86 s PASS`。
- **1M 前処理マイクロベンチ**（[results_preprocess.json](../benchmarks/results_preprocess.json)）：`gpu_256`（VRAM `121.2 MiB`）1M Cold `356.3 ms`（v0.3: `~306 ms`）/ Warm `37.0 ms`、`cpu_256`（VRAM `0.0 MiB`）Cold `828.2 ms` / Warm `63.1 ms`（Hard 14 問 Recall `14/14`）。
- **FP8 Looped / DP=2**（[results_profiles.json](../benchmarks/results_profiles.json)）：FP8 Looped `T=3` 97K TTFT `14.88 s → 1.36 s`（`10.9×`）、DP=2 `4× 128K Cold` 合算 Decode `923.7 tok/s`、`2× 1M Cold` `2.66 s`。
- **純 Full-Attention 検証**（[pure_transformer/engine.py](../photon_r9700/pure_transformer/engine.py), `Qwen2.5-3B-Instruct` BF16 SDPA, 64K）：`B0` Baseline `13.72 s / 17/17`、`B1` 固定圧縮 `5.43 s / 3/17`、`B2` PHOTON v2 `1.77 s (7.75×) / 13/17`。

### 図の再生成

```bash
uv run --no-project --with matplotlib --with numpy python3 scripts/generate_figures.py
```
