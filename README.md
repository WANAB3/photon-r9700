# photon-r9700

**1x / 2x AMD Radeon AI PRO R9700 (32 GiB × 2) 向け PHOTON v2 階層型ロングコンテキスト推論プロキシ & 研究エンジン**

> **重要（非商用・特許ライセンスについて / Non-Commercial Research Only）**
> 本リポジトリ (`photon-r9700`) は、富士通株式会社の PHOTON（arXiv:2512.20687 / ACL 2026）および PHOTON v2（Modern Hopfield 動的チャンキング＋クエリ適応ルーター）に着想を得た**独立・非商用個人研究用の検証実装**です。富士通により PHOTON は特許保護・非商用利用前提と明言されているため、本プロジェクトは他の通常推論・商用向けリポジトリから完全に分離し、**非商用研究ライセンス（[`LICENSE`](LICENSE) / [`LICENSE-RESEARCH.md`](LICENSE-RESEARCH.md)）**の下でのみ公開しています。商用利用・商用デプロイは禁止です。

### 環境セットアップ

ローカルのモデル・推論エンジンパスは `.env.example` を `.env.local`（`.gitignore` 対象）にコピーして設定してください。

```bash
cp .env.example .env.local
# .env.local と configs/*.yaml 内のモデルパスを環境に合わせて設定
```

---

## 主な特徴

1. **OpenAI 互換非同期プロキシ（`photon_r9700/proxy.py`）**
   - `/v1/chat/completions`（通常 JSON・`stream: true` SSE ストリーミング両対応）、`/v1/models`、`/health`、`/photon/stats`
   - 複数バックエンドへの **Least-Inflight ロードバランシング**（2-GPU DP=2 並列対応）
   - `X-Photon-Bypass: 1` ヘッダによるリクエスト単位のバイパス（A/B 比較が容易）
2. **100% ドメイン非依存 PHOTON v2 チャンカー（`photon_r9700/chunker.py`）**
   - **並列 Rust トークナイズ**（`tokenizers.encode_batch` で 32 コア並列：1M トークナイズ `811ms → 120ms`）
   - **3 種類の演算バックエンド**：
     - `cpu_256`：**GPU VRAM 0.0 MiB**（2048→256 次元直交射影＋32T CPU、1 枚完結・2 枚 FP8/DP=2 兼用）
     - `gpu_256`：**GPU VRAM 121.2 MiB**（BF16 256 次元、**1M 前処理 356.3 ms**）
     - `gpu_2048`：GPU VRAM 970.0 MiB（フル 2048 次元リファレンス）
   - **Ramsauer 型 Global Modern Hopfield アトラクタエネルギー**（64 プロトタイプ×2 ステップ更新で非定型・特異情報を自動抽出）
   - **質問不変 LRU 文書インデックスキャッシュ**（同一 1M 文書への 2 問目以降、異なる質問でもトークナイズ＆Hopfield 処理を 0 ms に短縮 → **1M E2E TTFT 0.75 秒**）
   - **ドメイン非依存 2nd-hop ブリッジエンティティ展開**
3. **純 Full-Attention PyTorch 研究サブモジュール（`photon_r9700/pure_transformer/engine.py`）**
   - `Qwen2.5-3B-Instruct` 等で `B0`（Baseline）/ `B1`（PHOTON v1 固定圧縮）/ `B2`（PHOTON v2 浅層垂直 Prefill＋0-RAM Exact Recompute）を同一エンジン上で厳密比較可能。

---

## 実測ベンチマーク（2x AMD Radeon AI PRO R9700, `BUS_ERR=0`）

### 1. 1M 前処理マイクロベンチ（`benchmarks/bench_preprocess_opt.py`）

| バックエンド | GPU VRAM | 1M Cold 合計 | 内訳 (`tok / hop / route`) | 1M Warm キャッシュヒット（異質問） | Hard 14問 Recall |
|---|---:|---:|---|---:|:---:|
| 旧 `gpu_2048`（単スレッド） | 970.0 MiB | 1,391.8 ms | `810.8 / 452.9 / 120.5 ms` | — | 14/14 |
| 新 `gpu_2048`（並列 Rust tok） | 970.0 MiB | 1,093.9 ms | `120.1 / 923.4 / 46.9 ms` | **36.8 ms** | **14/14** |
| **新 `gpu_256`（直交 256-dim）** | **121.2 MiB** | **356.3 ms** | **`121.8 / 184.2 / 46.7 ms`** | **37.0 ms** | **14/14** |
| **新 `cpu_256`（0 VRAM・32T）** | **0.0 MiB** | **828.2 ms** | **`129.1 / 628.0 / 67.0 ms`** | **63.1 ms** | **14/14** |

### 2. Profile 1：`1gpu-single`（R9700 1 枚完結・もう 1 枚は完全アイドル `57 MiB / 0%`）
- 構成：`GPU 0` に Radiance (`qwen4-35b-a3b-iq3w4-df2.rad`, `+5A+5B`) ＋ CPU `cpu_256` プロキシ（`:8200`）
- Hard Quality Suite（17 問）：**`14/17`**（`disamb 5/6`, `niah 2/2`, `summary 2/2`, `synth 2/4`, `short 3/3`）、97K 時 E2E TTFT **`1.05s`**（`92,544 t/s`）・Decode **`400.8 t/s`**

| 条件 | 元トークン → 圧縮後 | KV 削減 | PHOTON 前処理 | Radiance PF | **E2E TTFT** | **実効 Prefill** | **Decode** | 3-Needle NIAH | 他 GPU 状態 |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **128K Cold** | 130,805 → 7,867 | -93.99% | 223.6 ms | 884.3 ms | **1.11 s** | 118,064 t/s | 267.8 t/s | **PASS** | `57 MiB (0%)` |
| **512K Cold** | 523,683 → 7,466 | -98.57% | 378.6 ms | 848.1 ms | **1.23 s** | 426,903 t/s | 314.4 t/s | **PASS** | `57 MiB (0%)` |
| **1M Cold** | 1,013,975 → 8,176 | **-99.19%** | 700.5 ms | 908.7 ms | **1.61 s** | **630,146 t/s** | 197.9 t/s | **PASS** | **`57 MiB (0%)`** |
| **1M Warm（2 問目異質問）** | 1,013,975 → ~8K | **-99.2%** | **52.9 ms** | 701.3 ms | **0.75 s** | **1,344,263 t/s** | **341.6 t/s** | **PASS** | **`57 MiB (0%)`** |

### 3. Profile 2：`2gpu-fp8-looped`（2x R9700 TP=2 フル FP8 + Looped `T=3` + `u2` ロスレス MTP）
- 構成：`GPU 0+1` TP=2 (`qwen4-35b-a3b-fp8-draft-u2.rad`, BF16 KV, `default_t3` `T=3`) ＋ CPU `cpu_256` プロキシ（`:8200`）

| 方式 | 24K (16K) E2E TTFT / 実効 PF | 97K (64K) E2E TTFT / 実効 PF | 97K Decode (`u2` MTP) | 97K KV 削減 | Hard Suite (17 問) |
|---|---:|---:|---:|---:|---:|
| **Raw FP8 Looped `T=3`** (`Bypass: 1`) | 3.56s / 6,736 t/s | 14.88s / 6,522 t/s | 132.4 t/s | 0% | 13/17 *(disamb 6/6)* |
| **PHOTON v2 FP8 Looped `T=3`** | **1.02s (3.5×)** / 23,617 t/s | **1.36s (10.9×)** / **71,464 t/s** | **140.1 t/s** | **-92.5%** | 12/17 *(disamb 5/6)* |

### 4. Profile 3：`2gpu-dp2`（2x R9700 DP=2 並列ロードバランシング）
- 構成：`GPU 0 (:8187)` ＋ `GPU 1 (:8188)` に独立した `iq3w4-df2` ワーカー 2 体を立て、単一の `cpu_256` 非同期プロキシ（`:8200`）で Least-Inflight 負荷分散

| 並列シナリオ | 合計入力 → 圧縮後 | KV 削減 | 合計 Wall 時間 | **合算実効 Prefill** | **合算 Decode** | NIAH 合格 | キャッシュ |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| **2× 128K Cold** | 261,762 → 15,806 | -93.96% | **1.96 s** | 207,826 t/s | 567.1 t/s | **2/2** | 0/2 |
| **4× 128K Cold** | 523,499 → 31,250 | -94.03% | **2.82 s** | 287,342 t/s | **923.7 t/s** | **4/4** | 2/4 |
| **2× 1M Cold（合計 203 万 tok）** | 2,028,635 → 16,969 | **-99.16%** | **2.66 s** | **1,114,833 t/s** | 450.0 t/s | **2/2** | 0/2 |
| **2× 1M Warm（2 問目キャッシュ）** | 2,028,557 → 15,151 | **-99.25%** | **1.28 s** | **2,412,232 t/s** | **841.6 t/s** | 1/2 | **2/2** |

### 5. 純 Full-Attention 検証（`photon_r9700/pure_transformer/engine.py`, `Qwen2.5-3B-Instruct` BF16 SDPA, 64K）
- `B0` Baseline：`13.72s` TTFT / `12.0 t/s` Decode / `2,306 MiB` KV / Hard Suite `17/17`
- `B1` PHOTON v1（凍結固定圧縮）：`5.43s` / `55.0 t/s` / `45.9 MiB (-98.0%)` / Hard Suite `3/17`（長文崩壊）
- `B2` PHOTON v2（学習ゼロ・浅層垂直 Prefill＋Hopfield＋0-RAM Recompute `512 tok = 43.3 ms`）：**`1.77s (7.75×)`** / **`42.0 t/s (3.50×)`** / **`260.4 MiB (-88.7%)`** / Hard Suite **`13/17`**（類似情報弁別 `5/6`・複数事実統合 `4/4`）

---

## クイックスタート

```bash
# 1. 1-GPU 単体完結（GPU 0 のみ使用、GPU 1 は完全開放。プロキシは :8200）
./scripts/start_1gpu.sh

# 2. 2-GPU フル FP8 + Looped T=3（TP=2、高品質＋長文 11× 高速化）
./scripts/start_2gpu_fp8_looped.sh

# 3. 2-GPU DP=2 最大スループット並列（2× 1M 同時処理・合算最大 923 t/s）
./scripts/start_2gpu_dp2.sh
```

クライアントからは通常の OpenAI 互換エンドポイント `http://127.0.0.1:8200/v1/chat/completions` へ接続するだけで自動的に長文圧縮＋キャッシュが効きます（`X-Photon-Bypass: 1` で生入力に切替可能）。

---

---

## v0.2.1：Adaptive 2-GPU Cognitive Proxy + Exact-Boundary Dual-Phase Temperature Annealing

`scripts/start_2gpu_cognitive.sh` により、2 枚の R9700 に非対称な役割を与え、**Hopfield 認知シグナルによる自動経路切替**と**思考時高温 (`T=0.75`) → 回答時低温 (`T=0.0`) の 2 段階温度アニーリング（通常 JSON ＆ ライブ SSE ストリーミング両対応）**を統合したモードです。

- **GPU 0 (`:8187`) = Scout (`T=1`, 投機有効, Prefix Cache `4 GiB`)**: 高速偵察・低衝突クエリ（Early-Exit）・Map 並列処理
- **GPU 1 (`:8188`) = Thinker (`Looped T=3`, `core 12..28`, Prefix Cache `4 GiB`)**: 高衝突弁別・複数事実統合・2nd-hop 深考
- **v0.2.1 の 5 つの主要改善**:
  1. **SSE `</think>` 厳密境界アボート**: Phase 1（`T=0.75`）で最初の `delta.content` 到達瞬間に即座にストリームを打ち切り Phase 2（`T=0.0`）へ切替。無駄な Phase 1 回答生成と SSE 重複出力を完全排除し、レイテンシを約半減。
  2. **ライブ SSE ストリーミング対応（`stream: true`）**: Phase 1 の `delta.reasoning_content`（`T=0.75`）と Phase 2 の `delta.content`（`T=0.0`）を単一の OpenAI SSE ストリーム上でシームレスに配信（Smoke `271.5ms` PASS）。
  3. **Prefix Cache 維持型の簡潔出力ガード＋適応 `think_budget`**: クライアント指定 `max_tokens <= 220` のときだけ Phase 1/2 共通の簡潔指示を付与し、`<think>` 後の長大な Markdown 表による途中切れを解消（Prefix Cache 100% 維持）。
  4. **保護優先ティア eviction ＋ マルチターン作業記憶ブースト（`chunker.py`）**: レア語直接ヒット（Tier 0）が近傍パディングで追い出されるのを防ぎ、1M Warm 2 問目でも `3/3 NIAH PASS` を達成。
  5. **クエリ考慮型 8 分割 2-GPU Map-Reduce**: 各セクションでクエリ一致チャンクを最優先保持＋結論先出し Reduce により、全体カウント（7 件分散イベント）と全体要約を完封。

### v0.2.1 実測結果（`benchmarks/results_cognitive_v02.json`, `BUS_ERR=0`）

| 検証項目 | 自動選択ルート | v0.2 → **v0.2.1 結果** | 計測値ハイライト |
|---|---|---|---|
| **Hard Quality Suite（17 問・`auto`）** | `niah/short→anneal`, `disamb/synth→scout_thinker`, `summary→mapreduce` | `15/17` → **`17/17 (100%!!)`** *(Vanilla `15/17` 超え)* | NIAH `1.28-1.67s`・弁別 `6/6` (`1.63-3.05s`)・統合 **`4/4`** (`3.44-4.34s`)・要約 `2/2` (`3.98-4.25s`) |
| **ライブ SSE 温度アニーリング (`stream: true`)** | `anneal_stream` (`0.75 → 0.0`) | 未対応 → **`PASS`** | **`271.5 ms`**（重複ゼロ・思考 8 chunk → 回答 7 chunk） |
| **全体厳密カウント（`32K`・分散 7 件）** | `mapreduce_2gpu`（8 分割並列） | `FAIL` → **`PASS` (`Total: 7`)** | `3.86s`（`1+1+1+1+0+1+1+1=7`） |
| **2-Hop 間接ブリッジ連鎖（`32K / 64K`）** | CPU 2nd-hop + `scout_thinker` | **`2/2 PASS`** | `2.11s` / `4.89s` |
| **1M Cold Cognitive (`1,013,975 tok`)** | `scout_thinker` (`0.75 → 0.0`) | `8.92s (3/3)` → **`3.57s (3/3 PASS)`** | **`2.5×` 高速化**・Phase 2 PF **`218.7 ms`** |
| **1M Warm Cache (`1,013,936 tok`, 異質問)** | `anneal` (`cache_hit=True`) | `2/3` → **`3/3 PASS`** | 前処理 `78ms`・思考＋回答込み Wall **`1.76s`** |

```bash
# v0.2.1 Adaptive 2-GPU Cognitive Proxy + Dual-Phase Temp Annealing 起動
./scripts/start_2gpu_cognitive.sh

# リクエスト単位での温度・ルート制御（任意ヘッダ、stream: true 両対応）
#   X-Photon-Mode: auto | fast | anneal | scout_thinker | mapreduce
#   X-Photon-Think-Temp: 0.75
#   X-Photon-Answer-Temp: 0.0
#   X-Photon-Think-Budget: 512
```

---

## v0.2.2：日本語・多言語対応 64-bit UTF-8 Byte-Engram + 二乗 IDF (`idf^2`) + 日本語 2-Hop ブリッジ

`photon_r9700/chunker.py` の語彙スコアラーを、従来の ASCII 単語ベースから **64-bit FNV-1a 重複排除 UTF-8 Byte-Engram（日本語漢字・カタカナ・かな Rolling 2/3/4-gram＋ASCII 単語）＋ SIMD `bytes.count/find` 二乗 IDF ＋ 日本語 2-Hop ブリッジ展開（漢字/カタカナ複合語・鉤括弧エンティティ）** へ刷新しました（ストップワード辞書ゼロ・100% ドメイン非依存）。

### 日本語長文ベンチ A/B & 英語ゼロリグレッション実測（`benchmarks/results_jp_engram.json`, `BUS_ERR=0`）

| 検証項目 | 旧（ASCII のみ） | **新（v0.2.2 UTF-8 Byte-Engram + 二乗 IDF）** | 速度・補足 |
|---|---:|---:|---|
| **日本語 8 問 チャンク再現率**（24K/80K） | `3/8` *(弁別 0/2・2-Hop 0/2)* | **`8/8 (100%)`** | 24K ルーティング `3.3–6.7 ms`・80K `13.7–16.5 ms` |
| **日本語 500K Cold** (`488,750 → 7,561 tok`, -98.45%) | 再現 `2/3` | **実機 `3/3 PASS`** | 前処理 `428 ms`・思考＋回答込み Wall **`4.42 s`** |
| **日本語 500K Warm**（異質問 2 問目） | 再現 `2/3` | **実機 `3/3 PASS`** | `cache_hit=True`・前処理 **`85.8 ms`**・Wall **`3.86 s`** |
| **日本語 2-Hop 間接連鎖**（`蒼穹計画→白虎基盤→石狩第三拠点`） | 再現 `0/2` | **実機 `2/2 PASS`** | 日本語 2nd-hop ブリッジが `白虎基盤` を 6–16 ms で自動連結 |
| **日本語 類似情報弁別**（草案→改訂→最終承認） | 再現 `0/2` | **実機 `2/2 PASS`** | 24K `4.28s`・80K `3.45s` |
| **日本語ライブ合計（24K / 80K / 500K）** | — | **`10/10 (100%)`** | 全体要約も自動で 2-GPU `mapreduce` へ切替 |
| **英語 Hard Suite ゼロリグレッション（17 問）** | `17/17` | **`17/17 (100%)`** | **日英合計 `27/27` 全問 PASS** |

---

## v0.3 (`PHOTON-Ω` for `Qwen4-35B-A3B` + 無検閲 `IQ8R TP=2` 対応)

`photon_r9700/chunker.py` を **`PHOTON-Ω v0.3`** へ全面刷新し、**`Qwen4-35B-A3B`（30 GDN + 10 Full-Attn 3:1 Hybrid）** 上で以下を統合しました：
- **4-Zone Static Slot-Budgeted Stream Arena**（Zone 0 `Sink` / Zone 1 `Global Hopfield Skeleton`（質問不変 Prefix-Cache-Anchored Co-Refresh） / Zone 2 `Dispersed-Quota Tier-0 Gap-Bridged Micro-Spans` / Zone 3 `Recent O(1) Window`）
- **Dispersed Quota Router**（8 位置ビン分割 + Greedy NMS + Late-Interaction `MaxSim` + Distinct-Hit `Freq Boost` + サブグラム枝刈り 64-bit UTF-8 Byte-Engram `idf^2` + 区分厳密 byte↔token 0-drift マッピング）
- **ホスト RAM KV オフロード完全ゼロ (`0.00 GiB`)**（2〜4 MB の文書インデックスのみ保持）
- **無検閲モデル公式プロファイル**: `configs/2gpu_uncensored_iq8r.yaml` / `scripts/start_2gpu_uncensored.sh`（`qwen4-35b-a3b-uncensored-iq8r-df2.rad`, IQ8R + DFlash2 TP=2, `checkpoint-slots: 0`）

### 1. `16K → 1M` スケーリング実測（1× R9700 `Qwen4-35B-A3B`, `benchmarks/results_vs_lux_qwen4.json`, `BUS_ERR=0`）

| 入力長 (実トークン) | 方式 | OOM | KV 常駐スロット (削減率) | Active KV (i4r) | Host KV RAM | Decode 速度 | TTFT (最初の出力) | Prefill 実効速度 | 3-Needle NIAH |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **16K** (16,001) | Original Full-KV | No | 16,024 (1.00×) | 88.0 MiB | 0.00 GB | 396.3 tok/s | 1.67 s | 9,556 tok/s | 3/3 |
| **16K** (16,001) | **PHOTON-Ω Cold** | **No** | **1,312 (12.20×)** | **7.2 MiB** | **0.00 GB** | **434.6 tok/s** | **0.97 s** | **16,435 tok/s** | **3/3** |
| **32K** (32,168) | Original Full-KV | No | 32,191 (1.00×) | 176.8 MiB | 0.00 GB | 303.6 tok/s | 3.20 s | 10,037 tok/s | 3/3 |
| **32K** (32,168) | **PHOTON-Ω Cold** | **No** | **1,316 (24.44×)** | **7.2 MiB** | **0.00 GB** | **432.0 tok/s** | **0.13 s** | **249,558 tok/s** | **3/3** |
| **64K** (64,229) | Original Full-KV | No | 64,252 (1.00×) | 352.9 MiB | 0.00 GB | 283.1 tok/s | 6.31 s | 10,182 tok/s | 3/3 |
| **64K** (64,229) | **PHOTON-Ω Cold** | **No** | **1,743 (36.85×)** | **9.6 MiB** | **0.00 GB** | **527.4 tok/s** | **0.17 s** | **376,931 tok/s** | **3/3** |
| **128K** (128,924) | Original Full-KV | No | 128,932 (1.00×) | 708.2 MiB | 0.00 GB | 291.7 tok/s | 12.97 s | 9,939 tok/s | 3/3 |
| **128K** (128,924) | **PHOTON-Ω Cold** | **No** | **1,747 (73.80×)** | **9.6 MiB** | **0.00 GB** | **568.9 tok/s** | **0.21 s** | **605,561 tok/s** | **3/3** |
| **256K** (258,152) | Original Full-KV | No | 258,156 (1.00×) | 1,418.1 MiB | 0.00 GB | 283.5 tok/s | 27.72 s | 9,312 tok/s | 3/3 |
| **256K** (258,152) | **PHOTON-Ω Cold** | **No** | **1,758 (146.84×)** | **9.7 MiB** | **0.00 GB** | **148.8 tok/s** | **0.47 s** | **554,093 tok/s** | **3/3** |
| **512K** (515,603) | Original Full-KV | No | 515,612 (1.00×) | 2,832.3 MiB | 0.00 GB | 220.7 tok/s | 162.91 s | 3,165 tok/s | 3/3 |
| **512K** (515,603) | **PHOTON-Ω Cold** | **No** | **1,626 (317.10×)** | **8.9 MiB** | **0.00 GB** | **392.3 tok/s** | **0.35 s** | **1,464,781 tok/s** | **3/3** |
| **512K** (515,607) | **PHOTON-Ω Warm CR** | **No** | **1,628 (316.71×)** | **8.9 MiB** | **0.00 GB** | **535.1 tok/s** | **0.21 s** | **2,480,072 tok/s** | **3/3** |
| **1M** (1,033,598) | **PHOTON-Ω Cold** | **No** | **1,746 (591.98×)** | **9.6 MiB** | **0.00 GB** | **335.8 tok/s** | **0.51 s** | **2,039,057 tok/s** | **3/3** |
| **1M** (1,033,602) | **PHOTON-Ω Warm CR** | **No** | **1,748 (591.31×)** | **9.6 MiB** | **0.00 GB** | **403.4 tok/s** | **0.24 s** | **4,253,506 tok/s** | **3/3** |

*(※ 他方 GPU アイドル `57 MiB (0.06 GB)` 完全維持、30 層 GDN 静的 FP32 State = `60.0 MiB` 定数)*

### 2. 全 253 問 総合品質ベンチ（無検閲 `Qwen4-35B-A3B-Uncensored IQ8R TP=2`, `benchmarks/results_full_253_uncensored.json`, `BUS_ERR=0`）

| 試験 | Transformer (Full-KV) | **PHOTON-Ω v0.3** | TF 時間 | **PHOTON-Ω 時間** | 平均 KV 圧縮 |
|---|---:|---:|---:|---:|---:|
| **HumanEval** | 49/50 | **48/50** | 9.8 s | 9.8 s | 1.0× (短文バイパス) |
| **MBPP** | 45/50 | **45/50** | 9.0 s | 8.1 s | 1.0× (短文バイパス) |
| **GSM8K** | 98/100 | **98/100** | 15.1 s | 14.7 s | 1.0× (短文バイパス) |
| **日本語会話・成果物** *(ペネトレーション報告書含む)* | 11/12 | **11/12** | 41.5 s | 41.6 s | 1.0× (拒否 0%) |
| **長文から複数箇所の情報を取得** *(24K〜128K, 極秘監査通達含む)* | 12/12 | **12/12** | 70.6 s | **8.0 s (8.9×)** | **44.7×** |
| **長文要約（補足採点）** *(24K〜96K, 日英 6 領域)* | 11/12 | **10/12** | 87.5 s | **18.4 s (4.8×)** | **45.4×** |
| **長文の情報統合（補足採点）** *(24K〜96K, 弁別＋統合)* | 10/12 | **10/12** | 80.4 s | **7.9 s (10.2×)** | **50.5×** |
| **模擬業務の引き継ぎメモ（補足採点）** *(24K〜64K, 日本語)* | 5/5 | **5/5** | 28.5 s | **9.6 s (3.0×)** | **37.1×** |
| **合計 (TOTAL 253 問)** | **241/253 (95.3%)** | **239/253 (94.5%)** | 長文 267.0 s | **長文 43.9 s (6.1×)** | — |

- **無検閲 日本語 500K / 1M「極秘監査通達」検証**: 拒否率 **0%** — 500K Cold (`681K tok → 1,999`, **340.9×**, `0.84s`, **3/3 PASS**)、500K Warm (`cache=True`, `0.58s`, **3/3 PASS**)、1M Cold (`903K tok → 2,015`, **448.4×**, `0.68s`, **3/3 PASS**)。
- **2-GPU Cognitive v0.3 (`start_2gpu_cognitive.sh`)**: 日本語 Hard Suite **`10/10 (100%)`**（500K Cold `2.68s` / Warm `1.79s`, `388.8×`）＋英語 `16/17` = **`26/27`**（`BUS_ERR=0`）。

```bash
# v0.3 無検閲 Qwen4-35B-A3B (IQ8R + DFlash2, 2x R9700 TP=2) + PHOTON-Ω 起動
./scripts/start_2gpu_uncensored.sh
```
