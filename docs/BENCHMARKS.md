# photon-r9700 実測ベンチマーク詳細

1× / 2× AMD Radeon AI PRO R9700（`gfx1201`, 32 GiB × 2）上での **`PHOTON-R4D`（`v1.0.0` / `v1.1.0` ネイティブ KV 層 2-Tier Semigroup Attention プラグイン）** および **`PHOTON-Ω`（プロキシ層テキスト圧縮）** の全実測結果です（全実行 `NEW_BUS_ERR=0`）。

> **前提の明記**：Section **0A** はテキスト圧縮プロキシを一切通さず、Radiance 2.5 にネイティブプラグイン（`photon_r4d.so` + `qwen4exp_fp8.so`）を読み込んだ **推論エンジン直結（`:8187`）** の実測です。Section **0B** 以降はプロキシ層 `PHOTON-Ω` を含む比較であり、圧縮なしの生 GPU 実測（`:8187`）と圧縮込み実測（`:8080`）を分けて併記しています。

---

## 0A. `PHOTON-R4D`（ネイティブ KV 層 2-Tier Semigroup Attention）実測・アブレーション

実測 JSON：[results_photon_r4d_proof.json](../benchmarks/results_photon_r4d_proof.json) · [results_photon_r4d_speed.json](../benchmarks/results_photon_r4d_speed.json)

### 1. Gate 1 — GPU vs FP32 ホスト参照パリティ & AMDGPU ELF 検証（`test_photon_r4d`, `C=64`, `v1.1.0`）

- **結果（`v1.1.0`）**：**`24/24 ALL PASS`**
  - `gqa=8`（`Qwen4-35B-A3B`）：18 ケース（`bf16` / `i8` / 回転 `i4r`、`bs = 4, 16`、`seq_len = 256, 1024, 8192, 32768`、`q_len = 1, 8`、Hard Eviction `bg=0`・Pure Semigroup `unfold=0`・Cumulant off `cum=0`）
  - `gqa=6`（`Qwen3.8-Flash-Next`）：6 ケース（`bf16` / `i8` / 回転 `i4r`、`n_head=12, n_head_kv=2` TP=2 構成、`q_len = 1, 8`、`seq_len = 8192, 16384`）
- **最大誤差**：`photon_kv_update` = **`0.000000`**（ビット完全一致）、`photon_attn_decode` = **`0.000122`**（BF16 1 ULP 未満）
- **`v1.1.0` RDNA4 AMDGPU ELF リソース確認（全 7 カーネル `priv_spill = 0 B`、`NEW_BUS_ERR = 0`）**：
  - `photon_two_tier_attn_k<1/2>`：**`lds = 0 B`, `priv_spill = 0 B`, `vgprs = 78 / 114`**（バリアゼロ・ベクトル化レーン 8 ロード・1-step プリフェッチ・`exp2f()`）
  - `photon_kv_update_k`：**`lds = 0 B`, `priv_spill = 0 B`, `vgprs = 67`**（1-wave `uint4` ベクトル化）
  - `photon_aabb_score_k<1/4>`：`lds = 32 B`, `priv_spill = 0 B`, `vgprs = 48 / 83`（`r4d_lds_barrier()`）
  - `photon_topk_select_k`：`lds = 1040 B`, `priv_spill = 0 B`, `vgprs = 28`（`rk[16]` レジスタキャッシュ基数ソート）
  - `photon_split_merge_k`：`lds = 0 B`, `priv_spill = 0 B`, `vgprs = 26`（`exp2f()`）
- **`v1.3.0` Dual-ABI (`ABI 47` / `ABI 50`) ビルド・GQA-Folded 全 11 カーネル ELF 検証 & Chan 半群 CPU 単体検証**：
  - `photon_two_tier_gqa_k<8, 1/2>`（`Qwen4-35B` KV 帯域 8× 削減）：**`lds = 16,448 B`, `priv_spill = 0 B`, `vgprs = 69 / 110`**
  - `photon_two_tier_gqa_k<6, 1/2>`（`Qwen3.8-Flash-Next` KV 帯域 6× 削減）：**`lds = 12,336 B`, `priv_spill = 0 B`, `vgprs = 71 / 110`**
  - `photon_kv_update_k`（Chan / Welford オンライン分散）：**`lds = 0 B`, `priv_spill = 0 B`, `vgprs = 72`**（全 11 `gfx1201` カーネル `priv_spill = 0 B`）
  - `test_photon_r4d_host`（Radiance `v2.5.0` ABI 47 & `v2.9.0` ABI 50 両環境）：**`3/3 ALL PASS`**（Chan 半群 3 段マージ結合誤差 `assoc_err = 0.00003052`、`mu = 500, sigma = 0.02` 大オフセット分散復元 `var[0] = 0.000430`、`k_min` / `k_max` 誤差 `0.00000000`）

> 以下の Gate 3A〜3C のフルモデル実測値は `v1.0.0` ベースライン実測（`NEW_BUS_ERR=0`）です。

### 2. Gate 3A — 予算内（`<= 2048` tok）完全一致検証（`1× R9700`, `w4nl-i8trunk`, `i4r` KV, `T=0.0`）

`<= 2048` トークンでは `kv_photon` の更新のみ常時継続しデコード計算は Stock `libr4d` へ無劣化委譲するため、5 タスク（英語事実・日本語推論・Python コード・算数・JSON）すべてで **SHA-256 ビット完全一致（`5/5`）** を確認。

### 3. Gate 3B — 4 モード科学的アブレーション（24K〜48K、プロキシなし `:8187` 直結）

同一モデル（`Qwen4-35B-A3B w4nl-i8trunk-df2`, `i4r` KV, `C=64`, `n_sink=128`, `n_recent=512`）上で 5 モードを比較：

| モード | 設定 (`UNFOLD`, `BG`) | MV-NIAH 32K (4針) | 5-Hop 変数追跡 24K | 無キーワード大域要約 24K | 実マルチターン合言葉 32K | 大域アーカイブ 48K | **合計** | 24–32K Decode | 48K Prefill / Dec |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M0_stock`** | `PHOTON_KV=0` (Stock QSA) | 4/4 | 1/1 | 1/1 | 1/1 | 1/1 | **8/8** | `251.6–291.8 t/s` | `10,168` / `211.7` |
| **`M1_hard_evict`** | `UNFOLD=8, BG=0` (背景破棄) | 4/4 | **0/1** | 1/1 | 1/1 | 1/1 | **7/8** | `224.9–316.3 t/s` | `10,064` / `179.5` |
| **`M2_pure_semi`** | `UNFOLD=0, BG=1` (半群のみ) | 0/4 | 0/1 | **1/1** | **1/1** | **1/1** | **3/8** | `193.0–251.4 t/s` | `10,047` / `194.3` |
| **`M3_photon_u8`** | `UNFOLD=8, BG=1, CUM=1` | **4/4** | **1/1** | **1/1** | **1/1** | **1/1** | **8/8** | **`227.2–292.6 t/s`** | `10,049` / `129.0` |
| **`M3_photon_u22`** | `UNFOLD=22, BG=1, CUM=1` | **4/4** | **1/1** | **1/1** | **1/1** | **1/1** | **8/8** | **`215.4–220.3 t/s`** | `10,036` / `144.0` |

- **Tier 2 半群背景の実証**：同一の Tier 1 厳密トークン予算（`128 + 512 + 8×64 = 1,152` tok）で比較すると、`BG=0`（Hard Eviction）は 5-hop 変数追跡に失敗（`7/8`）する一方、`BG=1`（`M3_photon_u8`）は Tier 2 半群要約により **`8/8` 完全回復**。また展開ゼロの `M2_pure_semi` も 24K/48K の大域テーマ要約を正答し、半群統計 `[mu_k, var_k, v_bar]` が実 LLM 内部で機能していることを裏付けました。

### 4. Gate 3C — 10 項目速度・64K〜240K スケーリング・VRAM 会計 & TP=2 (`i8` KV)

- **VRAM 会計（`1× R9700`, `w4nl-i8trunk`, `i4r` KV）**：`kv_photon`（`block_size=64`, `50.00 KiB/page`）は全 10 層合計 **`800 B/tok`**（262K = **`200 MiB`**、プール全体 **`1.16 GiB` で `1,562,368` トークン = 262K × `6.0` セッション**を 1 枚に収容）。
- **`1× R9700` `M3_photon_u22` 10 項目（直結 `:8187`）**：
  - Prefill 8K / 32K / 64K / 128K：**`10,715.2 / 10,180.4 / 10,053.7 / 9,820.0 tok/s`**（TTFT `0.76 / 3.22 / 6.56 / 13.33 s`）
  - DFlash2 通常生成：**`232.1 tok/s`** / コード生成：**`398.7 tok/s`** / 140 行編集：**`462.9 tok/s`**
  - Post-8K / Post-128K 生成：**`156.2 / 106.2 tok/s`**（`tok/upd = 2.33 / 2.37`）
- **64K → 240K スケーリング（`1× R9700`, 160 tok 生成, `NEW_BUS_ERR=0`）**：

| 深度 | 実トークン | `M0_stock` Prefill / Dec / 針 | **`M3_photon_u22`** Prefill / Dec / 針 | `M3_photon_u8` Prefill / Dec / 針 |
|---|---:|---|---|---|
| **64K** | 64,835 | `9,831 t/s` / `174.0 t/s` / PASS | **`9,813 t/s` / `116.7 t/s` / PASS** (`7.97 s`) | `9,864 t/s` / `132.5 t/s` / PASS |
| **128K** | 129,597 | `9,786 t/s` / `158.0 t/s` / PASS | **`9,776 t/s` / `92.7 t/s` / PASS** (`13.09 s`) | `9,806 t/s` / `97.0 t/s` / FAIL |
| **240K** | 240,954 | `9,317 t/s` / `147.3 t/s` / PASS | **`9,314 t/s` / `78.2 t/s` / PASS** (`23.29 s`) | `9,298 t/s` / `70.0 t/s` / PASS |

- **TP=2 検証（`2× R9700`, `Uncensored IQ8R`, `i8` KV）**：両ランクで `kv_photon = 400.00 MiB/card`（`1,048,576` tok プール）、短文 **`244.1 tok/s`**、13K 針抽出 **`PASS`**（Prefill **`12,129.9 tok/s`** / Decode **`203.0 tok/s`**）、`NEW_BUS_ERR = 0`。

---

## 0B. `1× R9700` 同格量子化（`w4nl-i8trunk`）& `iq3w4` & `2× R9700 IQ8R` 全 10 項目実測（vs YASAKANI v0.7.2 PR `#72`）

`YASAKANI v0.7.2` PR `#72`（`1× R9700`, `qwen4-35b-a3b-max-quality-32gb-v2` = Q8 トランク + 4-bit MoE + RAM PLE + DFlash2, `18.96 GiB` VRAM）と同一の 10 項目を、`1× R9700`（GPU 1 完全アイドル `57 MiB`）上の同格量子化 **`w4nl-i8trunk-df2`**（INT8 トランク + 4-bit `w4nl` MoE + RAM PLE + DFlash2, `18.38 GiB` VRAM）、軽量構成 **`iq3w4-df2`**、および `2× R9700 TP=2` **`Uncensored IQ8R`** で実測しました（各項目 1 warmup + 3 runs 中央値、コールド乱数シャッフル入力、`T=0.0`, `gpu-headroom-mib: 1024`, `prefill-span: 2`, `draft-hybrid: on`, `draft-hybrid-match: 4`）。

実測 JSON：[results_vs_yasakani_1gpu_w4nl.json](../benchmarks/results_vs_yasakani_1gpu_w4nl.json) · [results_vs_yasakani_1gpu_iq3w4.json](../benchmarks/results_vs_yasakani_1gpu_iq3w4.json) · [results_vs_yasakani_2gpu_iq8r.json](../benchmarks/results_vs_yasakani_2gpu_iq8r.json)

| 項目 | YASAKANI v0.7.2<br>(`1× R9700`, `18.96 GiB`) | **生 1× R9700 `w4nl-i8trunk`**<br>(`18.38 GiB` 同格・圧縮なし) | **生 1× R9700 `iq3w4`**<br>(`i4r`・圧縮なし) | **PHOTON-Ω `1× R9700`**<br>(`w4nl` / `iq3w4` 圧縮込) | **生 2× R9700 `IQ8R`**<br>(TP=2・圧縮なし / PHOTON) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Prefill 8K** | `8,803 t/s` | **`10,563.6 t/s`** (`0.78 s`) | **`10,697.2 t/s`** (`0.77 s`) | **`0.19 s` / `0.17 s`** | **`14,056.4 t/s`** / `0.11 s` |
| **Prefill 32K** | `8,564 t/s` | **`10,245.1 t/s`** (`3.21 s`) | **`10,347.1 t/s`** (`3.18 s`) | **`0.18 s` / `0.13 s`** | **`13,728.6 t/s`** / `0.11 s` |
| **Prefill 64K** | `8,299 t/s` | **`9,989.5 t/s`** (`6.59 s`) | **`10,164.1 t/s`** (`6.48 s`) | **`0.16 s` / `0.14 s`** | _>65K_ / **`0.12 s`** |
| **Prefill 128K** | `7,873 t/s` | **`9,801.1 t/s`** (`13.37 s`) | **`9,960.5 t/s`** (`13.14 s`) | **`0.18 s` / `0.15 s`** | _>65K_ / **`0.14 s`** |
| **生成 (先読みなし `M=1`)** | `156.6 t/s` | `148.8 t/s` *(full i8 head)* | **`166.7 t/s`** (+6.4%) | — | — |
| **生成 (DFlash2 通常文)** | `228.1 t/s` | **`233.3 t/s`** (+2.3%) | **`230.4 t/s`** (+1.0%) | **`233.6` / `230.5 t/s`** | **`280.4 t/s`** / `280.4 t/s` |
| **8K 後の生成** | `148.7 t/s` | **`201.7 t/s`** (+35.6%) | **`218.5 t/s`** (+46.9%) | **`200.7` / `225.6 t/s`** | **`240.6 t/s`** / `234.0 t/s` |
| **128K 後の生成** | `140.5 t/s` | **`175.3 t/s`** (+24.8%) | **`197.0 t/s`** (+40.2%) | **`201.9` / `230.0 t/s`** | _>65K_ / **`223.8 t/s`** |
| **コード生成 (DFlash2)** | `298.2 t/s` | **`417.8 t/s`** (+40.1%) | **`433.1 t/s`** (+45.2%) | **`417.9` / `432.5 t/s`** | **`491.1 t/s`** / `490.9 t/s` |
| **140 行編集 (`draft-hybrid`)** | `547.2 t/s` | `527.1 t/s` *(`spec=15`: **`719.2 t/s`**)* | **`581.4 t/s`** (+6.3%) | `526.9` (`719.0`) / **`581.5 t/s`** | **`601.5 t/s`** / `601.0 t/s` |

- `gpu-headroom-mib: 1024` により `1× R9700` 上でも `gpu_256` プロキシとの VRAM 衝突が解消し、短文・コード・編集すべてで `:8187`（生）と `:8080`（プロキシ経由）の速度差は `0.0–0.6 tok/s`（誤差範囲）です。
- `w4nl-i8trunk` で `num-speculative-tokens: 15`（16 行 verify window）を指定すると 140 行編集は **`719.2 tok/s`（`12.84 tok/step`）** に達しますが、通常文生成は `139.5–157.9 tok/s` へ低下するため、デフォルト構成はバランス最良の `num-speculative-tokens: auto`（8 行 verify）を採用しています。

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

## 2. 「合言葉＋長文日本語会話」実測ベンチマーク（v0.3.1 マルチターン自動圧縮対応後：`10/10 PASS`）

実測 JSON：[results_passphrase_chat.json](../benchmarks/results_passphrase_chat.json)（`T=0.0, seed=42, max_tokens=256`, `Qwen4-35B-A3B-Uncensored IQ8R TP=2`）

### Part A: OpenAI マルチターン `messages[]` 配列（v0.3.1 で自動圧縮対応）

`v0.3.1` では `proxy.py` が非システム会話履歴の総文字数（`>= 12,000` 字）を検知して最終 `user` 発話をクエリに自動圧縮するようになったため、100K（877 メッセージ）超の本物のマルチターン会話も `0.18 s` で完走します。

| ケース | 実トークン (ターン数) | Full-KV (`:8187`) | **PHOTON-Ω v0.3.1 (`:8080`)** | 圧縮比 (`orig → comp`) |
| :--- | ---: | :--- | :--- | ---: |
| `MT-1` 32K 冒頭・合言葉 | 30,838 (281 msgs) | PASS (`2.50 s`) | **PASS (`0.14 s`)** | `17.2×` (`32,167 → 1,866`) |
| `MT-2` 50K 途中40%・言い換え | 48,313 (439 msgs) | PASS (`3.65 s`) | **PASS (`0.23 s`)** | `19.6×` (`50,509 → 2,583`) |
| `MT-3` 100K 冒頭・合言葉 | 96,845 (877 msgs) | `HTTP 400` (>65K) | **PASS (`0.18 s`)** | `60.3×` (`101,452 → 1,683`) |

### Part B: 会話ログ一括プロンプト形式（50K〜541K）

| ケース | 実トークン | Full-KV (`:8187`) | **PHOTON-Ω v0.3.1 (`:8080`)** | 圧縮比 (`orig → comp`) |
| :--- | ---: | :--- | :--- | ---: |
| `ST-1` 48K 冒頭 (0%)・合言葉 | 50,108 | PASS (`3.85 s`) | **PASS (`0.15 s`)** | `27.3×` (`50,108 → 1,838`) |
| `ST-2` 48K 中盤 (45%)・合言葉 | 50,133 | PASS (`3.79 s`) | **PASS (`0.12 s`)** | `42.2×` (`50,133 → 1,189`) |
| `ST-3` 48K 中盤 (45%)・言い換え | 50,108 | PASS (`3.80 s`) | **PASS (`0.13 s`)** | `32.9×` (`50,109 → 1,522`) |
| `ST-4` 48K 上書き変更 (5%旧→75%新) | 50,198 | PASS (`3.81 s`) | **PASS (`0.11 s`)** | `46.3×` (`50,198 → 1,084`) |
| `ST-5` 256K 中盤 (50%)・合言葉 | 269,709 | `HTTP 400` (>65K) | **PASS (`0.20 s`)** | `255.7×` (`269,709 → 1,055`) |
| `ST-6a` 512K 中盤 (60%)・合言葉 | 541,518 | `HTTP 400` (>65K) | **PASS (`0.29 s`)** | `513.3×` (`541,518 → 1,055`) |
| `ST-6b` 512K 中盤 (60%)・言い換え | 541,516 | `HTTP 400` (>65K) | **PASS (`0.33 s`)** | `296.7×` (`541,516 → 1,825`) |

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
