# photon-r9700

1× / 2× AMD Radeon AI PRO R9700（`gfx1201`, 32 GiB × 2）上の `Qwen4-35B-A3B` 向けに、最適化された Radiance 2.5 プロファイル（`prefill-span: 2`・`draft-hybrid: on`・`i4r` KV）と、プロキシ層での超長文（16K〜1M・単一長文およびマルチターン `messages[]` 両対応）高速圧縮エンジン（`PHOTON-Ω v0.3.1`）を組み合わせた OpenAI 互換非同期プロキシです。

富士通の PHOTON 論文（`arXiv:2512.20687`）に着想を得た個人実験リポジトリで、**[Noncommercial No-Fee License 1.2](LICENSE)**（非商用・無償利用専用）の下で公開しています。

## ベンチマーク概要

全実行 `BUS_ERR=0`（1× R9700 は GPU 1 完全アイドル `57 MiB`、Host KV RAM `0.00 GiB`）。

| 計測項目 | `1× R9700` 同格量子化<br>(`w4nl-i8trunk`, 18.38 GiB) | `1× R9700` 高速構成<br>(`iq3w4-df2`) | `2× R9700 TP=2`<br>(`Uncensored IQ8R`) | 備考 |
|---|---:|---:|---:|---|
| 生 Prefill 8K / 32K / 64K / 128K *(圧縮なし)* | **`10,564 / 10,245 / 9,990 / 9,801 t/s`** | **`10,697 / 10,347 / 10,164 / 9,961 t/s`** | **`14,056 / 13,729 t/s`** *(8K/32K)* | `prefill-span: 2`, `i4r`/`i8` KV |
| 先読みなし `M=1` / 通常 DFlash2 生成 | `148.8` / **`233.6 t/s`** | **`166.7`** / **`230.5 t/s`** | — / **`280.4 t/s`** *(BetterBench 358.5)* | プロキシ遅延 `+0.0 ms` |
| 8K / 128K 後の生成（生 / PHOTON-Ω） | **`201.7 / 175.3`** (P: **`200.7 / 201.9`**) | **`218.5 / 197.0`** (P: **`225.6 / 230.0`**) | **`240.6`** / P: **`223.8 t/s`** | 長文でも生成速度維持 |
| コード生成 / 140 行ファイル編集 (`draft-hybrid`) | **`417.9`** / **`527.1 t/s`** *(`spec=15`: **719.2**)* | **`433.1`** / **`581.5 t/s`** | **`491.1`** / **`601.5 t/s`** | DFlash2 + Prompt-Copy 無劣化併用 |
| PHOTON-Ω 圧縮込み TTFT (8K〜128K / 512K / 1M) | **`0.16–0.19 s`** *(8K–128K)* | **`0.13–0.17 s`** / **`0.35 s`** / **`0.51 s`** | **`0.11–0.14 s`** / **`0.29 s`** / **`0.35 s`** | 1M Warm Co-Refresh **`0.24 s`** |
| 全 253 問品質ベンチ（無検閲 `TP=2`, `T=0.0`） | — | — | **`239/253 (94.5%)`** *(生 95.3%)* | 短文 212 問は bypass・長文 41 問 `6.1×` 高速 |
| 合言葉＋長文日本語会話（マルチターン & 一括） | — | — | **`10/10 PASS`** *(31K–541K, `0.11–0.33 s`)* | `messages[]` 100K (877 msgs) も `0.18 s` PASS |

詳細な計測テーブル（YASAKANI v0.7.2 との同格比較・BetterBench フェーズ別・16K〜1M スケーリング・253 問・合言葉マルチターン・グラフ 3 枚・生 JSON）は **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** を参照してください。

## 仕組みと制約

- **無劣化 Radiance チューニング + 外付け高速圧縮の二段構え**：短文〜64K は `prefill-span: 2`（4096 チャンク）と `draft-hybrid: on`（DFlash2 + Prompt-Copy 無劣化ハイブリッド）により生 GPU 側で高速動作し、長文（単一プロンプト 4K 字超／マルチターン会話 12K 字超）では `PHOTON-Ω`（並列 Rust トークナイズ → ベクトル化 `gpu_256` Hopfield [121 MiB] → 64-bit UTF-8 Byte-Engram → 4-Zone Prefix-Cache Arena）が ~1.1K–2.0K トークンへ圧縮します。
- **GPU の生プレフィル自体はプロキシでは増速しない**：`PHOTON-Ω` による 128K–1M の `0.14–0.51 s` 応答はテキスト層圧縮込みの待ち時間短縮であり、GPU 本体の生 Prefill 速度は上表の通り `9.8–10.7K t/s`（1× R9700）/ `13.7–14.1K t/s`（2× R9700）です。
- **苦手なタスク**：プロンプトの 99% 前後を削って関連箇所のみ残すため、小説全体のニュアンス読解やキーワードのないコードベース全体レビューなど完全網羅が必要なタスクでは生 Full-KV に劣ります（ツール呼び出し・画像を含むマルチターン履歴は安全のため自動バイパスします）。

## セットアップ・起動

```bash
git clone https://github.com/WANAB3/photon-r9700.git
cd photon-r9700
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

cp .env.example .env.local
# .env.local と configs/*.yaml のモデル・推論エンジンパスを環境に合わせて設定
```

起動スクリプト（OpenAI 互換 `/v1/chat/completions`、JSON / SSE 両対応）：

```bash
# 1-GPU 高速 1M（iq3w4-df2、GPU 0 のみ使用）
./scripts/start_1gpu.sh

# 1-GPU 高品位（w4nl-i8trunk-df2: INT8 トランク + 4-bit MoE, 18.38 GiB VRAM）
./scripts/start_1gpu_maxquality.sh

# 2-GPU 無検閲 Qwen4-35B-A3B (IQ8R + DFlash2, TP=2)
PHOTON_HOST=0.0.0.0 PHOTON_PORT=8080 ./scripts/start_2gpu_uncensored.sh

# その他の構成
./scripts/start_2gpu_cognitive.sh    # Scout (T=1) x Thinker (Looped T=3) + 温度アニーリング
./scripts/start_2gpu_fp8_looped.sh   # 2-GPU フル FP8 + Looped T=3
./scripts/start_2gpu_dp2.sh          # 2-GPU DP=2 並列
```

任意リクエストヘッダ：`X-Photon-Bypass: 1`（圧縮バイパス）、`X-Photon-Arena-Mode: auto|compact|balanced`、`X-Photon-Mode: auto|fast|anneal|scout_thinker|mapreduce`。

## ライセンス

**[photon-r9700 (PHOTON-Ω) Noncommercial No-Fee License 1.2](LICENSE)**（非商用・無償利用専用）で公開しています。詳細は [LICENSE](LICENSE) · [LICENSE-RESEARCH.md](LICENSE-RESEARCH.md) · [CHANGELOG.md](CHANGELOG.md) · [SECURITY.md](SECURITY.md) を参照してください。
