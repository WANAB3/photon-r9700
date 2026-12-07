# photon-r9700

1× / 2× AMD Radeon AI PRO R9700（`gfx1201`, 32 GiB × 2）上の既存 LLM（`Qwen4-35B-A3B` 等）向けに、ベース重みを改変せずプロキシ層で超長文（16K〜1M）を高速圧縮・選別して推論エンジン（Radiance）へ渡す OpenAI 互換非同期プロキシ（内部エンジン名 `PHOTON-Ω v0.3`）です。

富士通の PHOTON 論文（`arXiv:2512.20687`）に着想を得た個人実験リポジトリで、**[Noncommercial No-Fee License 1.2](LICENSE)**（非商用・無償利用専用）の下で公開しています。

## ベンチマーク概要

2× AMD Radeon AI PRO R9700 · `Qwen4-35B-A3B`（1-GPU スケーリングおよび TP=2 無検閲 IQ8R+DFlash2、全実行 `BUS_ERR=0`）。

| 計測項目 | Original Full-KV | `photon-r9700` (`PHOTON-Ω v0.3`) | 備考 |
|---|---:|---:|---|
| 1-GPU 512K TTFT / Active KV (`1× R9700`) | `162.91 s` / `2,832 MiB` | **`0.35 s`** (Warm `0.21 s`) / **`8.9 MiB`** | `317×` 圧縮・Host KV RAM `0.00 GiB` |
| 1-GPU 1M TTFT / Decode (`1× R9700`) | — | **`0.51 s`** (Warm `0.24 s`) / **`336–403 tok/s`** | `592×` 圧縮・`9.6 MiB` KV・3/3 NIAH |
| BetterBench `--prefill` 60K / 1M TTFT (`TP=2`) | `3.08 s` / _skipped_ (>65K) | **`0.12 s`** / **`0.35 s`** | 生 GPU Prefill は `14.3–15.1K tok/s` のまま |
| BetterBench `--decode` Weighted (`TP=2`, 8cat) | `370.9 tok/s` (`p99 9.9 ms`) | **`358.5 tok/s`** (`p99 9.9 ms`, TTFT `35 ms`) | プロキシ遅延・ジッタ増加 `0 ms` |
| BetterBench `--concurrency` `c=8` (`TP=2`) | `791.5 tok/s` (`24/24`) | **`807.3 tok/s`** (`24/24`, TTFT `69 ms`) | エラー 0 |
| 全 253 問品質ベンチ（無検閲 `TP=2`, `T=0.0`） | `241/253 (95.3%)` | **`239/253 (94.5%)`** | 短文 212 問は bypass・長文 41 問は `6.1×` 高速 |
| 合言葉＋長文会話ログ 50K〜541K（単一プロンプト） | 50K `3.65–3.78 s` / 256K+ `400` | **`7/7 PASS`**（`0.12–0.35 s`, `27×–513×`） | 冒頭・中盤・言い換え・上書き対応 |

詳細な計測テーブル・グラフ・生 JSON・マルチターン検証・2-GPU 認知モードの結果は **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** を参照してください。

## 仕組みと制約

- **プロキシ層の高速テキスト圧縮**：並列 Rust トークナイズ → `gpu_256`（VRAM `121 MiB`）/ `cpu_256`（`0 MiB`）直交射影 Hopfield → 64-bit UTF-8 Byte-Engram（日本語・英語・コード対応）→ 4-Zone Arena（質問不変プレフィックスにより 2 問目以降は Radiance の Prefix-Cache がヒット）で ~1.1K–2.0K トークンに絞り込んでから GPU へ送ります。
- **GPU の生プレフィル自体は高速化しない**：モデル内部の Attention や KV 圧縮ではなく外付けプロキシ圧縮です。64K 以内の普段使いは生 Radiance（`14–15K tok/s`）で十分速く完全無劣化なため、本リポジトリは **100K〜1M 級のログ・資料・アーカイブを限られた VRAM に押し込む用途** 向けです。
- **苦手なタスク**：プロンプトの 99% 前後を削って関連箇所のみ残すため、小説全体のニュアンス読解やキーワードのないコードベース全体レビューなど完全網羅が必要なタスクでは生 Full-KV に劣ります。
- **既知の制約（マルチターン配列）**：現在の `proxy.py` は単一の長い `user` メッセージ（`>= 4096 chars`）のみ圧縮します。1 ターンが短い通常の OpenAI マルチターン `messages[]` 配列はバイパスされるため、`max_model_len` 超過時の自動履歴圧縮は未対応です。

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
# 1-GPU 単体完結（GPU 0 のみ使用、1M 対応）
./scripts/start_1gpu.sh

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
