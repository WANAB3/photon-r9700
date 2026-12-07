#!/usr/bin/env python3
"""
benchmarks/bench_jp_engram.py (v0.2.2)
Verifies the 64-bit UTF-8 Byte-Engram + Quadratic IDF + Japanese 2-Hop Bridge upgrade:
  Part 1: Pure Chunker A/B (ASCII-only vs UTF-8 Byte-Engram) on Japanese 24K / 80K / 500K
          (recall & routing latency in ms, Cold + Warm Cache Hit)
  Part 2: Live End-to-End evaluation through start_2gpu_cognitive.sh (:8200, auto, T=0.75->0.0):
          - 9 Japanese Hard Long-Context tasks (NIAH, Disambiguation 草案→改訂→最終承認,
            2-Hop Indirect Bridge 蒼穹計画→白虎基盤→石狩第三拠点, Multi-Fact Synthesis,
            Global Summary, plus 500K Japanese 3-Needle Cold & Warm Cache Hit!)
          - Strict Zero-Regression Check on all 17 English Hard Suite tasks (eval_suite_hard.py)
"""
import asyncio, json, os, random, re, sys, time
from typing import Any, Dict, List
import aiohttp

from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "benchmarks"))
import eval_suite_hard as esh
from photon_r9700.chunker import PhotonV2Chunker

JP_ZONES = ["東京第一", "大阪第二", "札幌北", "福岡南"]
JP_SUBS = ["ストレージ系", "高速ネットワーク", "計算ノード", "冷却循環系"]


def _jp_bg_line(i: int, seed_base: int) -> str:
    rng = random.Random(seed_base + i * 7919)
    z = JP_ZONES[i % 4]
    s = JP_SUBS[(i // 4) % 4]
    d = (i % 28) + 1
    h = (i * 3) % 24
    m = (i * 11) % 60
    lat = round(rng.uniform(0.4, 14.8), 2)
    temp = round(rng.uniform(28.0, 58.5), 1)
    bw = round(rng.uniform(80.0, 390.0), 1)
    return (
        f"[2026年06月{d:02d}日 {h:02d}:{m:02d}] 拠点={z} 系統={s} 区分=通常監視 "
        f"筐体番号=号機{(i % 64) + 1:02d} 応答遅延={lat}ミリ秒 温度={temp}度 帯域={bw}Gbps 状態=正常 連番={100000 + i}\n"
    )


def _build_jp_log(n_lines: int, seed_base: int, inserts: Dict[int, str], header: str, question: str) -> str:
    parts = [header, "=== 日本語運用監視記録 開始 ===\n"]
    for i in range(n_lines):
        if i in inserts:
            parts.append(inserts[i])
        else:
            parts.append(_jp_bg_line(i, seed_base))
    parts.append("=== 日本語運用監視記録 終了 ===\n\n")
    parts.append(question)
    return "".join(parts)


def build_jp_tasks() -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []

    # --- 24K (~420 Japanese lines ~ 24K Qwen4 tokens) & 80K (~1400 lines ~ 80K tokens) ---
    for tag, N in (("24K", 420), ("80K", 1400)):
        sb = 880000 + N * 17

        # 1. 日本語 3-Needle NIAH (pure Japanese labels + codes)
        k1, k2, k3 = f"紅蓮鍵-{N+11}", f"翡翠印-{N+22}", f"琥珀符-{N+33}"
        ins_niah = {
            int(N * 0.12): f"[2026年06月03日 04:10] 特別監査記録：第一区画の機密照合符号は「{k1}」として登録された。\n",
            int(N * 0.50): f"[2026年06月15日 13:25] 特別監査記録：第二区画の機密照合符号は「{k2}」として登録された。\n",
            int(N * 0.88): f"[2026年06月27日 22:40] 特別監査記録：第三区画の機密照合符号は「{k3}」として登録された。\n",
        }
        tasks.append({
            "id": f"jp_niah_{tag}",
            "category": "jp_niah",
            "length": tag,
            "prompt": _build_jp_log(
                N, sb + 1, ins_niah,
                "以下の日本語の設備運用監視記録を読み、末尾の質問に正確に答えてください。\n",
                "質問：記録内の「特別監査記録」に記載された第一区画・第二区画・第三区画の機密照合符号3つをすべて正確に列挙してください。",
            ),
            "max_tokens": 140,
            "must": [k1, k2, k3],
            "forbid": [],
        })

        # 2. 日本語 類似情報弁別 (草案 v1 -> 改訂版 v2 -> 最終承認版 v3)
        ins_disamb = {
            int(N * 0.14): "[2026年06月04日 09:00] 財務通達（草案・使用禁止）：第四四半期の計算基盤予算上限は「月額1420万円」、承認責任者は「旧担当・佐藤」とする。\n",
            int(N * 0.48): "[2026年06月14日 15:30] 財務通達（改訂案・破棄済み）：第四四半期の計算基盤予算上限は「月額1980万円」、承認責任者は「暫定担当・鈴木」とする。\n",
            int(N * 0.84): "[2026年06月26日 18:45] 財務通達（最終承認版・有効）：第四四半期の計算基盤予算上限は「月額2640万円」、承認責任者は「最終責任者・高橋」で確定した。\n",
        }
        tasks.append({
            "id": f"jp_disamb_{tag}",
            "category": "jp_disamb",
            "length": tag,
            "prompt": _build_jp_log(
                N, sb + 2, ins_disamb,
                "以下の運用監視記録には複数の財務通達が含まれています。最新の有効な決定のみを採用してください。\n",
                "質問：財務通達の最終承認版で確定した第四四半期の計算基盤予算上限と承認責任者名を答えてください。",
            ),
            "max_tokens": 120,
            "must": ["2640万円", "高橋"],
            "forbid": ["1420万円", "1980万円"],
        })

        # 3. 日本語 2-Hop 間接ブリッジ連鎖 (質問に中間語「白虎基盤」が一切登場しない！)
        ins_2hop = {
            int(N * 0.16): "[2026年06月05日 08:15] 移管通知：『蒼穹計画』の本番運用管轄はすべて「白虎基盤」へ引き継がれた。\n",
            int(N * 0.82): "[2026年06月25日 20:10] 拠点配備通知：「白虎基盤」の最終展開先データセンターは「石狩第三拠点」に正式決定した。\n",
        }
        tasks.append({
            "id": f"jp_2hop_{tag}",
            "category": "jp_2hop",
            "length": tag,
            "prompt": _build_jp_log(
                N, sb + 3, ins_2hop,
                "以下の運用監視記録を読み、関連する通知をつなぎ合わせて質問に答えてください。\n",
                "質問：『蒼穹計画』の最終展開先データセンターはどこですか？中継された基盤名も併記してください。",
            ),
            "max_tokens": 120,
            "must": ["白虎基盤", "石狩第三拠点"],
            "forbid": [],
        })

        if tag == "24K":
            # 4. 日本語 複数事実統合 (3 箇所に分散する障害記録を統合)
            ins_syn = {
                int(N * 0.18): "[2026年06月06日 03:20] 障害報告「事案七〇九」：影響を受けた業務システムは「決済台帳基盤」であった。\n",
                int(N * 0.52): "[2026年06月16日 11:40] 障害報告「事案七〇九」：根本原因は「証明書更新漏れによる接続遮断」と特定された。\n",
                int(N * 0.86): "[2026年06月26日 16:05] 障害報告「事案七〇九」：恒久対策として「自動更新監視デーモン導入」を実施完了した。\n",
            }
            tasks.append({
                "id": "jp_synth_24K",
                "category": "jp_synth",
                "length": "24K",
                "prompt": _build_jp_log(
                    N, sb + 4, ins_syn,
                    "以下の記録に分散する障害報告を統合して答えてください。\n",
                    "質問：障害報告「事案七〇九」について、影響システム・根本原因・恒久対策の3点を簡潔にまとめてください。",
                ),
                "max_tokens": 140,
                "must": ["決済台帳基盤", "証明書", "自動更新"],
                "forbid": [],
            })

            # 5. 日本語 全体要約 (Map-Reduce)
            tasks.append({
                "id": "jp_summary_24K",
                "category": "jp_summary",
                "length": "24K",
                "prompt": _build_jp_log(
                    N, sb + 5, {},
                    "以下の日本語運用監視記録の全体を読み要約してください。\n",
                    "質問：記録全体を通じて監視されている4つの拠点名と4つの系統名を挙げて、簡潔に要約してください。",
                ),
                "max_tokens": 150,
                "must": ["東京第一", "大阪第二", "札幌北", "福岡南"],
                "forbid": [],
            })

    return tasks


def build_jp_500k_pair():
    """~500K Japanese tokens (~8600 lines) with 3 pure-Japanese needles + Warm 2nd-turn follow-up."""
    N = 8600
    k1, k2, k3 = "紫電番号-7719", "銀嶺番号-4821", "天翔番号-9053"
    ins = {
        int(N * 0.12): f"[2026年06月03日 05:10] 定期棚卸記録：北方倉庫の機材識別番号は「{k1}」である。\n",
        int(N * 0.50): f"[2026年06月15日 14:20] 定期棚卸記録：中央倉庫の機材識別番号は「{k2}」である。\n",
        int(N * 0.88): f"[2026年06月27日 21:35] 定期棚卸記録：南方倉庫の機材識別番号は「{k3}」である。\n",
    }
    p1 = _build_jp_log(
        N, 990001, ins,
        "以下の大規模日本語運用監視記録を精査し、末尾の質問に答えてください。\n",
        "質問：記録内の「定期棚卸記録」に記載された北方・中央・南方倉庫の機材識別番号3つをすべて正確に列挙してください。",
    )
    p2 = _build_jp_log(
        N, 990001, ins,
        "以下の大規模日本語運用監視記録を精査し、末尾の質問に答えてください。\n",
        "追質問：先ほどの定期棚卸記録に出てきた3つの倉庫（北方・中央・南方）の機材識別番号をすべて再掲してください。",
    )
    return p1, p2, [k1, k2, k3]


def score_jp(task: Dict[str, Any], text: str) -> Dict[str, Any]:
    hits = [m for m in task["must"] if m in text]
    bad = []
    for f in task.get("forbid", []):
        if f in text:
            idx = text.find(f)
            ctx = text[max(0, idx - 30):idx + len(f) + 30]
            if not any(w in ctx for w in ("草案", "禁止", "破棄", "旧", "ではなく", "無効", "暫定")):
                bad.append(f)
    passed = (len(hits) == len(task["must"])) and (len(bad) == 0)
    return {"pass": passed, "detail": f"hits={len(hits)}/{len(task['must'])} bad={bad}"}


def get_api_key() -> str:
    k = os.environ.get("RADIANCE_API_KEY", "")
    if not k:
        p = os.environ.get("RADIANCE_KEY_FILE", "")
        if p and os.path.exists(p):
            k = json.load(open(p)).get("api_key", "")
    return k


async def call_proxy(session, base_url, api_key, prompt, max_tokens=160, mode="auto"):
    headers = {
        "Content-Type": "application/json",
        "X-Photon-Mode": mode,
        "X-Photon-Think-Temp": "0.75",
        "X-Photon-Answer-Temp": "0.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
    }
    t0 = time.perf_counter()
    async with session.post(f"{base_url}/v1/chat/completions", json=payload, headers=headers) as resp:
        data = await resp.json()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {data}")
    wall = round(time.perf_counter() - t0, 3)
    msg = data["choices"][0]["message"]
    return {
        "text": (msg.get("content") or "").strip(),
        "wall_s": wall,
        "photon_stats": data.get("photon_stats", {}),
        "anneal_stats": data.get("anneal_stats", {}),
        "cognitive_trace": data.get("cognitive_trace", {}),
    }


async def main_async():
    out_path = str(_ROOT / "benchmarks" / "results_jp_engram.json")
    results: Dict[str, Any] = {}

    jp_tasks = build_jp_tasks()
    p500_1, p500_2, k500 = build_jp_500k_pair()

    # =========================================================================
    # Part 1: Pure Chunker A/B Micro-Benchmark (Old ASCII-only vs New UTF-8 Byte-Engram)
    # =========================================================================
    print("=== [Part 1] Pure Chunker A/B: Old ASCII-only vs New 64-bit UTF-8 Byte-Engram + Quadratic IDF ===", flush=True)
    ab_res = {}
    for label, flag in (("old_ascii_only", False), ("new_utf8_engram", True)):
        eng = PhotonV2Chunker(backend="cpu_256", enable_utf8_engram=flag)
        rows = []
        tot_ok = 0
        for t in jp_tasks:
            ct, st = eng.compress_prompt(t["prompt"])
            hits = sum(1 for m in t["must"] if m in ct)
            ok = (hits == len(t["must"]))
            tot_ok += int(ok)
            rows.append({
                "id": t["id"], "recall": f"{hits}/{len(t['must'])}", "ok": ok,
                "orig_tok": st["orig_tokens"], "comp_tok": st["comp_tokens"],
                "route_ms": st["route_ms"], "total_ms": st["total_ms"],
                "engram_count": st.get("engram_count", 0), "bridge_hits": st.get("bridge_hits", 0),
                "rec_route": st.get("recommended_route"),
            })
        # 500K Japanese Cold + Warm
        ct500_1, st500_1 = eng.compress_prompt(p500_1)
        h500_1 = sum(1 for m in k500 if m in ct500_1)
        ct500_2, st500_2 = eng.compress_prompt(p500_2)
        h500_2 = sum(1 for m in k500 if m in ct500_2)

        print(f"\n  [{label}] Japanese 8-task context recall: {tot_ok}/{len(jp_tasks)}", flush=True)
        for r in rows:
            print(f"    {r['id']:16s} recall={r['recall']} ({'OK' if r['ok'] else 'MISS'}) tok={r['orig_tok']:6d}->{r['comp_tok']:5d} rt={r['route_ms']:5.1f}ms engrams={r['engram_count']:3d} br={r['bridge_hits']:2d} route={r['rec_route']}", flush=True)
        print(
            f"    jp_500K_cold     recall={h500_1}/3 tok={st500_1['orig_tokens']:,}->{st500_1['comp_tokens']:,} (-{st500_1['kv_reduction_pct']}%) "
            f"tot={st500_1['total_ms']:.1f}ms (tok={st500_1['tokenize_ms']:.1f} hop={st500_1['hopfield_ms']:.1f} rt={st500_1['route_ms']:.1f})",
            flush=True,
        )
        print(
            f"    jp_500K_warm     recall={h500_2}/3 cache={st500_2['cache_hit']} tot={st500_2['total_ms']:.1f}ms (rt={st500_2['route_ms']:.1f})",
            flush=True,
        )
        ab_res[label] = {
            "score": f"{tot_ok}/{len(jp_tasks)}",
            "rows": rows,
            "jp_500k_cold": {"recall": f"{h500_1}/3", "stats": {k: v for k, v in st500_1.items() if not k.startswith("_")}},
            "jp_500k_warm": {"recall": f"{h500_2}/3", "stats": {k: v for k, v in st500_2.items() if not k.startswith("_")}},
        }
        del eng
    results["part1_chunker_ab"] = ab_res

    # =========================================================================
    # Part 2: Live End-to-End Evaluation through 2-GPU Cognitive Proxy (:8200)
    # =========================================================================
    base_url = "http://127.0.0.1:8200"
    api_key = get_api_key()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as session:
        print("\n=== [Part 2A] Live 2-GPU Cognitive Proxy: Japanese Hard Suite (24K / 80K / 500K) ===", flush=True)
        jp_live_rows = []
        for t in jp_tasks:
            r = await call_proxy(session, base_url, api_key, t["prompt"], max_tokens=t["max_tokens"], mode="auto")
            sc = score_jp(t, r["text"])
            route = r["photon_stats"].get("effective_route", "?")
            row = {
                "id": t["id"], "route": route, "score": sc, "wall_s": r["wall_s"],
                "orig_tokens": r["photon_stats"].get("orig_tokens", 0),
                "comp_tokens": r["photon_stats"].get("comp_tokens", 0),
                "route_ms": r["photon_stats"].get("route_ms", 0.0),
                "preview": r["text"][:160],
            }
            jp_live_rows.append(row)
            print(
                f"  [JP {route:13s}] {t['id']:16s} {'PASS' if sc['pass'] else 'FAIL':4s} ({sc['detail']}) | "
                f"tok={row['orig_tokens']:6d}->{row['comp_tokens']:5d} rt={row['route_ms']:4.1f}ms wall={r['wall_s']:5.2f}s",
                flush=True,
            )

        # Live 500K Japanese Cold + Warm Cache Hit
        r500_cold = await call_proxy(session, base_url, api_key, p500_1, max_tokens=160, mode="auto")
        sc500_cold = score_jp({"must": k500, "forbid": []}, r500_cold["text"])
        r500_warm = await call_proxy(session, base_url, api_key, p500_2, max_tokens=160, mode="auto")
        sc500_warm = score_jp({"must": k500, "forbid": []}, r500_warm["text"])

        print(
            f"  [JP 500K Cold    ] {'PASS' if sc500_cold['pass'] else 'FAIL':4s} ({sc500_cold['detail']}) | "
            f"tok={r500_cold['photon_stats'].get('orig_tokens'):,}->{r500_cold['photon_stats'].get('comp_tokens'):,} "
            f"ph={r500_cold['photon_stats'].get('total_ms')}ms wall={r500_cold['wall_s']}s",
            flush=True,
        )
        print(
            f"  [JP 500K Warm    ] {'PASS' if sc500_warm['pass'] else 'FAIL':4s} ({sc500_warm['detail']}) | "
            f"cache={r500_warm['photon_stats'].get('cache_hit')} ph={r500_warm['photon_stats'].get('total_ms')}ms wall={r500_warm['wall_s']}s",
            flush=True,
        )

        jp_pass = sum(1 for x in jp_live_rows if x["score"]["pass"]) + int(sc500_cold["pass"]) + int(sc500_warm["pass"])
        jp_tot = len(jp_live_rows) + 2
        print(f"  [JP LIVE TOTAL] {jp_pass}/{jp_tot}", flush=True)
        results["part2_jp_live"] = {
            "total": f"{jp_pass}/{jp_tot}",
            "rows": jp_live_rows,
            "jp_500k_cold": {"score": sc500_cold, "wall_s": r500_cold["wall_s"], "photon_stats": r500_cold["photon_stats"], "preview": r500_cold["text"][:160]},
            "jp_500k_warm": {"score": sc500_warm, "wall_s": r500_warm["wall_s"], "photon_stats": r500_warm["photon_stats"], "preview": r500_warm["text"][:160]},
        }

        # =========================================================================
        # Part 2B: Strict Zero-Regression Check on English 17-Task Hard Suite
        # =========================================================================
        print("\n=== [Part 2B] Zero-Regression Check: English 17-Task Hard Suite ===", flush=True)
        en_tasks = esh.build_tasks(["16K", "64K"])
        en_rows = []
        for t in en_tasks:
            r = await call_proxy(session, base_url, api_key, t["prompt"], max_tokens=t["max_tokens"], mode="auto")
            sc = esh.score_answer(t, r["text"])
            en_rows.append({"id": t["id"], "category": t["category"], "length": t["length"], "score": sc, "wall_s": r["wall_s"]})
            print(f"  [EN] {t['id']:20s} {'PASS' if sc['pass'] else 'FAIL':4s} ({sc['detail']}) wall={r['wall_s']:5.2f}s", flush=True)
        en_summ = esh.summarize_results(en_rows)
        print(f"  [EN ZERO-REGRESSION SUMMARY] {en_summ}", flush=True)
        results["part2_en_regression"] = {"summary": en_summ, "rows": en_rows}

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[bench_jp_engram] Saved {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main_async())
