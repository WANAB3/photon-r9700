#!/usr/bin/env python3
"""
benchmarks/bench_cognitive_v02.py
Live verification & benchmark for photon-r9700 v0.2:
  - Smoke Test: Dual-Phase Temp Annealing (0.75 -> 0.0) & Prefix-Cache hit on Scout (:8187) & Thinker (:8188)
  - Exp A: 4 Temperature Regimes A/B (no_think_greedy, think_0.0->0.0, think_0.75->0.75, anneal_0.75->0.0)
           + 2-Hop Indirect Bridge Chain (single-pass v0.1 vs Scout->2ndHop->Thinker v0.2)
           + Exact Global Count (single-pass vs 2-GPU Map-Reduce)
  - Exp B: Full 17-Task Hard Quality Suite (eval_suite_hard.py 16K + 64K + short) under v0.2 auto mode
  - Exp C: 1M Token (1,013,975 tok) Cold & Warm Cognitive Run (3/3 NIAH)
"""
import asyncio, json, os, re, sys, time
from typing import Any, Dict, List
import aiohttp

from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "benchmarks"))
_orig_argv = sys.argv
sys.argv = [sys.argv[0]]
_extra = os.environ.get("BENCH_EXTRA_PYTHONPATH", "")
if _extra:
    sys.path.insert(0, _extra)
import bench_qwen4_1m as b1m
sys.argv = _orig_argv

import eval_suite_hard as esh


def get_api_key() -> str:
    k = os.environ.get("RADIANCE_API_KEY", "")
    if not k:
        p = os.environ.get("RADIANCE_KEY_FILE", "")
        if p and os.path.exists(p):
            k = json.load(open(p)).get("api_key", "")
    return k


def gpu_vram_mib() -> Dict[str, Dict[str, int]]:
    out = {}
    for c in ("card0", "card1"):
        u = int(open(f"/sys/class/drm/{c}/device/mem_info_vram_used").read().strip()) // (1024 * 1024)
        b = int(open(f"/sys/class/drm/{c}/device/gpu_busy_percent").read().strip())
        out[c] = {"vram_mib": u, "busy_pct": b}
    return out


async def call_proxy(
    session: aiohttp.ClientSession,
    base_url: str,
    api_key: str,
    prompt: str,
    max_tokens: int = 200,
    mode: str = "auto",
    think_temp: float = 0.75,
    answer_temp: float = 0.0,
    think_budget: int = 320,
    use_thinker: bool = False,
    bypass: bool = False,
    extra_body: Dict[str, Any] = None,
) -> Dict[str, Any]:
    headers = {
        "Content-Type": "application/json",
        "X-Photon-Mode": mode,
        "X-Photon-Think-Temp": str(think_temp),
        "X-Photon-Answer-Temp": str(answer_temp),
        **({"X-Photon-Think-Budget": str(think_budget)} if think_budget is not None else {}),
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if use_thinker:
        headers["X-Photon-Use-Thinker"] = "1"
    if bypass:
        headers["X-Photon-Bypass"] = "1"

    payload: Dict[str, Any] = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": answer_temp,
        "top_k": 1 if answer_temp == 0.0 else 40,
        "top_p": 1.0 if answer_temp == 0.0 else 0.95,
        "seed": 42,
        "reasoning_effort": "none" if mode == "fast" else "low",
    }
    if extra_body:
        payload.update(extra_body)

    t0 = time.perf_counter()
    async with session.post(f"{base_url}/v1/chat/completions", json=payload, headers=headers) as resp:
        data = await resp.json()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {data}")
    wall = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    return {
        "text": (msg.get("content") or "").strip(),
        "thought": (msg.get("reasoning_content") or "").strip(),
        "wall_s": round(wall, 3),
        "usage": data.get("usage", {}),
        "timings": data.get("timings", {}),
        "photon_stats": data.get("photon_stats", {}),
        "anneal_stats": data.get("anneal_stats", {}),
        "cognitive_trace": data.get("cognitive_trace", {}),
    }


def build_2hop_chain_task(n_lines: int, seed_base: int, tag: str) -> Dict[str, Any]:
    """
    Genuine 2-hop indirect bridge chain:
      - Question mentions ONLY 'Operation HELIOS-9'
      - Fact 1 (at 15%) links 'Operation HELIOS-9' -> intermediate unknown vault 'VLT-8842-KRYPTON'
      - Fact 2 (at 82%) links 'VLT-8842-KRYPTON' -> final secret cipher 'SOLARIS-9914-OMEGA'
    A single-pass retriever cannot know 'VLT-8842-KRYPTON' from the question alone!
    """
    vault = f"VLT-{8800 + (seed_base % 97)}-KRYPTON"
    cipher = f"SOLARIS-{9900 + (seed_base % 89)}-OMEGA"
    ins = {
        int(n_lines * 0.15): f"[2026-04-02T04:12:00Z] sub=ops sev=NOTICE Operation HELIOS-9 custody was migrated to remote storage identifier {vault}.\n",
        int(n_lines * 0.82): f"[2026-04-02T19:45:00Z] sub=sec sev=NOTICE Storage identifier {vault} verified active launch cipher {cipher}.\n",
    }
    p = esh._build_log(
        n_lines, seed_base, ins,
        "Read the operational telemetry archive below.\n",
        "Question: What is the final active launch cipher associated with Operation HELIOS-9? Output the exact cipher string and the intermediate storage identifier.",
    )
    return {"id": f"2hop_chain_{tag}", "prompt": p, "vault": vault, "cipher": cipher}


def build_global_count_task(n_lines: int, seed_base: int) -> Dict[str, Any]:
    """7 scattered distinct [THERMAL-TRIP] events across 0%->100% of the archive."""
    fracs = [0.08, 0.21, 0.36, 0.50, 0.65, 0.79, 0.93]
    ins = {}
    for idx, f in enumerate(fracs, 1):
        ins[int(n_lines * f)] = (
            f"[2026-05-01T{idx*3:02d}:15:00Z] sub=thermal sev=CRITICAL [THERMAL-TRIP] "
            f"Rack-T{idx:02d} triggered emergency coolant trip event #{idx}.\n"
        )
    p = esh._build_log(
        n_lines, seed_base, ins,
        "Read the entire operational telemetry archive from start to finish.\n",
        "Question: Count the exact total number of CRITICAL [THERMAL-TRIP] events across the entire archive above, and state the final integer.",
    )
    return {"id": "global_count_32K", "prompt": p, "expected_count": 7}


REASONING_PUZZLES = [
    {
        "id": "puzzle_mod_arith",
        "prompt": (
            "Find the smallest positive integer N such that:\n"
            "  N mod 5 = 3\n"
            "  N mod 7 = 4\n"
            "  N mod 9 = 2\n"
            "End your response with `FINAL: <integer>`."
        ),
        "answer": "158",
    },
    {
        "id": "puzzle_combinatorics",
        "prompt": (
            "A server rack has 6 slots numbered 1 to 6. We must place 3 identical GPU cards into slots such that "
            "no two GPU cards are in adjacent slots, AND slot 1 cannot remain empty? Wait — check carefully: "
            "if no two cards are adjacent, how many valid subsets of 3 slots out of {1,2,3,4,5,6} exist WITHOUT any extra restriction on slot 1? "
            "End your response with `FINAL: <integer>`."
        ),
        "answer": "4",
    },
    {
        "id": "puzzle_code_dp",
        "prompt": (
            "Write a Python function `min_coins(coins, amount)` returning the minimum number of coins needed to make `amount`, or `-1` if impossible. "
            "Output ONLY the Python code in a ```python block."
        ),
        "type": "code_dp",
    },
]


def score_puzzle(pz: Dict[str, Any], text: str) -> Dict[str, Any]:
    if pz.get("type") == "code_dp":
        m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
        code = m.group(1) if m else text
        ns = {}
        try:
            exec(code, ns)
            fn = ns["min_coins"]
            assert fn([1, 2, 5], 11) == 3
            assert fn([2], 3) == -1
            assert fn([1, 3, 4], 6) == 2  # greedy fails (4+1+1=3), DP succeeds (3+3=2)!
            assert fn([1], 0) == 0
            return {"pass": True, "detail": "DP tests PASS"}
        except Exception as e:
            return {"pass": False, "detail": f"err: {e}"}
    ans = pz["answer"]
    # Prefer FINAL: <num> if present
    m = re.search(r"FINAL\s*:\s*(\d+)", text)
    if m:
        ok = (m.group(1) == ans)
        return {"pass": ok, "detail": f"FINAL={m.group(1)} want={ans}"}
    ok = bool(re.search(rf"\b{re.escape(ans)}\b", text))
    return {"pass": ok, "detail": f"found={ok} want={ans}"}



async def test_sse_anneal_stream(session: aiohttp.ClientSession, base_url: str, api_key: str) -> Dict[str, Any]:
    headers = {
        "Content-Type": "application/json",
        "X-Photon-Mode": "anneal",
        "X-Photon-Think-Temp": "0.75",
        "X-Photon-Answer-Temp": "0.0",
        "X-Photon-Think-Budget": "192",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Compute 19 * 21 using difference of squares in one crisp sentence."}],
        "max_tokens": 96,
        "stream": True,
        "seed": 42,
    }
    t0 = time.perf_counter()
    rc_chunks, ct_chunks = [], []
    saw_done = False
    async with session.post(f"{base_url}/v1/chat/completions", json=payload, headers=headers) as resp:
        assert resp.status == 200, f"SSE status={resp.status}"
        async for raw_line in resp.content:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                saw_done = True
                break
            try:
                ev = json.loads(body)
                delta = (ev.get("choices") or [{}])[0].get("delta") or {}
                if delta.get("reasoning_content"):
                    rc_chunks.append(delta["reasoning_content"])
                if delta.get("content"):
                    ct_chunks.append(delta["content"])
            except Exception:
                pass
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    ct_text = "".join(ct_chunks).strip()
    return {
        "pass": (len(rc_chunks) > 0 and len(ct_chunks) > 0 and saw_done and "399" in ct_text),
        "wall_ms": dt_ms,
        "think_chunks": len(rc_chunks),
        "answer_chunks": len(ct_chunks),
        "saw_done": saw_done,
        "answer_preview": ct_text[:140],
    }


async def main_async():
    base_url = "http://127.0.0.1:8200"
    out_path = str(_ROOT / "benchmarks" / "results_cognitive_v02.json")
    api_key = get_api_key()
    results: Dict[str, Any] = {}

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as session:
        # ------------------------------------------------------------------
        # 0. Smoke Test: Dual-Phase Temp Annealing + Prefix-Cache Verification
        # ------------------------------------------------------------------
        print("=== [Smoke Test] Dual-Phase Annealing on Scout (:8187) & Thinker (:8188) ===", flush=True)
        smoke_prompt = "Explain in one sentence why 17 * 23 = 391."
        s_scout = await call_proxy(session, base_url, api_key, smoke_prompt, max_tokens=64, mode="anneal", think_temp=0.75, answer_temp=0.0, use_thinker=False)
        s_think = await call_proxy(session, base_url, api_key, smoke_prompt, max_tokens=64, mode="anneal", think_temp=0.75, answer_temp=0.0, use_thinker=True)
        print("  Scout  anneal_stats:", s_scout["anneal_stats"], "| ans:", repr(s_scout["text"][:100]), flush=True)
        print("  Thinker anneal_stats:", s_think["anneal_stats"], "| ans:", repr(s_think["text"][:100]), flush=True)
        sse_res = await test_sse_anneal_stream(session, base_url, api_key)
        print("  SSE Anneal Stream:", sse_res, flush=True)
        results["smoke_anneal"] = {"scout": s_scout["anneal_stats"], "thinker": s_think["anneal_stats"], "sse_stream": sse_res}

        # ------------------------------------------------------------------
        # Exp A1: 4 Temperature Regimes A/B on Hard Reasoning Puzzles (Thinker T=3)
        # ------------------------------------------------------------------
        print("\n=== [Exp A1] Dual-Phase Temp Annealing A/B (4 Regimes on Thinker T=3) ===", flush=True)
        regimes = [
            ("no_think_0.0", "fast", 0.0, 0.0),
            ("think_0.0->0.0", "anneal", 0.0, 0.0),
            ("think_0.75->0.75", "anneal", 0.75, 0.75),
            ("anneal_0.75->0.0", "anneal", 0.75, 0.0),
        ]
        exp_a1 = {}
        for rname, rmode, tt, at in regimes:
            rows = []
            for pz in REASONING_PUZZLES:
                r = await call_proxy(
                    session, base_url, api_key, pz["prompt"], max_tokens=512,
                    mode=rmode, think_temp=tt, answer_temp=at, think_budget=640, use_thinker=True,
                )
                sc = score_puzzle(pz, r["text"])
                rows.append({
                    "id": pz["id"], "score": sc, "wall_s": r["wall_s"],
                    "anneal_stats": r["anneal_stats"], "preview": r["text"][:140],
                })
            passed = sum(1 for x in rows if x["score"]["pass"])
            print(f"  [{rname:16s}] {passed}/{len(rows)} | details={[ (x['id'], x['score']['pass'], x['score']['detail']) for x in rows ]}", flush=True)
            exp_a1[rname] = {"score": f"{passed}/{len(rows)}", "rows": rows}
        results["exp_a1_temp_ab"] = exp_a1

        # ------------------------------------------------------------------
        # Exp A2: 2-Hop Indirect Bridge Chains (v0.1 Single-Pass vs v0.2 Scout->2ndHop->Thinker!)
        # ------------------------------------------------------------------
        print("\n=== [Exp A2] 2-Hop Indirect Bridge Chain (v0.1 Fast vs v0.2 Scout+2ndHop+Thinker) ===", flush=True)
        chain_tasks = [
            build_2hop_chain_task(480, 9101, "32K"),
            build_2hop_chain_task(1100, 9202, "64K"),
        ]
        exp_a2 = []
        for ct in chain_tasks:
            r_v1 = await call_proxy(session, base_url, api_key, ct["prompt"], max_tokens=120, mode="fast", answer_temp=0.0)
            ok_v1 = (ct["cipher"] in r_v1["text"])
            r_v2 = await call_proxy(session, base_url, api_key, ct["prompt"], max_tokens=160, mode="scout_thinker", think_temp=0.75, answer_temp=0.0, think_budget=256)
            ok_v2 = (ct["cipher"] in r_v2["text"])
            row = {
                "id": ct["id"],
                "vault": ct["vault"],
                "cipher": ct["cipher"],
                "v01_fast": {"pass": ok_v1, "wall_s": r_v1["wall_s"], "preview": r_v1["text"][:140]},
                "v02_scout_thinker": {
                    "pass": ok_v2, "wall_s": r_v2["wall_s"],
                    "cognitive_trace": r_v2["cognitive_trace"],
                    "anneal_stats": r_v2["anneal_stats"],
                    "preview": r_v2["text"][:140],
                },
            }
            exp_a2.append(row)
            tr = r_v2["cognitive_trace"]
            print(
                f"  {ct['id']:16s} | v0.1 Fast={'PASS' if ok_v1 else 'FAIL'} ({r_v1['wall_s']}s) | "
                f"v0.2 Scout->2ndHop->Thinker={'PASS' if ok_v2 else 'FAIL'} ({r_v2['wall_s']}s, 2ndHop={tr.get('second_hop_triggered')} cache={tr.get('second_hop_cache_hit')} {tr.get('second_hop_ms')}ms terms={tr.get('second_hop_terms')!r})",
                flush=True,
            )
        results["exp_a2_2hop_chains"] = exp_a2

        # ------------------------------------------------------------------
        # Exp A3: Exact Global Count (v0.1 Single-Pass vs v0.2 2-GPU Map-Reduce)
        # ------------------------------------------------------------------
        print("\n=== [Exp A3] Exact Global Anomaly Count (v0.1 Fast vs v0.2 2-GPU Map-Reduce) ===", flush=True)
        gc_task = build_global_count_task(480, 9303)
        rg_v1 = await call_proxy(session, base_url, api_key, gc_task["prompt"], max_tokens=100, mode="fast", answer_temp=0.0)
        rg_v2 = await call_proxy(session, base_url, api_key, gc_task["prompt"], max_tokens=256, mode="mapreduce", think_temp=0.75, answer_temp=0.0, think_budget=384)
        ok_g1 = bool(re.search(r"\b7\b", rg_v1["text"]))
        ok_g2 = bool(re.search(r"\b7\b", rg_v2["text"]))
        print(f"  global_count_32K (want=7) | v0.1 Fast={'PASS' if ok_g1 else 'FAIL'} ({rg_v1['wall_s']}s): {rg_v1['text'][:100]!r}", flush=True)
        print(f"  global_count_32K (want=7) | v0.2 MapReduce={'PASS' if ok_g2 else 'FAIL'} ({rg_v2['wall_s']}s, map={rg_v2['cognitive_trace'].get('map_wall_ms')}ms): {rg_v2['text'][:100]!r}", flush=True)
        results["exp_a3_global_count"] = {
            "expected": 7,
            "v01_fast": {"pass": ok_g1, "wall_s": rg_v1["wall_s"], "preview": rg_v1["text"][:160]},
            "v02_mapreduce": {"pass": ok_g2, "wall_s": rg_v2["wall_s"], "cognitive_trace": rg_v2["cognitive_trace"], "anneal_stats": rg_v2["anneal_stats"], "preview": rg_v2["text"][:160]},
        }

        # ------------------------------------------------------------------
        # Exp B: Full 17-Task Hard Quality Suite (eval_suite_hard.py) under v0.2 auto!
        # ------------------------------------------------------------------
        print("\n=== [Exp B] Full 17-Task Hard Quality Suite (v0.2 Cognitive Auto Mode) ===", flush=True)
        tasks = esh.build_tasks(["16K", "64K"])
        b_rows = []
        for t in tasks:
            r = await call_proxy(
                session, base_url, api_key, t["prompt"], max_tokens=t["max_tokens"],
                mode="auto", think_temp=0.75, answer_temp=0.0, think_budget=None,
            )
            sc = esh.score_answer(t, r["text"])
            route = r["photon_stats"].get("effective_route", "unknown")
            an = r["anneal_stats"]
            tr = r["cognitive_trace"]
            row = {
                "id": t["id"],
                "category": t["category"],
                "length": t["length"],
                "route": route,
                "score": sc,
                "wall_s": r["wall_s"],
                "orig_tokens": r["photon_stats"].get("orig_tokens", 0),
                "comp_tokens": r["photon_stats"].get("comp_tokens", 0),
                "anneal_stats": an,
                "cognitive_trace": tr,
                "answer_preview": r["text"][:180],
            }
            b_rows.append(row)
            print(
                f"  [v0.2 {route:13s}] {t['id']:20s} {'PASS' if sc['pass'] else 'FAIL':4s} ({sc['detail']}) | "
                f"wall={r['wall_s']:5.2f}s p1_pf={an.get('think_prompt_ms',0):5.1f}ms p2_pf={an.get('answer_prompt_ms',0):4.1f}ms "
                f"thk={an.get('think_tokens',0):3d}t ans={an.get('answer_tokens',0):3d}t",
                flush=True,
            )
        b_summ = esh.summarize_results(b_rows)
        print(f"  [v0.2 AUTO] SUMMARY: {b_summ}", flush=True)
        results["exp_b_hard_suite_v02"] = {"summary": b_summ, "rows": b_rows}

        # ------------------------------------------------------------------
        # Exp C: 1M Token (1,013,975 tok) Live Cognitive Run (Cold + Warm!)
        # ------------------------------------------------------------------
        print("\n=== [Exp C] 1M Token Live Cognitive Run (Cold + Warm Cache + Annealing) ===", flush=True)
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.environ.get("PHOTON_TOKENIZER", "/path/to/model/tokenizer.json"))
        tpe = len(tok.encode("".join(b1m.make_entry(i, {}) for i in range(100))).ids) / 100.0
        n_entries = int((1015046 - 180) / tpe)
        nmap = {int(n_entries * 0.12): "N1", int(n_entries * 0.50): "N2", int(n_entries * 0.88): "N3"}
        body = "".join(b1m.make_entry(i, nmap) for i in range(n_entries))
        p1m_1 = b1m.HEADER + body + b1m.SUFFIX
        p1m_2 = (
            b1m.HEADER + body
            + "=== LOG ARCHIVE END ===\n\nFollow-up Question: Confirm the exact [AUDIT-PASSKEY] codes for sector alpha, sector beta, and sector gamma.\n"
        )

        r1m_cold = await call_proxy(session, base_url, api_key, p1m_1, max_tokens=200, mode="scout_thinker", think_temp=0.75, answer_temp=0.0, think_budget=256)
        r1m_warm = await call_proxy(session, base_url, api_key, p1m_2, max_tokens=160, mode="anneal", think_temp=0.75, answer_temp=0.0, think_budget=192)
        h_cold = {k: (v[0] in r1m_cold["text"]) for k, v in b1m.NEEDLES.items()}
        h_warm = {k: (v[0] in r1m_warm["text"]) for k, v in b1m.NEEDLES.items()}
        print(
            f"  [1M Cold Scout+Thinker+Anneal] tok={r1m_cold['photon_stats'].get('orig_tokens'):,}->{r1m_cold['photon_stats'].get('comp_tokens'):,} "
            f"wall={r1m_cold['wall_s']}s p1_pf={r1m_cold['anneal_stats'].get('think_prompt_ms')}ms p2_pf={r1m_cold['anneal_stats'].get('answer_prompt_ms')}ms "
            f"NIAH={sum(h_cold.values())}/3 ({'PASS' if all(h_cold.values()) else 'FAIL'})",
            flush=True,
        )
        print(
            f"  [1M Warm Cache+Anneal]         cache={r1m_warm['photon_stats'].get('cache_hit')} ph={r1m_warm['photon_stats'].get('total_ms')}ms "
            f"wall={r1m_warm['wall_s']}s p1_pf={r1m_warm['anneal_stats'].get('think_prompt_ms')}ms p2_pf={r1m_warm['anneal_stats'].get('answer_prompt_ms')}ms "
            f"NIAH={sum(h_warm.values())}/3 ({'PASS' if all(h_warm.values()) else 'FAIL'})",
            flush=True,
        )
        results["exp_c_1m_cognitive"] = {
            "cold": {
                "wall_s": r1m_cold["wall_s"], "niah_pass": all(h_cold.values()), "niah_hits": h_cold,
                "photon_stats": r1m_cold["photon_stats"], "anneal_stats": r1m_cold["anneal_stats"],
                "cognitive_trace": r1m_cold["cognitive_trace"],
            },
            "warm": {
                "wall_s": r1m_warm["wall_s"], "niah_pass": all(h_warm.values()), "niah_hits": h_warm,
                "photon_stats": r1m_warm["photon_stats"], "anneal_stats": r1m_warm["anneal_stats"],
            },
            "gpu_snap": gpu_vram_mib(),
        }

        async with session.get(f"{base_url}/photon/stats") as resp:
            results["proxy_stats"] = await resp.json()

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[bench_cognitive_v02] Saved {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main_async())
