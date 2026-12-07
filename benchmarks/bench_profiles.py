#!/usr/bin/env python3
"""
benchmarks/bench_profiles.py
Live end-to-end benchmark of photon-r9700 across 3 hardware profiles through proxy.py (:8200):
  - profile1_1gpu:        1x R9700 (GPU 0 only; verifies GPU 1 stays idle <100 MiB)
  - profile2_fp8_looped:  2x R9700 TP=2 Full FP8 + Looped T=3 + u2 MTP (Raw vs PHOTON v2)
  - profile3_dp2:         2x R9700 DP=2 Load-Balanced (2x & 4x concurrent 128K & 2x concurrent 1M!)
"""
import argparse, asyncio, json, os, sys, time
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


async def chat_async(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    api_key: str,
    content: str,
    max_tokens: int = 160,
    bypass: bool = False,
) -> Dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if bypass:
        headers["X-Photon-Bypass"] = "1"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "seed": 42,
        "reasoning_effort": "none",
    }
    t0 = time.perf_counter()
    async with session.post(f"{base_url}/v1/chat/completions", json=payload, headers=headers) as resp:
        data = await resp.json()
    wall = time.perf_counter() - t0
    msg = data["choices"][0]["message"].get("content", "") or ""
    return {
        "text": msg.strip(),
        "wall_s": wall,
        "usage": data.get("usage", {}),
        "timings": data.get("timings", {}),
        "photon_stats": data.get("photon_stats", {}),
    }


async def test_sse_stream(session: aiohttp.ClientSession, base_url: str, model: str, api_key: str) -> bool:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly: STREAM_OK"}],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": True,
        "reasoning_effort": "none",
    }
    chunks = []
    async with session.post(f"{base_url}/v1/chat/completions", json=payload, headers=headers) as resp:
        assert resp.status == 200
        async for line in resp.content:
            s = line.decode("utf-8", errors="ignore").strip()
            if s.startswith("data:") and "[DONE]" not in s:
                chunks.append(s)
    return len(chunks) >= 1


def build_1m_pair(toks_per_entry: float, target_tok: int, tag_offset: int = 0):
    n_entries = max(50, int((target_tok - 180) / toks_per_entry))
    # Optional slight entry shift so concurrent DP=2 requests are distinct documents
    needle_map = {
        int(n_entries * 0.12): "N1",
        int(n_entries * 0.50): "N2",
        int(n_entries * 0.88): "N3",
    }
    prefix_tag = f"[ARCHIVE-SHARD-{tag_offset}] " if tag_offset else ""
    body = "".join(b1m.make_entry(i + tag_offset * 100000, needle_map) if i not in needle_map else b1m.make_entry(i, needle_map) for i in range(n_entries))
    p1 = prefix_tag + b1m.HEADER + body + b1m.SUFFIX
    p2 = (
        prefix_tag + b1m.HEADER + body
        + "=== LOG ARCHIVE END ===\n\nFollow-up Question: Confirm the exact [AUDIT-PASSKEY] codes for sector alpha, sector beta, and sector gamma.\n"
    )
    return p1, p2


async def run_quality(session, base_url, model, api_key, label: str, bypass: bool = False) -> Dict[str, Any]:
    tasks = esh.build_tasks(["16K", "64K"])
    print(f"\n[{label}] Running {len(tasks)} Hard Quality tasks (bypass={bypass})...", flush=True)
    rows = []
    for t in tasks:
        resp = await chat_async(session, base_url, model, api_key, t["prompt"], max_tokens=t["max_tokens"], bypass=bypass)
        sc = esh.score_answer(t, resp["text"])
        tm = resp["timings"]
        ps = resp["photon_stats"]
        pf_ms = tm.get("prompt_ms", 0.0)
        dec_tps = tm.get("predicted_per_second", 0.0)
        ph_ms = ps.get("total_ms", 0.0)
        sent_tok = resp["usage"].get("prompt_tokens", 0)
        orig_tok = ps.get("orig_tokens", sent_tok) if (not bypass and not ps.get("bypass", True)) else sent_tok
        e2e_pf_s = (ph_ms + pf_ms) / 1000.0
        eff_pf = orig_tok / max(e2e_pf_s, 1e-6)
        row = {
            "id": t["id"],
            "category": t["category"],
            "length": t["length"],
            "score": sc,
            "orig_tokens": orig_tok,
            "sent_tokens": sent_tok,
            "photon_ms": round(ph_ms, 2),
            "radiance_pf_ms": round(pf_ms, 2),
            "e2e_pf_s": round(e2e_pf_s, 3),
            "eff_pf_tps": round(eff_pf, 1),
            "decode_tps": round(dec_tps, 2),
            "kv_reduction_pct": ps.get("kv_reduction_pct", 0.0) if not bypass else 0.0,
        }
        rows.append(row)
        print(
            f"  [{label}] {t['id']:20s} {'PASS' if sc['pass'] else 'FAIL':4s} ({sc['detail']}) | "
            f"tok={orig_tok:6d}->{sent_tok:5d} ph={ph_ms:5.1f}ms pf={pf_ms:6.1f}ms eff_pf={eff_pf:8.0f}t/s dec={dec_tps:5.1f}t/s",
            flush=True,
        )
    summ = esh.summarize_results(rows)
    avgs = {}
    for ln in ("16K", "64K", "short"):
        rs = [r for r in rows if r["length"] == ln]
        avgs[ln] = {
            "sent_tok": round(sum(r["sent_tokens"] for r in rs) / len(rs), 0),
            "e2e_pf_s": round(sum(r["e2e_pf_s"] for r in rs) / len(rs), 3),
            "eff_pf_tps": round(sum(r["eff_pf_tps"] for r in rs) / len(rs), 0),
            "decode_tps": round(sum(r["decode_tps"] for r in rs) / len(rs), 1),
        }
    print(f"  [{label}] SUMMARY: {summ} | avgs={avgs}", flush=True)
    return {"summary": summ, "averages": avgs, "rows": rows}


async def run_profile1(session, base_url, model, api_key) -> Dict[str, Any]:
    # Warmup + SSE streaming test
    sse_ok = await test_sse_stream(session, base_url, model, api_key)
    print(f"[Profile 1: 1-GPU Single-Card] SSE streaming check: {'PASS' if sse_ok else 'FAIL'}", flush=True)

    qual = await run_quality(session, base_url, model, api_key, "1GPU-PHOTON", bypass=False)

    # 128K -> 512K -> 1M Cold + 1M Warm Cache Hit
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.environ.get("PHOTON_TOKENIZER", "/path/to/model/tokenizer.json"))
    tpe = len(tok.encode("".join(b1m.make_entry(i, {}) for i in range(100))).ids) / 100.0

    sweep = []
    for tgt in (131072, 524288, 1015046):
        p1, p2 = build_1m_pair(tpe, tgt, tag_offset=0)
        r1 = await chat_async(session, base_url, model, api_key, p1, max_tokens=200)
        gpu_snap = gpu_vram_mib()
        hits1 = {k: (v[0] in r1["text"]) for k, v in b1m.NEEDLES.items()}
        ps1 = r1["photon_stats"]
        tm1 = r1["timings"]
        e2e1 = (ps1.get("total_ms", 0.0) + tm1.get("prompt_ms", 0.0)) / 1000.0

        row = {
            "target": tgt,
            "orig_tokens": ps1.get("orig_tokens", 0),
            "comp_tokens": r1["usage"].get("prompt_tokens", 0),
            "kv_reduction_pct": round((1.0 - r1["usage"].get("prompt_tokens", 0) / max(ps1.get("orig_tokens", 1), 1)) * 100.0, 2),
            "cold_photon_ms": ps1.get("total_ms", 0.0),
            "cold_radiance_pf_ms": round(tm1.get("prompt_ms", 0.0), 1),
            "cold_e2e_ttft_s": round(e2e1, 3),
            "cold_eff_pf_tps": round(ps1.get("orig_tokens", 0) / max(e2e1, 1e-6), 0),
            "cold_decode_tps": round(tm1.get("predicted_per_second", 0.0), 1),
            "cold_niah_pass": all(hits1.values()),
            "gpu_snap": gpu_snap,
        }

        if tgt == 1015046:
            # 2nd-turn Warm Cache Hit with DIFFERENT follow-up question!
            r2 = await chat_async(session, base_url, model, api_key, p2, max_tokens=160)
            hits2 = {k: (v[0] in r2["text"]) for k, v in b1m.NEEDLES.items()}
            ps2 = r2["photon_stats"]
            tm2 = r2["timings"]
            e2e2 = (ps2.get("total_ms", 0.0) + tm2.get("prompt_ms", 0.0)) / 1000.0
            row.update({
                "warm_cache_hit": ps2.get("cache_hit", False),
                "warm_photon_ms": ps2.get("total_ms", 0.0),
                "warm_radiance_pf_ms": round(tm2.get("prompt_ms", 0.0), 1),
                "warm_e2e_ttft_s": round(e2e2, 3),
                "warm_eff_pf_tps": round(ps2.get("orig_tokens", 0) / max(e2e2, 1e-6), 0),
                "warm_decode_tps": round(tm2.get("predicted_per_second", 0.0), 1),
                "warm_niah_pass": all(hits2.values()),
                "warm_preview": r2["text"][:180],
            })
        sweep.append(row)
        print(
            f"  [1GPU Sweep] {row['orig_tokens']:7,d}->{row['comp_tokens']:5,d} (-{row['kv_reduction_pct']:5.2f}%) "
            f"Cold TTFT={row['cold_e2e_ttft_s']:5.2f}s (ph={row['cold_photon_ms']:5.1f}ms pf={row['cold_radiance_pf_ms']:5.1f}ms) "
            f"EffPF={row['cold_eff_pf_tps']:8,.0f}t/s Dec={row['cold_decode_tps']:5.1f}t/s NIAH={'PASS' if row['cold_niah_pass'] else 'FAIL'} | "
            f"GPU0={gpu_snap['card0']['vram_mib']}MiB GPU1={gpu_snap['card1']['vram_mib']}MiB({gpu_snap['card1']['busy_pct']}%)",
            flush=True,
        )
        if "warm_e2e_ttft_s" in row:
            print(
                f"  [1GPU 1M WARM CACHE] hit={row['warm_cache_hit']} ph={row['warm_photon_ms']:.1f}ms pf={row['warm_radiance_pf_ms']:.1f}ms "
                f"E2E_TTFT={row['warm_e2e_ttft_s']:.2f}s EffPF={row['warm_eff_pf_tps']:,.0f}t/s Dec={row['warm_decode_tps']:.1f}t/s NIAH={'PASS' if row['warm_niah_pass'] else 'FAIL'}",
                flush=True,
            )

    async with session.get(f"{base_url}/photon/stats") as resp:
        pstats = await resp.json()
    return {"sse_ok": sse_ok, "quality": qual, "sweep_1m": sweep, "proxy_stats": pstats}


async def run_profile2(session, base_url, model, api_key) -> Dict[str, Any]:
    _ = await chat_async(session, base_url, model, api_key, "Say OK.", max_tokens=8, bypass=True)
    raw_q = await run_quality(session, base_url, model, api_key, "2GPU-FP8-LOOP-RAW", bypass=True)
    ph_q = await run_quality(session, base_url, model, api_key, "2GPU-FP8-LOOP-PHOTON", bypass=False)
    async with session.get(f"{base_url}/photon/stats") as resp:
        pstats = await resp.json()
    return {"raw": raw_q, "photon_v2": ph_q, "gpu_snap": gpu_vram_mib(), "proxy_stats": pstats}


async def run_profile3(session, base_url, model, api_key) -> Dict[str, Any]:
    # Warmup both workers
    await asyncio.gather(
        chat_async(session, base_url, model, api_key, "Say OK 1.", max_tokens=8),
        chat_async(session, base_url, model, api_key, "Say OK 2.", max_tokens=8),
    )
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.environ.get("PHOTON_TOKENIZER", "/path/to/model/tokenizer.json"))
    tpe = len(tok.encode("".join(b1m.make_entry(i, {}) for i in range(100))).ids) / 100.0

    batches = []
    # 1. 2x concurrent 128K, 4x concurrent 128K, 2x concurrent 1M Cold, 2x concurrent 1M Warm Cache!
    p128 = [build_1m_pair(tpe, 131072, tag_offset=i + 1)[0] for i in range(4)]
    p1m_pairs = [build_1m_pair(tpe, 1015046, tag_offset=i + 1) for i in range(2)]

    scenarios = [
        ("2x_128K_cold", p128[:2]),
        ("4x_128K_cold", p128[:4]),
        ("2x_1M_cold", [p1m_pairs[0][0], p1m_pairs[1][0]]),
        ("2x_1M_warm_cache", [p1m_pairs[0][1], p1m_pairs[1][1]]),
    ]
    for name, prompts in scenarios:
        t0 = time.perf_counter()
        resps = await asyncio.gather(*(chat_async(session, base_url, model, api_key, p, max_tokens=180) for p in prompts))
        wall = time.perf_counter() - t0
        gpu_snap = gpu_vram_mib()
        tot_orig = sum(r["photon_stats"].get("orig_tokens", 0) for r in resps)
        tot_comp = sum(r["usage"].get("prompt_tokens", 0) for r in resps)
        tot_gen = sum(r["usage"].get("completion_tokens", 0) for r in resps)
        agg_dec = sum(r["timings"].get("predicted_per_second", 0.0) for r in resps)
        # Effective aggregate E2E prefill throughput over total wall time minus average decode time
        max_e2e_pf_s = max((r["photon_stats"].get("total_ms", 0.0) + r["timings"].get("prompt_ms", 0.0)) / 1000.0 for r in resps)
        agg_eff_pf = tot_orig / max(max_e2e_pf_s, 1e-6)
        niah_ok = sum(1 for r in resps if all(v[0] in r["text"] for v in b1m.NEEDLES.values()))
        backends_used = [r["photon_stats"].get("upstream_backend", "") for r in resps]
        cache_hits = sum(1 for r in resps if r["photon_stats"].get("cache_hit", False))
        row = {
            "scenario": name,
            "concurrency": len(prompts),
            "total_orig_tokens": tot_orig,
            "total_comp_tokens": tot_comp,
            "kv_reduction_pct": round((1.0 - tot_comp / max(tot_orig, 1)) * 100.0, 2),
            "wall_s": round(wall, 3),
            "max_e2e_pf_s": round(max_e2e_pf_s, 3),
            "agg_eff_pf_tps": round(agg_eff_pf, 0),
            "agg_decode_tps": round(agg_dec, 1),
            "total_gen_tokens": tot_gen,
            "niah_pass": f"{niah_ok}/{len(prompts)}",
            "cache_hits": f"{cache_hits}/{len(prompts)}",
            "backends_used": backends_used,
            "gpu_snap": gpu_snap,
        }
        batches.append(row)
        print(
            f"  [2GPU-DP2 {name:16s}] tot_tok={tot_orig:9,d}->{tot_comp:6,d} (-{row['kv_reduction_pct']:5.2f}%) "
            f"wall={wall:5.2f}s agg_pf={agg_eff_pf:10,.0f}t/s agg_dec={agg_dec:6.1f}t/s "
            f"NIAH={row['niah_pass']} cache={row['cache_hits']} backends={set(backends_used)}",
            flush=True,
        )

    async with session.get(f"{base_url}/photon/stats") as resp:
        pstats = await resp.json()
    return {"batches": batches, "proxy_stats": pstats}


async def main_async():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True, choices=["profile1_1gpu", "profile2_fp8_looped", "profile3_dp2"])
    ap.add_argument("--base-url", default="http://127.0.0.1:8200")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--out", default=str(_ROOT / "benchmarks" / "results_profiles.json"))
    args = ap.parse_args()

    api_key = get_api_key()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as session:
        if args.profile == "profile1_1gpu":
            res = await run_profile1(session, args.base_url, args.model, api_key)
        elif args.profile == "profile2_fp8_looped":
            res = await run_profile2(session, args.base_url, args.model, api_key)
        else:
            res = await run_profile3(session, args.base_url, args.model, api_key)

    data = {}
    if os.path.exists(args.out):
        data = json.load(open(args.out))
    data[args.profile] = res
    with open(args.out, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"\n[bench_profiles] Saved {args.profile} into {args.out}", flush=True)


if __name__ == "__main__":
    asyncio.run(main_async())
