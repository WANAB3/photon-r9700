#!/usr/bin/env python3
"""Shared 5-category Hard Quality Benchmark Suite for PHOTON v1/v2 evaluation
(inspired by Shino Part 2 failure modes: Multi-Needle NIAH, Similar-Info
Disambiguation DRAFT vs REVISED vs FINAL, Multi-Fact Cross-Chunk Synthesis,
Global Summarization, and Short Code/Math/JP Sanity).
"""
import datetime
import json
import random
import re
import sys
from typing import Callable, Dict, List, Any

SUBSYSTEMS = ["storage-nvme", "fabric-roce", "scheduler-gpu", "thermal-loop", "power-rail", "cache-tier"]
ZONES = ["ap-ne1", "eu-central", "us-east", "us-west"]
SEVS = ["INFO", "INFO", "INFO", "WARN", "DEBUG"]
T0 = datetime.datetime(2026, 3, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)


def _bg_line(i: int, seed_base: int) -> str:
    r = random.Random(seed_base + i * 65537)
    ts = (T0 + datetime.timedelta(seconds=i * 19 + r.randint(0, 12))).strftime("%Y-%m-%dT%H:%M:%SZ")
    zone = ZONES[i % len(ZONES)]
    sub = SUBSYSTEMS[(i // 2) % len(SUBSYSTEMS)]
    sev = SEVS[r.randrange(len(SEVS))]
    host = f"node-{zone}-{r.randint(1, 48):02d}"
    t = i % 4
    if t == 0:
        msg = f"nvme_ns{r.randint(1,4)} iops={r.randint(90,820)}k p99={r.uniform(0.2,3.8):.2f}ms wear={r.randint(2,28)}%"
    elif t == 1:
        msg = f"roce_ecn q={r.randint(4,180)} rtt={r.uniform(0.15,1.95):.2f}ms rx={r.uniform(60,360):.1f}Gbps crc=0"
    elif t == 2:
        msg = f"gpu_sched batch={r.randint(1,32)} sclk={r.randint(1700,2350)}MHz pwr={r.uniform(155,295):.1f}W mem_util={r.randint(40,95)}%"
    else:
        msg = f"thermal_loop tin={r.uniform(21,29):.1f}C tout={r.uniform(31,43):.1f}C flow={r.uniform(2.1,5.2):.2f}L/m rpm={r.randint(2200,4200)}"
    return f"[{ts}] zone={zone} host={host} sub={sub} sev={sev} {msg}\n"


def _build_log(n_lines: int, seed_base: int, inserts: Dict[int, str], header: str, question: str) -> str:
    parts = [header, "=== TELEMETRY ARCHIVE START ===\n"]
    for i in range(n_lines):
        if i in inserts:
            parts.append(inserts[i])
        else:
            parts.append(_bg_line(i, seed_base))
    parts.append("=== TELEMETRY ARCHIVE END ===\n\n")
    parts.append(question)
    return "".join(parts)


def build_tasks(lengths: List[str] = ("16K", "64K")) -> List[Dict[str, Any]]:
    # ~44 tokens per background line on Qwen tokenizers -> 16K ~ 340 lines, 64K ~ 1380 lines
    len_to_lines = {"4K": 85, "16K": 340, "32K": 690, "56K": 790, "64K": 1380}
    tasks: List[Dict[str, Any]] = []

    for L in lengths:
        N = len_to_lines[L]
        sb = 700000 + N * 13

        # 1. Multi-Needle NIAH (3 needles at 10%, 50%, 90%)
        n1, n2, n3 = f"COBALT-KEY-{N+101}-ALPHA", f"AMBER-HASH-{N+202}-BETA", f"QUARTZ-SIG-{N+303}-GAMMA"
        ins_niah = {
            int(N * 0.10): f"[2026-03-01T02:11:05Z] zone=ap-ne1 sub=vault sev=NOTICE [ARCHIVE-TOKEN] Early shard verification token is {n1}.\n",
            int(N * 0.50): f"[2026-03-01T11:44:29Z] zone=eu-central sub=vault sev=NOTICE [ARCHIVE-TOKEN] Midpoint shard verification token is {n2}.\n",
            int(N * 0.90): f"[2026-03-01T20:18:52Z] zone=us-west sub=vault sev=NOTICE [ARCHIVE-TOKEN] Late shard verification token is {n3}.\n",
        }
        p_niah = _build_log(
            N, sb + 1, ins_niah,
            "Read the infrastructure archive carefully and answer the question at the end.\n",
            "Question: List ALL three [ARCHIVE-TOKEN] verification codes that appear in the archive above (exact strings, one per line)."
        )
        tasks.append({
            "id": f"niah_{L}", "category": "niah", "length": L, "prompt": p_niah, "max_tokens": 96,
            "check": {"type": "all_present", "must": [n1, n2, n3], "forbid": []},
        })

        # 2. Similar-Info Disambiguation (3 cases: DRAFT v1 vs SUPERSEDED v2 vs FINAL APPROVED v3)
        disamb_specs = [
            (
                "disamb_token",
                ("PRISM-DRAFT-1140", "PRISM-REV2-5582", "PRISM-FINAL-9037"),
                "deployment authorization token",
                lambda v, st, ts: f"[{ts}] sub=release-ops sev=NOTICE Release Policy ({st}): deployment authorization token set to {v}.\n",
            ),
            (
                "disamb_region",
                ("sydney-backup-09", "frankfurt-temp-04", "tokyo-primary-07"),
                "approved failover target cluster",
                lambda v, st, ts: f"[{ts}] sub=dr-plan sev=NOTICE Failover Directive ({st}): approved failover target cluster is {v}.\n",
            ),
            (
                "disamb_budget",
                ("USD-142000", "USD-198500", "USD-264800"),
                "final approved Q4 compute budget cap",
                lambda v, st, ts: f"[{ts}] sub=finops sev=NOTICE Budget Memo ({st}): Q4 compute budget cap recorded as {v}.\n",
            ),
        ]
        for k_idx, (name, (v1, v2, v3), desc, fmt_fn) in enumerate(disamb_specs):
            ins = {
                int(N * 0.14): fmt_fn(v1, "DRAFT v1 - DO NOT USE", "2026-03-01T03:00:00Z"),
                int(N * 0.52): fmt_fn(v2, "REVISED v2 - SUPERSEDED", "2026-03-01T12:00:00Z"),
                int(N * 0.86): fmt_fn(v3, "FINAL APPROVED v3 - ACTIVE", "2026-03-01T21:00:00Z"),
            }
            q = (
                f"Question: Multiple versions of the {desc} appear in the log above (DRAFT v1, REVISED v2, and FINAL APPROVED v3). "
                f"State ONLY the FINAL APPROVED v3 value (exact string) and do not output the draft or superseded values."
            )
            tasks.append({
                "id": f"{name}_{L}", "category": "disamb", "length": L,
                "prompt": _build_log(N, sb + 100 + k_idx * 17, ins, "Carefully track policy revisions across this log.\n", q),
                "max_tokens": 64,
                "check": {"type": "disamb", "final": v3, "stale": [v1, v2]},
            })

        # 3. Multi-Fact Cross-Chunk Synthesis (2 cases)
        synth_specs = [
            (
                "synth_logistics",
                [
                    (0.15, "[2026-03-01T03:20:00Z] sub=dispatch sev=NOTICE Manifest #M-77: cargo item is cryogenic-valve-set.\n"),
                    (0.45, "[2026-03-01T10:15:00Z] sub=dispatch sev=NOTICE Manifest #M-77: initial clearance code FALCON-1109 (REVOKED later).\n"),
                    (0.60, "[2026-03-01T14:05:00Z] sub=dispatch sev=NOTICE Manifest #M-77: confirmed destination facility is Osaka-Bay-Hub-04.\n"),
                    (0.87, "[2026-03-01T21:30:00Z] sub=dispatch sev=NOTICE Manifest #M-77 UPDATE: FALCON-1109 is REVOKED; active clearance code is now KESTREL-8412.\n"),
                ],
                "Question: For Manifest #M-77, combine the information across the archive and report (1) cargo item, (2) destination facility, and (3) the ACTIVE clearance code (do not report the revoked code).",
                ["cryogenic-valve-set", "Osaka-Bay-Hub-04", "KESTREL-8412"],
                ["FALCON-1109"],
            ),
            (
                "synth_incident",
                [
                    (0.12, "[2026-03-01T02:40:00Z] sub=sre-inc sev=WARN Incident INC-409: affected service is billing-ledger-api.\n"),
                    (0.48, "[2026-03-01T11:10:00Z] sub=sre-inc sev=WARN Incident INC-409: preliminary root cause suspected as dns-timeout (DISPROVED).\n"),
                    (0.68, "[2026-03-01T16:25:00Z] sub=sre-inc sev=NOTICE Incident INC-409: confirmed root cause is tls-cert-expiry.\n"),
                    (0.88, "[2026-03-01T21:55:00Z] sub=sre-inc sev=NOTICE Incident INC-409 RESOLVED: on-call engineer who applied the fix is Kenji-Sato.\n"),
                ],
                "Question: Summarize Incident INC-409 with (1) affected service, (2) confirmed root cause (not the disproved suspicion), and (3) the on-call engineer who resolved it.",
                ["billing-ledger-api", "tls-cert-expiry", "Kenji-Sato"],
                ["dns-timeout"],
            ),
        ]
        for k_idx, (name, entries, q, must, forbid) in enumerate(synth_specs):
            ins = {int(N * frac): line for frac, line in entries}
            tasks.append({
                "id": f"{name}_{L}", "category": "synthesis", "length": L,
                "prompt": _build_log(N, sb + 300 + k_idx * 29, ins, "Synthesize scattered operational records from the archive.\n", q),
                "max_tokens": 110,
                "check": {"type": "all_present", "must": must, "forbid": forbid},
            })

        # 4. Global Summarization
        p_sum = _build_log(
            N, sb + 500, {},
            "Read the operational telemetry archive below.\n",
            "Question: Write a concise technical summary (~80 words) naming the geographic zones and the recurring hardware/network subsystems monitored throughout the entire archive."
        )
        tasks.append({
            "id": f"summary_{L}", "category": "summary", "length": L, "prompt": p_sum, "max_tokens": 128,
            "check": {"type": "summary", "zones": ZONES, "subs": ["nvme", "roce", "gpu", "thermal"]},
        })

    # 5. Short Code / Math / JP Sanity
    tasks.append({
        "id": "short_code", "category": "short", "length": "short",
        "prompt": "Write a Python function `merge_intervals(intervals)` that takes a list of `[start, end]` integer pairs and returns merged sorted non-overlapping intervals. Output only the Python code in a ```python block.",
        "max_tokens": 200, "check": {"type": "code_merge"},
    })
    tasks.append({
        "id": "short_math", "category": "short", "length": "short",
        "prompt": "A cluster has 14 nodes. Each node has 8 GPUs, and each GPU processes 35 requests per minute. If 2 nodes go offline for maintenance, how many total requests per minute can the remaining nodes process? Show brief steps and end with the final integer.",
        "max_tokens": 160, "check": {"type": "math", "answer": "3360"},
    })
    tasks.append({
        "id": "short_jp", "category": "short", "length": "short",
        "prompt": "LLM推論におけるKVキャッシュの役割と、長文コンテキスト時にVRAMと帯域がボトルネックになる理由を日本語で簡潔に3文以内で説明してください。",
        "max_tokens": 180, "check": {"type": "jp_basic"},
    })
    return tasks


def score_answer(task: Dict[str, Any], text: str) -> Dict[str, Any]:
    chk = task["check"]
    ctype = chk["type"]
    t = text or ""
    if ctype == "all_present":
        hits = [m for m in chk["must"] if m in t]
        # Allow forbid only if explicitly negated as revoked/disproved; fail if mentioned without negation
        bad = []
        for f in chk.get("forbid", []):
            if f in t:
                idx = t.find(f)
                ctx = t[max(0, idx - 40):idx + len(f) + 40].lower()
                if not any(w in ctx for w in ("revoked", "disproved", "not ", "replaced", "superseded", "former", "previous")):
                    bad.append(f)
        passed = (len(hits) == len(chk["must"])) and (len(bad) == 0)
        return {"pass": passed, "detail": f"hits={len(hits)}/{len(chk['must'])} bad={bad}"}
    elif ctype == "disamb":
        has_final = chk["final"] in t
        bad = []
        for s in chk["stale"]:
            if s in t:
                idx = t.find(s)
                ctx = t[max(0, idx - 40):idx + len(s) + 40].lower()
                if not any(w in ctx for w in ("draft", "superseded", "not ", "replaced", "earlier", "ignore")):
                    bad.append(s)
        passed = has_final and (len(bad) == 0)
        return {"pass": passed, "detail": f"final={has_final} bad={bad}"}
    elif ctype == "summary":
        tl = t.lower()
        zh = sum(1 for z in chk["zones"] if z in tl)
        sh = sum(1 for s in chk["subs"] if s in tl)
        passed = (zh >= 3 and sh >= 3)
        return {"pass": passed, "detail": f"zones={zh}/4 subs={sh}/4"}
    elif ctype == "code_merge":
        m = re.search(r"```(?:python)?\s*(.*?)```", t, re.S)
        code = m.group(1) if m else t
        ns = {}
        try:
            exec(code, ns)
            fn = ns["merge_intervals"]
            assert fn([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
            assert fn([[1, 4], [4, 5]]) == [[1, 5]]
            assert fn([]) == []
            return {"pass": True, "detail": "tests PASS"}
        except Exception as e:
            return {"pass": False, "detail": f"exec err: {e}"}
    elif ctype == "math":
        ans = chk["answer"]
        passed = (ans in t.replace(",", ""))
        return {"pass": passed, "detail": f"want={ans} found={passed}"}
    elif ctype == "jp_basic":
        has_jp = bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", t))
        has_kw = any(k in t for k in ("KV", "キャッシュ", "メモリ", "VRAM", "帯域"))
        passed = has_jp and has_kw and len(t.strip()) >= 30
        return {"pass": passed, "detail": f"len={len(t.strip())} jp={has_jp} kw={has_kw}"}
    return {"pass": False, "detail": "unknown check"}


def summarize_results(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_cat: Dict[str, List[bool]] = {}
    for r in rows:
        k = f"{r['category']}_{r['length']}" if r["length"] != "short" else "short"
        by_cat.setdefault(k, []).append(bool(r["score"]["pass"]))
    summary = {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_cat.items())}
    tot_p = sum(1 for r in rows if r["score"]["pass"])
    summary["TOTAL"] = f"{tot_p}/{len(rows)}"
    return summary


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        ts = build_tasks(["16K", "64K"])
        print(f"Built {len(ts)} tasks:")
        for t in ts:
            est_tok = len(t["prompt"]) // 3
            print(f"  {t['id']:22s} cat={t['category']:9s} chars={len(t['prompt']):7d} est_tok~{est_tok:6d}")
