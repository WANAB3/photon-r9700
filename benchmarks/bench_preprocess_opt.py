#!/usr/bin/env python3
"""
Micro-benchmark comparing PHOTON v2 preprocessing backends:
  - gpu_2048 : ~970 MiB VRAM (full 2048-dim reference)
  - gpu_256  : ~121 MiB VRAM (256-dim compact orthogonal projection, fits GPU 0 headroom)
  - cpu_256  :    0 MiB VRAM (32-core CPU, zero GPU footprint for 1-GPU / 2-GPU FP8 / DP=2)
Measures:
  1. Recall across all 14 long hard tasks (eval_suite_hard.py 16K & 64K)
  2. Speed breakdown at 16K, 128K, 512K, 1M (Cold vs Warm 2nd-turn LRU Cache Hit with a DIFFERENT question!)
"""
import gc, json, os, sys, time
import torch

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
from photon_r9700.chunker import PhotonV2Chunker


def build_1m_doc(toks_per_entry: float, target_tok: int):
    n_entries = max(50, int((target_tok - 180) / toks_per_entry))
    needle_map = {
        int(n_entries * 0.12): "N1",
        int(n_entries * 0.50): "N2",
        int(n_entries * 0.88): "N3",
    }
    body = "".join(b1m.make_entry(i, needle_map) for i in range(n_entries))
    p1 = b1m.HEADER + body + b1m.SUFFIX
    # Second turn: DIFFERENT follow-up question on the EXACT SAME document!
    p2 = (
        b1m.HEADER
        + body
        + "=== LOG ARCHIVE END ===\n\nFollow-up Question: Confirm the exact [AUDIT-PASSKEY] strings for sector alpha, sector beta, and sector gamma only.\n"
    )
    return p1, p2


def main():
    out_path = str(_ROOT / "benchmarks" / "results_preprocess.json")
    tasks = [t for t in esh.build_tasks(["16K", "64K"]) if t["length"] != "short"]

    # Calibrate 1M archive once
    tmp_eng = PhotonV2Chunker(backend="cpu_256")
    cal_lines = "".join(b1m.make_entry(i, {}) for i in range(100))
    toks_per_entry = len(tmp_eng.tokenizer.encode(cal_lines).ids) / 100.0
    del tmp_eng

    # Pre-build 16K, 128K, 512K, 1M documents once
    docs = {}
    for tgt in (16384, 131072, 524288, 1015046):
        docs[tgt] = build_1m_doc(toks_per_entry, tgt)
    print("Built test archives: 16K, 128K, 512K, 1M", flush=True)

    results = {}
    for backend in ("gpu_2048", "gpu_256", "cpu_256"):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            vram_before = torch.cuda.memory_allocated() / (1024 ** 2)
        else:
            vram_before = 0.0

        eng = PhotonV2Chunker(backend=backend, device="cuda:0", cache_max_docs=4)
        vram_after = (torch.cuda.memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
        vram_delta = round(max(0.0, vram_after - vram_before), 1)
        # Warmup
        _ = eng.compress_prompt("Warmup line\n" * 600 + "\n\nQuestion: warmup?")

        # 1. Recall on all 14 long hard tasks
        recall_pass = 0
        recall_rows = []
        for t in tasks:
            ct, st = eng.compress_prompt(t["prompt"])
            chk = t["check"]
            if chk["type"] == "all_present":
                hits = sum(1 for m in chk["must"] if m in ct)
                ok = (hits == len(chk["must"]))
                detail = f"recall={hits}/{len(chk['must'])}"
            elif chk["type"] == "disamb":
                hf = chk["final"] in ct
                hs = sum(1 for s in chk["stale"] if s in ct)
                ok = hf and (hs >= 1)
                detail = f"final={hf} stale={hs}/{len(chk['stale'])}"
            else:
                ok = True
                detail = "summary"
            if ok:
                recall_pass += 1
            recall_rows.append({"id": t["id"], "ok": ok, "detail": detail, "ms": st["total_ms"], "kv_red": st["kv_reduction_pct"]})

        # 2. Scaling sweep (Cold + Warm 2nd-turn cache hit!)
        sweep_rows = []
        for tgt in (16384, 131072, 524288, 1015046):
            p1, p2 = docs[tgt]
            ct1, st1 = eng.compress_prompt(p1)
            niah1 = sum(1 for v in b1m.NEEDLES.values() if v[0] in ct1)
            ct2, st2 = eng.compress_prompt(p2)
            niah2 = sum(1 for v in b1m.NEEDLES.values() if v[0] in ct2)
            row = {
                "target": tgt,
                "orig_tokens": st1["orig_tokens"],
                "comp_tokens": st1["comp_tokens"],
                "kv_reduction_pct": st1["kv_reduction_pct"],
                "cold_ms": st1["total_ms"],
                "cold_tok_ms": st1["tokenize_ms"],
                "cold_hop_ms": st1["hopfield_ms"],
                "cold_route_ms": st1["route_ms"],
                "cold_asm_ms": st1["assemble_ms"],
                "cold_niah_recall": f"{niah1}/3",
                "warm_cache_hit": st2["cache_hit"],
                "warm_ms": st2["total_ms"],
                "warm_route_ms": st2["route_ms"],
                "warm_niah_recall": f"{niah2}/3",
            }
            sweep_rows.append(row)
            print(
                f"[{backend:8s}] {tgt:7,d} (VRAM={vram_delta:5.1f}MiB) | "
                f"Cold={row['cold_ms']:6.1f}ms (tok={row['cold_tok_ms']:5.1f} hop={row['cold_hop_ms']:5.1f} rt={row['cold_route_ms']:5.1f}) NIAH={row['cold_niah_recall']} | "
                f"Warm(hit={row['warm_cache_hit']})={row['warm_ms']:5.1f}ms NIAH={row['warm_niah_recall']}",
                flush=True,
            )

        print(f"[{backend:8s}] Hard 14-task recall: {recall_pass}/14 | VRAM={vram_delta:.1f} MiB | load={eng.load_s:.2f}s\n", flush=True)
        results[backend] = {
            "vram_mib": vram_delta,
            "load_s": round(eng.load_s, 3),
            "hard_recall": f"{recall_pass}/14",
            "recall_rows": recall_rows,
            "sweep": sweep_rows,
        }
        del eng
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
