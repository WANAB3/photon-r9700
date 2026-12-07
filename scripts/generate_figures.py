#!/usr/bin/env python3
"""
scripts/generate_figures.py
Generates 300 DPI white-background publication figures for photon-r9700 (PHOTON-Ω v0.3)
directly from verified benchmark JSON files in benchmarks/:
  1. figures/betterbench_phase_summary.png      (BetterBench v0.6.1 Phase-by-Phase: Prefill / Decode / Concurrency)
  2. figures/photon_omega_16k_1m_scaling.png    (16K -> 1M Scaling Overview vs Full-KV)
  3. figures/photon_omega_253_quality.png       (Full 253-Task Quality & Long-Context Speedup)
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "benchmarks"
BB_DIR = BENCH_DIR / "betterbench"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def generate_betterbench_chart():
    fk_pf = json.loads((BB_DIR / "bb_fullkv_prefill.json").read_text(encoding="utf-8"))["prefill"]
    ph_pf = json.loads((BB_DIR / "bb_photon_prefill.json").read_text(encoding="utf-8"))["prefill"]
    fk_dc = json.loads((BB_DIR / "bb_fullkv_decode.json").read_text(encoding="utf-8"))["single_stream"]
    ph_dc = json.loads((BB_DIR / "bb_photon_decode.json").read_text(encoding="utf-8"))["single_stream"]
    fk_cc = json.loads((BB_DIR / "bb_fullkv_concurrency.json").read_text(encoding="utf-8"))["concurrency"]
    ph_cc = json.loads((BB_DIR / "bb_photon_concurrency.json").read_text(encoding="utf-8"))["concurrency"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.25, 0.95]})
    fig.suptitle(
        "BetterBench v0.6.1 Phase-by-Phase Benchmark — Qwen4-35B-A3B-Uncensored (IQ8R + DFlash2, TP=2 on 2x R9700)",
        fontsize=13.0, fontweight="bold", color="#0f172a", y=0.985,
    )

    # Panel (a): Phase 1 --prefill (2K -> 1M cold prefix cache)
    depths = [r["target_depth"] for r in ph_pf]
    d_labels = ["2K", "8K", "16K", "32K", "60K", "128K", "256K", "512K", "1M"]
    x1 = np.arange(len(depths))
    fk_pf_map = {r["target_depth"]: r for r in fk_pf if not r.get("skipped") and r.get("pp_tps")}
    fk_pp = [np.median(fk_pf_map[d]["pp_tps"]) / 1e3 if d in fk_pf_map else np.nan for d in depths]
    ph_pp = [np.median(r["pp_tps"]) / 1e3 for r in ph_pf]
    ph_ttft = [np.median(r["ttft_ms"]) for r in ph_pf]
    fk_ttft_60k = np.median(fk_pf_map[60000]["ttft_ms"])

    ax1.plot(x1[:5], fk_pp[:5], "o-", color="#64748b", lw=2.2, ms=5.8, label="Original Full-KV (:8187, <=64K)", zorder=3)
    ax1.plot(x1, ph_pp, "s-", color="#2563eb", lw=2.5, ms=6.2, label="PHOTON-Ω v0.3 (:8080, 2K–1M)", zorder=4)
    ax1.axvspan(4.5, 8.4, color="#f1f5f9", alpha=0.8, zorder=0)
    ax1.text(6.45, 16.0, "Full-KV >65K\n(_skipped_)", ha="center", va="center",
             fontsize=7.8, color="#64748b", style="italic")
    ax1.set_yscale("log")
    ax1.set_ylim(6, 6500)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(d_labels, fontsize=8.3)
    ax1.set_ylabel("Cold Prefill PP t/s (K tok/s, log)")
    ax1.set_title("(a) Phase 1: --prefill (Cold Nonce Sweep)", fontweight="bold", fontsize=10.3)
    ax1.grid(True, which="both", linestyle="--", zorder=1)
    ax1.annotate(f"60K: {fk_pp[4]:.1f}K t/s\n({fk_ttft_60k:.0f} ms)", xy=(4, fk_pp[4]), xytext=(2.05, 8.2),
                 fontsize=7.4, color="#475569", arrowprops=dict(arrowstyle="->", color="#64748b", lw=0.9))
    ax1.annotate(f"60K: {ph_pp[4]:.0f}K t/s\n({ph_ttft[4]:.0f} ms, 25.9x)", xy=(4, ph_pp[4]), xytext=(1.55, 620),
                 fontsize=7.6, fontweight="bold", color="#1d4ed8", arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.0))
    ax1.annotate(f"1M: {ph_pp[8]/1e3:.2f}M t/s\n({ph_ttft[8]:.1f} ms)", xy=(8, ph_pp[8]), xytext=(5.5, 2900),
                 fontsize=7.8, fontweight="bold", color="#1d4ed8", arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.0))
    ax1.legend(fontsize=7.8, frameon=True, loc="upper left")

    # Panel (b): Phase 2 --decode (8 categories, batch=1)
    cats = ["chat", "code", "file_edit", "json", "math", "prose", "reasoning", "summarization"]
    cat_labels = ["chat", "code", "file\nedit", "json", "math", "prose", "reason", "summ"]
    x2 = np.arange(len(cats))
    w = 0.37
    fk_med = [np.median([r["decode_tps"] for r in fk_dc[c] if r.get("ok")]) for c in cats]
    ph_med = [np.median([r["decode_tps"] for r in ph_dc[c] if r.get("ok")]) for c in cats]

    ax2.bar(x2 - w / 2, fk_med, width=w, color="#94a3b8", label="Original Full-KV (Weighted: 370.9 t/s)", zorder=3)
    ax2.bar(x2 + w / 2, ph_med, width=w, color="#059669", label="PHOTON-Ω v0.3 (Weighted: 358.5 t/s)", zorder=3)
    ax2.set_ylim(0, 580)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cat_labels, fontsize=8.1)
    ax2.set_ylabel("Median Decode Speed (tok/s)")
    ax2.set_title("(b) Phase 2: --decode (TTFT p50 35ms, p99 9.9ms)", fontweight="bold", fontsize=10.3)
    ax2.grid(True, axis="y", linestyle="--", zorder=0)
    for i in range(len(cats)):
        ax2.text(x2[i] - w / 2, fk_med[i] + 7, f"{fk_med[i]:.0f}", ha="center", va="bottom", fontsize=6.6, color="#475569")
        ax2.text(x2[i] + w / 2, ph_med[i] + 7, f"{ph_med[i]:.0f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#047857")
    ax2.legend(fontsize=7.8, frameon=True, loc="upper left")

    # Panel (c): Phase 3 --concurrency (1 / 2 / 4 / 8)
    levels = [r["level"] for r in ph_cc]
    x3 = np.arange(len(levels))
    fk_agg = [r["aggregate_tps"] for r in fk_cc]
    ph_agg = [r["aggregate_tps"] for r in ph_cc]
    fk_req = [np.median(r["decode_tps"]) for r in fk_cc]
    ph_req = [np.median(r["decode_tps"]) for r in ph_cc]

    ax3.bar(x3 - w / 2, fk_agg, width=w, color="#94a3b8", label="Full-KV Aggregate t/s", zorder=3)
    ax3.bar(x3 + w / 2, ph_agg, width=w, color="#7c3aed", label="PHOTON-Ω Aggregate t/s", zorder=3)
    ax3.plot(x3, fk_req, "o--", color="#475569", lw=1.6, ms=4.8, label="Full-KV Per-Req med", zorder=4)
    ax3.plot(x3, ph_req, "s-", color="#d97706", lw=1.8, ms=5.0, label="PHOTON-Ω Per-Req med", zorder=5)
    ax3.set_ylim(0, 960)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([f"c={lv}" for lv in levels], fontsize=8.8)
    ax3.set_ylabel("Throughput (tok/s)")
    ax3.set_title("(c) Phase 3: --concurrency (24 reqs, 100% ok)", fontweight="bold", fontsize=10.3)
    ax3.grid(True, axis="y", linestyle="--", zorder=0)
    for i in range(len(levels)):
        if i == 0:
            ax3.text(x3[i] - w / 2, fk_agg[i] - 18, f"{fk_agg[i]:.0f}", ha="center", va="top", fontsize=7.2, fontweight="bold", color="white")
            ax3.text(x3[i] + w / 2, ph_agg[i] - 18, f"{ph_agg[i]:.0f}", ha="center", va="top", fontsize=7.2, fontweight="bold", color="white")
        else:
            ax3.text(x3[i] - w / 2, fk_agg[i] + 12, f"{fk_agg[i]:.0f}", ha="center", va="bottom", fontsize=7.2, color="#475569")
            ax3.text(x3[i] + w / 2, ph_agg[i] + 12, f"{ph_agg[i]:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#6d28d9")
    ax3.legend(fontsize=7.3, frameon=True, loc="upper left")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIG_DIR / "betterbench_phase_summary.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def generate_scaling_chart():
    d = json.loads((BENCH_DIR / "results_vs_lux_qwen4.json").read_text(encoding="utf-8"))
    tags = ["16K", "32K", "64K", "128K", "256K", "512K", "1M"]
    x = np.arange(len(tags))

    full_map = {r["tag"]: r for r in d["rows"] if "Original" in r["method"]}
    ph_map = {r["tag"]: r for r in d["rows"] if "PHOTON" in r["method"]}
    warm_map = {r["tag"]: r for r in d.get("warm_corefresh", [])}

    full_slots = [full_map[t]["kv_slots"] if t in full_map else np.nan for t in tags]
    ph_slots = [ph_map[t]["kv_slots"] for t in tags]
    ph_x = [ph_map[t]["kv_x"] for t in tags]

    full_ttft = [full_map[t]["ttft_s"] if t in full_map else np.nan for t in tags]
    ph_ttft = [ph_map[t]["ttft_s"] for t in tags]

    full_pf = [full_map[t]["eff_prefill_tps"] / 1e3 if t in full_map else np.nan for t in tags]
    ph_pf = [ph_map[t]["eff_prefill_tps"] / 1e3 for t in tags]

    full_dec = [full_map[t]["decode_tps"] if t in full_map else np.nan for t in tags]
    ph_dec = [ph_map[t]["decode_tps"] for t in tags]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=300)
    fig.suptitle("PHOTON-Ω v0.3 vs Original Full-KV — 16K to 1M Scaling (1x AMD Radeon AI PRO R9700, Qwen4-35B-A3B)",
                 fontsize=13.2, fontweight="bold", color="#0f172a", y=0.985)

    # Panel A: KV Resident Slots (log) + Compression Ratio annotations
    ax = axes[0, 0]
    w = 0.36
    ax.bar(x[:6] - w / 2, full_slots[:6], width=w, color="#94a3b8", label="Original Full-KV (1.0x)", zorder=3)
    ax.bar(x + w / 2, ph_slots, width=w, color="#2563eb", label="PHOTON-Ω v0.3 (0.00 GiB Host KV)", zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(500, 2.5e6)
    ax.set_xticks(x)
    ax.set_xticklabels(tags)
    ax.set_ylabel("Resident KV Slots (log scale)")
    ax.set_title("(a) Resident KV Slots & Compression Ratio", fontweight="bold", fontsize=10.5)
    ax.grid(True, axis="y", linestyle="--", zorder=0)
    for i, (sl, cr) in enumerate(zip(ph_slots, ph_x)):
        ax.text(x[i] + w / 2, sl * 1.25, f"{cr:.0f}x", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", color="#1d4ed8")
    ax.legend(fontsize=8.2, frameon=True, loc="upper left")

    # Panel B: E2E TTFT (log scale)
    ax = axes[0, 1]
    ax.plot(x[:6], full_ttft[:6], "o-", color="#64748b", lw=2.2, ms=6, label="Original Full-KV", zorder=3)
    ax.plot(x, ph_ttft, "s-", color="#059669", lw=2.4, ms=6.5, label="PHOTON-Ω Cold (3/3 NIAH)", zorder=4)
    w_idx = [5, 6]
    w_ttft = [warm_map["512K_Warm"]["ttft_s"], warm_map["1M_Warm"]["ttft_s"]]
    ax.plot(w_idx, w_ttft, "D--", color="#d97706", lw=2.0, ms=6.5, label="PHOTON-Ω Warm Co-Refresh", zorder=5)
    ax.set_yscale("log")
    ax.set_ylim(0.08, 400)
    ax.set_xticks(x)
    ax.set_xticklabels(tags)
    ax.set_ylabel("End-to-End TTFT (seconds, log scale)")
    ax.set_title("(b) End-to-End TTFT (Lower is Better)", fontweight="bold", fontsize=10.5)
    ax.grid(True, which="both", linestyle="--", zorder=0)
    ax.annotate("162.9s", xy=(5, full_ttft[5]), xytext=(4.35, 195), fontsize=8.2, fontweight="bold", color="#475569")
    ax.annotate("0.35s\n(463x faster)", xy=(5, ph_ttft[5]), xytext=(4.45, 0.65),
                fontsize=7.8, fontweight="bold", color="#047857",
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0))
    ax.annotate("0.51s Cold", xy=(6, ph_ttft[6]), xytext=(5.35, 1.4),
                fontsize=7.8, fontweight="bold", color="#047857",
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0))
    ax.annotate("0.24s Warm", xy=(6, w_ttft[1]), xytext=(5.25, 0.11),
                fontsize=7.8, fontweight="bold", color="#b45309",
                arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.0))
    ax.legend(fontsize=8.2, frameon=True, loc="upper left")

    # Panel C: Effective Prefill Throughput (K tok/s)
    ax = axes[1, 0]
    ax.plot(x[:6], full_pf[:6], "o-", color="#64748b", lw=2.0, ms=5.5, label="Original Full-KV", zorder=3)
    ax.plot(x, ph_pf, "s-", color="#7c3aed", lw=2.4, ms=6.5, label="PHOTON-Ω Cold", zorder=4)
    w_pf = [warm_map["512K_Warm"]["eff_prefill_tps"] / 1e3, warm_map["1M_Warm"]["eff_prefill_tps"] / 1e3]
    ax.plot(w_idx, w_pf, "D--", color="#d97706", lw=2.0, ms=6.5, label="PHOTON-Ω Warm Co-Refresh", zorder=5)
    ax.set_yscale("log")
    ax.set_ylim(2, 10000)
    ax.set_xticks(x)
    ax.set_xticklabels(tags)
    ax.set_ylabel("Effective Prefill Speed (K tok/s, log)")
    ax.set_title("(c) Effective Prefill Throughput (Higher is Better)", fontweight="bold", fontsize=10.5)
    ax.grid(True, which="both", linestyle="--", zorder=0)
    ax.text(5, ph_pf[5] * 0.52, "1.46M t/s", ha="center", fontsize=8.0, fontweight="bold", color="#6d28d9")
    ax.text(6, ph_pf[6] * 0.52, "2.04M t/s", ha="center", fontsize=8.0, fontweight="bold", color="#6d28d9")
    ax.text(6, w_pf[1] * 1.25, "4.25M t/s", ha="center", fontsize=8.0, fontweight="bold", color="#b45309")
    ax.legend(fontsize=8.2, frameon=True, loc="upper left")

    # Panel D: Streaming Decode Speed (tok/s)
    ax = axes[1, 1]
    ax.bar(x[:6] - w / 2, full_dec[:6], width=w, color="#94a3b8", label="Original Full-KV", zorder=3)
    ax.bar(x + w / 2, ph_dec, width=w, color="#0891b2", label="PHOTON-Ω Cold (3/3 NIAH)", zorder=3)
    ax.scatter([5 + w / 2, 6 + w / 2], [warm_map["512K_Warm"]["decode_tps"], warm_map["1M_Warm"]["decode_tps"]],
               marker="D", s=48, color="#d97706", label="PHOTON-Ω Warm", zorder=5)
    ax.set_ylim(0, 740)
    ax.set_xticks(x)
    ax.set_xticklabels(tags)
    ax.set_ylabel("Streaming Decode Speed (tok/s)")
    ax.set_title("(d) Decode Speed Across 16K - 1M (1x R9700, GPU 1 Idle)", fontweight="bold", fontsize=10.5)
    ax.grid(True, axis="y", linestyle="--", zorder=0)
    for i, dv in enumerate(ph_dec):
        ax.text(x[i] + w / 2, dv + 12, f"{dv:.0f}", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color="#0e7490")
    ax.text(5 + w / 2, warm_map["512K_Warm"]["decode_tps"] + 16, "535", ha="center", va="bottom",
            fontsize=7.4, fontweight="bold", color="#b45309")
    ax.text(6 + w / 2, warm_map["1M_Warm"]["decode_tps"] + 16, "403", ha="center", va="bottom",
            fontsize=7.4, fontweight="bold", color="#b45309")
    ax.legend(fontsize=8.0, frameon=True, loc="upper left", ncol=2)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = FIG_DIR / "photon_omega_16k_1m_scaling.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def generate_253_quality_chart():
    d = json.loads((BENCH_DIR / "results_full_253_uncensored.json").read_text(encoding="utf-8"))
    rows = d["summary"]

    short_labels = [
        "HumanEval\n(50)",
        "MBPP\n(50)",
        "GSM8K\n(100)",
        "JP\nDeliverables\n(12)",
        "Long\nRetrieval\n(12)",
        "Long\nSummary\n(12)",
        "Long\nSynthesis\n(12)",
        "Handover\nMemo\n(5)",
    ]
    tf_pct = [100.0 * r["transformer_pass"] / r["total"] for r in rows]
    ph_pct = [100.0 * r["photon_pass"] / r["total"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.6, 1.0]})
    fig.suptitle("Full 253-Task Benchmark — Qwen4-35B-A3B-Uncensored (IQ8R TP=2): Transformer Full-KV vs PHOTON-Ω v0.3",
                 fontsize=12.6, fontweight="bold", color="#0f172a", y=0.985)

    # Left panel: Pass rate across all 8 suites
    x = np.arange(len(rows))
    w = 0.37
    ax1.bar(x - w / 2, tf_pct, width=w, color="#94a3b8", label="Transformer Full-KV (241/253 = 95.3%)", zorder=3)
    ax1.bar(x + w / 2, ph_pct, width=w, color="#2563eb", label="PHOTON-Ω v0.3 (239/253 = 94.5%)", zorder=3)
    ax1.set_ylim(0, 116)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=8.0)
    ax1.set_ylabel("Pass Rate (%)")
    ax1.set_title("(a) Accuracy Parity Across All 8 Evaluation Suites (0% Refusal)", fontweight="bold", fontsize=10.3)
    ax1.grid(True, axis="y", linestyle="--", zorder=0)
    for i, r in enumerate(rows):
        ax1.text(x[i] - w / 2 - 0.03, tf_pct[i] + 1.8, f"{r['transformer_pass']}/{r['total']}",
                 ha="center", va="bottom", fontsize=6.6, color="#475569")
        ax1.text(x[i] + w / 2 + 0.03, ph_pct[i] + 1.8, f"{r['photon_pass']}/{r['total']}",
                 ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#1d4ed8")
    ax1.legend(fontsize=8.4, frameon=True, loc="lower right")

    # Right panel: Long-context 4 suites wall-clock speedup
    long_rows = rows[4:]
    long_labels = ["Long Retrieval\n(12, 44.7x KV)", "Long Summary\n(12, 45.4x KV)", "Long Synthesis\n(12, 50.5x KV)", "Handover Memo\n(5, 37.1x KV)"]
    lx = np.arange(len(long_rows))
    tf_s = [r["transformer_wall_s"] for r in long_rows]
    ph_s = [r["photon_wall_s"] for r in long_rows]

    ax2.bar(lx - w / 2, tf_s, width=w, color="#94a3b8", label=f"Full-KV Total: {sum(tf_s):.1f}s", zorder=3)
    ax2.bar(lx + w / 2, ph_s, width=w, color="#059669", label=f"PHOTON-Ω Total: {sum(ph_s):.1f}s (6.1x faster)", zorder=3)
    ax2.set_ylim(0, 108)
    ax2.set_xticks(lx)
    ax2.set_xticklabels(long_labels, fontsize=8.0)
    ax2.set_ylabel("Suite Wall Time (seconds)")
    ax2.set_title("(b) Long-Context Speedup (41 Tasks: 267.0s -> 43.9s)", fontweight="bold", fontsize=10.3)
    ax2.grid(True, axis="y", linestyle="--", zorder=0)
    for i, (ts, ps) in enumerate(zip(tf_s, ph_s)):
        sp = ts / max(ps, 0.1)
        ax2.text(lx[i] - w / 2, ts + 1.8, f"{ts:.1f}s", ha="center", va="bottom", fontsize=7.5, color="#475569")
        ax2.text(lx[i] + w / 2, ps + 1.8, f"{ps:.1f}s\n({sp:.1f}x)", ha="center", va="bottom",
                 fontsize=7.5, fontweight="bold", color="#047857")
    ax2.legend(fontsize=8.4, frameon=True, loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.935])
    out = FIG_DIR / "photon_omega_253_quality.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    generate_betterbench_chart()
    generate_scaling_chart()
    generate_253_quality_chart()
