#!/usr/bin/env python3
"""
scripts/generate_figures.py
Generates 300 DPI white-background publication figures for photon-r9700 (PHOTON-Ω v0.3)
directly from verified benchmark JSON files in benchmarks/:
  1. figures/photon_omega_v03_architecture.png  (System Architecture Diagram)
  2. figures/photon_omega_16k_1m_scaling.png    (16K -> 1M Scaling Overview vs Full-KV)
  3. figures/photon_omega_253_quality.png       (Full 253-Task Quality & Long-Context Speedup)
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "benchmarks"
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


def _box(ax, x, y, w, h, title, subtitle="", fc="#f8fafc", ec="#475569", title_color="#0f172a",
         sub_color="#334155", title_size=9.5, sub_size=7.6, lw=1.2, ls="-", radius=0.012, title_y=None):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2
    )
    ax.add_patch(p)
    if subtitle:
        ty = title_y if title_y is not None else (y + h * 0.64)
        ax.text(x + w / 2, ty, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=3)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=sub_size, color=sub_color, linespacing=1.28, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=3)


def _arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.3, ls="-", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=4
    )
    ax.add_patch(arr)


def generate_architecture():
    fig, ax = plt.subplots(figsize=(15.5, 8.6), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header
    ax.text(0.02, 0.962, "photon-r9700 v0.3 (PHOTON-Ω) — System Architecture",
            fontsize=15.5, fontweight="bold", color="#0f172a", ha="left", va="center")
    ax.text(0.98, 0.962, "100% Frozen Base Weights  |  Qwen4-35B-A3B (30 GDN + 10 Full-Attn)  |  0.00 GiB Host KV RAM",
            fontsize=9.2, color="#475569", ha="right", va="center")
    ax.plot([0.02, 0.98], [0.935, 0.935], color="#cbd5e1", lw=1.0)

    # Outer containers
    # Col 1: Indexing & Dispersed Quota Routing Plane
    c1 = FancyBboxPatch((0.02, 0.08), 0.29, 0.82, boxstyle="round,pad=0.004,rounding_size=0.015",
                        facecolor="#f8fafc", edgecolor="#64748b", linewidth=1.2, linestyle="--", zorder=1)
    ax.add_patch(c1)
    ax.text(0.032, 0.878, "Index & Dispersed Routing Plane", fontsize=10.2, fontweight="bold", color="#1e293b")
    ax.text(0.032, 0.855, "gpu_256 (121 MiB) or cpu_256 (0 MiB VRAM)", fontsize=7.8, color="#64748b")

    _box(ax, 0.035, 0.72, 0.26, 0.11,
         "Parallel Rust Tokenizer (32-Core)",
         "encode_batch + Piecewise-Exact Slice Map\n0-Drift Byte <-> Token Index (1M in ~105 ms)",
         fc="#eef2ff", ec="#4f46e5", title_color="#312e81")

    _box(ax, 0.035, 0.56, 0.26, 0.125,
         "Ramsauer Global Modern Hopfield",
         "256-dim Orthonormal Projected Embeddings\n64 Attractors x 2 Steps + Peak Vectors (1M in ~156 ms)",
         fc="#ecfeff", ec="#0891b2", title_color="#164e63")

    _box(ax, 0.035, 0.39, 0.26, 0.135,
         "64-bit UTF-8 Byte-Engram Index",
         "FNV-1a Rolling 2/3/4-grams (JP/CJK + EN + Code)\nQuadratic IDF (idf^2) + Sub-Gram Pruning\nZero Hardcoded Stopwords + Distinct Freq Boost",
         fc="#f5f3ff", ec="#7c3aed", title_color="#4c1d95")

    _box(ax, 0.035, 0.22, 0.26, 0.135,
         "Dispersed Quota Router",
         "8 Positional Bins + Greedy NMS + Late MaxSim\nMultilingual 2-Hop Bridge Expansion (JP + ASCII)\nTwo-Pass Tier-0 Admission + LRU Doc Cache",
         fc="#fff7ed", ec="#ea580c", title_color="#7c2d12")

    _box(ax, 0.035, 0.10, 0.26, 0.088,
         "Zero-RAM Document Store (2-4 MB)",
         "int32 Token IDs + UTF-8 Bytes Only\n0.00 GiB CPU BF16 KV Offload",
         fc="#f0fdf4", ec="#16a34a", title_color="#14532d")

    _arrow(ax, 0.165, 0.72, 0.165, 0.688, "#4f46e5")
    _arrow(ax, 0.165, 0.56, 0.165, 0.528, "#0891b2")
    _arrow(ax, 0.165, 0.39, 0.165, 0.358, "#7c3aed")
    _arrow(ax, 0.165, 0.22, 0.165, 0.191, "#16a34a", ls=":")

    # Col 2: 4-Zone Static Slot-Budgeted Stream Arena
    c2 = FancyBboxPatch((0.35, 0.08), 0.28, 0.82, boxstyle="round,pad=0.004,rounding_size=0.015",
                        facecolor="#f8fafc", edgecolor="#0284c7", linewidth=1.3, linestyle="--", zorder=1)
    ax.add_patch(c2)
    ax.text(0.362, 0.878, "4-Zone Static Slot-Budgeted Arena", fontsize=10.2, fontweight="bold", color="#0c4a6e")
    ax.text(0.362, 0.855, "317.1x @512K (1,626 tok)  |  592.0x @1M (1,746 tok)", fontsize=7.8, color="#0369a1")

    _box(ax, 0.368, 0.715, 0.244, 0.105,
         "Zone 0: Attention Sink (<= 120 tok)",
         "Document Head Preserved Verbatim\nQuestion-Invariant Prefix Anchor",
         fc="#e0f2fe", ec="#0284c7", title_color="#0c4a6e")

    _box(ax, 0.368, 0.575, 0.244, 0.115,
         "Zone 1: Global Hopfield Skeleton",
         "8-16 Evenly Spaced Peak Anchors (0%-100%)\n100% Question-Invariant -> Prefix-Cache HIT!",
         fc="#dbeafe", ec="#2563eb", title_color="#1e3a8a")

    _box(ax, 0.368, 0.395, 0.244, 0.155,
         "Zone 2: Promoted Tier-0 Micro-Spans",
         "UTF-8-Safe Newline-Snapped Evidence Spans\nGap-Bridged Chronological Order\nAdaptive Budget (Focused ~1.5K / Synth ~2.2K)\nZero Filler Dilution of 30 GDN States!",
         fc="#ffedd5", ec="#ea580c", title_color="#7c2d12")

    _box(ax, 0.368, 0.255, 0.244, 0.11,
         "Zone 3: Recent O(1) Window + Query",
         "Recent Tail Context + Full User Question\nExact Rust Token Count Telemetry",
         fc="#dcfce7", ec="#16a34a", title_color="#14532d")

    _box(ax, 0.368, 0.105, 0.244, 0.115,
         "Prefix-Cache-Anchored Co-Refresh",
         "Warm Turn 2+: Reuses Zone 0+1 KV & GDN\nRe-Prefills Only New Spans + Query\n512K Warm: 0.21s  |  1M Warm: 0.24s (4.25M t/s)",
         fc="#fef9c3", ec="#ca8a04", title_color="#713f12")

    # Arrows Col 1 -> Col 2
    _arrow(ax, 0.295, 0.285, 0.366, 0.47, "#ea580c", lw=1.6)
    _arrow(ax, 0.295, 0.62, 0.366, 0.63, "#0891b2", lw=1.4)

    # Col 3: 2x AMD Radeon AI PRO R9700 Serving Plane
    c3 = FancyBboxPatch((0.67, 0.08), 0.31, 0.82, boxstyle="round,pad=0.004,rounding_size=0.015",
                        facecolor="#f8fafc", edgecolor="#334155", linewidth=1.3, zorder=1)
    ax.add_patch(c3)
    ax.text(0.682, 0.878, "2x AMD Radeon AI PRO R9700 Plane", fontsize=10.2, fontweight="bold", color="#0f172a")
    ax.text(0.682, 0.855, "OpenAI-Compatible Async Proxy (SSE & JSON)", fontsize=7.8, color="#475569")

    _box(ax, 0.688, 0.68, 0.274, 0.145,
         "Profile 1: 1-GPU Single-Card (1M)",
         "GPU 0: Qwen4-35B-A3B (30 GDN + 10 Full-Attn)\nGPU 1: 100% Idle (57 MiB) | Active KV 8.9-9.6 MiB\n512K Cold: 0.35s | 1M Cold: 0.51s | 336-569 tok/s",
         fc="#eff6ff", ec="#2563eb", title_color="#1e3a8a")

    _box(ax, 0.688, 0.495, 0.274, 0.155,
         "Profile 2: 2-GPU Uncensored IQ8R TP=2",
         "Qwen4-35B-A3B-Uncensored IQ8R + DFlash2\n253-Task Suite: 239/253 (vs 241/253 Full-KV)\nLong-Context 6.1x Faster | 0% Refusal @500K/1M",
         fc="#faf5ff", ec="#9333ea", title_color="#581c87")

    _box(ax, 0.688, 0.295, 0.274, 0.17,
         "Profile 3: 2-GPU Cognitive + Annealing",
         "GPU 0 Scout (T=1) x GPU 1 Thinker (Looped T=3)\nDual-Phase Temp Annealing (Think 0.75 -> Ans 0.0)\nExact SSE </think> Cutoff + 8-Sec Map-Reduce\nEN Hard 17/17 (v0.2.1) | JP Hard 10/10 (100%)",
         fc="#ecfdf5", ec="#059669", title_color="#064e3b")

    _box(ax, 0.688, 0.105, 0.274, 0.155,
         "Profile 4: 2-GPU DP=2 & Pure Full-Attn",
         "DP=2 Load Balancer: 4x128K -> 923.7 tok/s\n2x1M Cold (2.03M tok) -> 2.66s (1.11M tok/s)\nPure Full-Attn Study (Qwen2.5-3B): 7.75x TTFT",
         fc="#f1f5f9", ec="#475569", title_color="#1e293b")

    # Arrows Col 2 -> Col 3
    _arrow(ax, 0.614, 0.55, 0.686, 0.74, "#2563eb", lw=1.5)
    _arrow(ax, 0.614, 0.50, 0.686, 0.57, "#9333ea", lw=1.5)
    _arrow(ax, 0.614, 0.45, 0.686, 0.38, "#059669", lw=1.5)
    _arrow(ax, 0.614, 0.16, 0.686, 0.18, "#475569", lw=1.2, ls="--")

    # Co-Refresh Feedback loop across top
    _arrow(ax, 0.825, 0.904, 0.165, 0.904, "#d97706", lw=1.5, ls="--", rad=0.025)
    ax.text(0.50, 0.922, "Zero-RAM Multi-Turn & Scout -> Thinker 2nd-Hop Co-Refresh Feedback (LRU Doc Index + Prefix Cache)",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="#b45309",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none"), zorder=5)

    # Footer
    ax.text(0.02, 0.035, "Input: Raw UTF-8 Prompt Stream (16K - 1M+ Tokens, JP / EN / Code)  ->  Output: OpenAI /v1/chat/completions (JSON & Live SSE)",
            fontsize=8.3, color="#475569", ha="left", va="center")
    ax.text(0.98, 0.035, "photon-r9700 (PHOTON-Ω) Noncommercial No-Fee License 1.2",
            fontsize=8.0, color="#64748b", ha="right", va="center")

    fig.tight_layout(pad=0.3)
    out = FIG_DIR / "photon_omega_v03_architecture.png"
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
    generate_architecture()
    generate_scaling_chart()
    generate_253_quality_chart()
