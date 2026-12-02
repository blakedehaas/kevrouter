#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for the KevRouter 48x36 poster & README."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "poster" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Consistent CU Boulder + High-Contrast Academic Palette
NAVY = "#1B365D"
TEAL = "#0E7490"
TEAL_LIGHT = "#CFFAFE"
ORANGE = "#C2410C"
ORANGE_LIGHT = "#FFEDD5"
GOLD = "#CFB87C"
GOLD_DARK = "#8C6D1F"
GOLD_LIGHT = "#FBF8F0"
CHARCOAL = "#1F2937"
SLATE = "#4B5563"
MUTED = "#9CA3AF"
GREEN = "#15803D"
RED = "#B91C1C"
BG_WHITE = "#FFFFFF"
GRID_CLR = "#E5E7EB"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Calibri", "DejaVu Sans", "Arial"],
    "axes.edgecolor": "#D1D5DB",
    "axes.linewidth": 1.0,
    "figure.facecolor": BG_WHITE,
    "axes.facecolor": BG_WHITE,
    "savefig.dpi": 300,
})


def make_fig1_architecture():
    """Clean side-by-side architecture schematic for What We Built."""
    fig, ax = plt.subplots(figsize=(14.4, 3.85))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_clr=CHARCOAL, body_clr=SLATE, lw=2.0, title_sz=13.5, body_sz=10.5):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        if body:
            ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                    fontsize=title_sz, fontweight="bold", color=title_clr)
            ax.text(x + w / 2, y + h * 0.31, body, ha="center", va="center",
                    fontsize=body_sz, color=body_clr, linespacing=1.25)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=title_sz, fontweight="bold", color=title_clr)

    def arrow(x1, y1, x2, y2, color=SLATE, rad=0.0):
        arr = FancyArrowPatch((x1, y1), (x2, y2),
                              arrowstyle="-|>,head_length=7,head_width=4.5",
                              color=color, linewidth=2.0,
                              connectionstyle=f"arc3,rad={rad}")
        ax.add_patch(arr)

    # 1. Input Query
    box(0.15, 0.90, 2.20, 1.80, "User Query (x)",
        "Prompt (≤1,024 tok train,\n≤2,048 tok eval)\n+ 13 model options",
        "#F3F4F6", SLATE, title_clr=CHARCOAL)

    # 2A. Kev Path (Top)
    box(2.90, 1.98, 4.15, 1.42, "Kev Decision Model (0.8B / 4B / 9B)",
        "Frozen Qwen 3.5 + LoRA (r=16, α=32)\n+ PointerHead (d_p=256) dot-product logits",
        "#ECFEFF", TEAL, title_clr=TEAL, lw=2.3)

    # 2B. Qwen Path (Bottom)
    box(2.90, 0.22, 4.15, 1.42, "Qwen 3.5 LM Baseline (0.8B / 4B / 9B)",
        "Frozen Qwen 3.5 + LoRA (r=16, α=32)\nNext-token LM logits over labels A–M",
        "#FFF7ED", ORANGE, title_clr=ORANGE, lw=2.3)

    # 3. Soft-target Training & Temp Calibration
    box(7.60, 0.70, 3.05, 2.22, "Training & Calibration",
        "Soft-Target Cost-Sensitive CE\n(β=20, 9,193 records)\n\nTemp Scaling (N=500 cal)\n+ Masking (12 OOD models)",
        GOLD_LIGHT, GOLD_DARK, title_clr=CHARCOAL, lw=2.2)

    # 4. Decision Policy & Output
    box(11.18, 0.70, 3.08, 2.22, "Inference Decision Policy",
        "1. Calibrated ArgMax\n2. Cost-Utility: p_m − μ·c_m\n   (503 μ swept on N=715 dev)\n3. Tier Gate (cheap ≤$0.01)\n→ Route to 1 of 13 LLMs",
        "#F0FDF4", GREEN, title_clr=GREEN, lw=2.2)

    # Arrows
    arrow(2.40, 2.15, 2.85, 2.68, TEAL)
    arrow(2.40, 1.45, 2.85, 0.92, ORANGE)
    arrow(7.10, 2.68, 7.55, 2.12, TEAL)
    arrow(7.10, 0.92, 7.55, 1.52, ORANGE)
    arrow(10.70, 1.81, 11.13, 1.81, CHARCOAL)

    # Clean top title well above boxes
    ax.text(7.2, 3.82, "Single-Pass Routing Pipeline (Offline Evaluation on LLMRouterBench — Zero Downstream Calls)",
            ha="center", va="center", fontsize=12.0, fontweight="bold", color=NAVY)

    fig.tight_layout(pad=0.15)
    fig.savefig(OUT_DIR / "fig1_architecture.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_dataset():
    """Horizontal two-panel benchmark composition: Query Counts + Solvability."""
    benchmarks = [
        ("SimpleQA", 4326, 84.3, False, False),
        ("MMLU-Pro", 2999, 95.0, False, False),
        ("HLE", 2158, 51.0, False, False),
        ("LiveCodeBench", 1055, 92.0, False, False),
        ("ArenaHard", 749, 97.7, False, False),
        ("SWE-Bench*", 500, 64.4, False, True),
        ("GPQA", 198, 97.0, False, False),
        ("LiveMathBench", 121, 84.3, False, False),
        ("AIME", 60, 96.7, False, False),
        ("τ²-Bench (OOD)", 278, 93.5, True, False),
    ]
    # Reverse so SimpleQA is at top
    benchmarks = benchmarks[::-1]
    names = [b[0] for b in benchmarks]
    counts = [b[1] for b in benchmarks]
    solv = [b[2] for b in benchmarks]
    is_ood = [b[3] for b in benchmarks]
    is_swe = [b[4] for b in benchmarks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 6.2), sharey=True,
                                   gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.08})
    y = np.arange(len(names))

    colors1 = [ORANGE if ood else (GOLD_DARK if swe else TEAL)
               for ood, swe in zip(is_ood, is_swe)]
    bars1 = ax1.barh(y, counts, color=colors1, height=0.68, edgecolor="none")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=11.5, fontweight="bold", color=CHARCOAL)
    ax1.set_xlabel("Total Queries", fontsize=11.5, fontweight="bold", color=CHARCOAL)
    ax1.set_title("Benchmark Size (N = 12,444)", fontsize=12.5, fontweight="bold", color=CHARCOAL, pad=8)
    ax1.set_xlim(0, 5200)
    ax1.grid(axis="x", color=GRID_CLR, linestyle="--", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for bar, c in zip(bars1, counts):
        ax1.text(c + 75, bar.get_y() + bar.get_height() / 2, f"{c:,}",
                 va="center", ha="left", fontsize=10.5, fontweight="bold", color=CHARCOAL)

    # Separator line above OOD
    ax1.axhline(0.5, color=SLATE, linestyle=":", linewidth=1.2)
    ax2.axhline(0.5, color=SLATE, linestyle=":", linewidth=1.2)

    colors2 = [ORANGE if ood else (RED if s < 65 else NAVY)
               for ood, s in zip(is_ood, solv)]
    bars2 = ax2.barh(y, solv, color=colors2, height=0.68, alpha=0.88)
    ax2.set_xlabel("Any-Model Solvability (%)", fontsize=11.5, fontweight="bold", color=CHARCOAL)
    ax2.set_title("Oracle Upper Bound", fontsize=12.5, fontweight="bold", color=CHARCOAL, pad=8)
    ax2.set_xlim(0, 118)
    ax2.grid(axis="x", color=GRID_CLR, linestyle="--", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, s in zip(bars2, solv):
        ax2.text(s + 2.0, bar.get_y() + bar.get_height() / 2, f"{s:.1f}%",
                 va="center", ha="left", fontsize=10.5, fontweight="bold", color=CHARCOAL)

    # Legend / footnote
    legend_handles = [
        mpatches.Patch(color=TEAL, label="In-Distribution (ID)"),
        mpatches.Patch(color=GOLD_DARK, label="*SWE-Bench (>1,024 tok dropped in train)"),
        mpatches.Patch(color=ORANGE, label="Out-of-Distribution (OOD)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2, frameon=False,
               fontsize=9.8, bbox_to_anchor=(0.52, -0.04))

    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(OUT_DIR / "fig2_dataset_composition.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_compute():
    """Two-panel compute comparison: Peak VRAM (Proposal vs Actual) & Training Time."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9),
                                   gridspec_kw={"width_ratios": [1.0, 1.22], "wspace": 0.28})

    # Panel A: Peak VRAM (GB) — Proposed 9B vs Measured Runs
    labels_vram = ["Proposed\n9B Est.", "Qwen 9B\n(A100)", "Qwen 4B\n(A100)", "Kev 0.8B\n(5080)", "Qwen 0.8B\n(A100)"]
    vals_vram = [44.0, 20.08, 10.19, 3.92, 2.22]
    clrs_vram = [MUTED, ORANGE, "#EA580C", TEAL, "#FB923C"]
    x1 = np.arange(len(labels_vram))
    b1 = ax1.bar(x1, vals_vram, color=clrs_vram, width=0.58, edgecolor="none")
    ax1.axhline(48.0, color=RED, linestyle="--", linewidth=1.2, label="A40 Limit (48 GB)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels_vram, fontsize=9.0, fontweight="bold", color=CHARCOAL)
    ax1.set_ylabel("Peak GPU Memory (GB)", fontsize=10.5, fontweight="bold", color=CHARCOAL)
    ax1.set_title("Peak VRAM: Estimate vs. Actual", fontsize=11.5, fontweight="bold", color=CHARCOAL, pad=8)
    ax1.set_ylim(0, 54)
    ax1.grid(axis="y", color=GRID_CLR, linestyle="--", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white")
    for bar, v in zip(b1, vals_vram):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}",
                 ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=CHARCOAL)

    # Panel B: Wall-Clock Training Time (hours)
    labels_hr = ["Prop. 9B\n(1 ep est.)", "Kev 0.8B\n(1 ep)", "Qwen 0.8B\n(3 ep)",
                 "Qwen 4B\n(3 ep)", "Qwen 9B\n(3 ep)", "Kev 4B/9B\n(3 ep*)"]
    vals_hr = [2.50, 1.75, 5.35, 7.29, 7.35, 9.67]
    lbl_hr  = ["2.5h", "1.8h", "5.4h", "7.3h", "7.4h", "9.7h"]
    clrs_hr = [MUTED, TEAL, "#FB923C", "#EA580C", ORANGE, NAVY]
    x2 = np.arange(len(labels_hr))
    b2 = ax2.bar(x2, vals_hr, color=clrs_hr, width=0.58)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_hr, fontsize=8.8, fontweight="bold", color=CHARCOAL)
    ax2.set_ylabel("Wall-Clock Time (Hours)", fontsize=10.5, fontweight="bold", color=CHARCOAL)
    ax2.set_title("Training Time (batch=1, accum=8)", fontsize=11.5, fontweight="bold", color=CHARCOAL, pad=8)
    ax2.set_ylim(0, 11.4)
    ax2.grid(axis="y", color=GRID_CLR, linestyle="--", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, v, txt in zip(b2, vals_hr, lbl_hr):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.25, txt,
                 ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=CHARCOAL)
    ax2.text(0.02, 0.96, "A100 80GB (Kev 0.8B: RTX 5080)\n*Includes cal + eval", transform=ax2.transAxes,
             ha="left", va="top", fontsize=8.2, color=SLATE, style="italic")

    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.18, wspace=0.26)
    fig.savefig(OUT_DIR / "fig3_compute_profile.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_12model_comparison():
    """All 12 models ID Test Accuracy comparison (Kev vs Qwen, Base vs Fine-Tuned)."""
    groups = ["0.8B", "4B", "9B"]
    kev_base = [45.75, 43.61, 45.01]
    kev_ft   = [56.72, 56.14, 56.31]   # 0.8B is 1-ep historical; 4B/9B are 3-ep
    qwen_base = [38.09, 44.27, 42.29]
    qwen_ft   = [55.89, 56.554, 57.71]  # all 3-ep

    x = np.arange(len(groups))
    w = 0.19

    fig, ax = plt.subplots(figsize=(7.4, 4.9))
    b1 = ax.bar(x - 1.5 * w, kev_base,  w, label="Kev Base",       color="#99F6E4", edgecolor=TEAL, linewidth=1.2)
    b2 = ax.bar(x - 0.5 * w, kev_ft,    w, label="Kev Fine-Tuned", color=TEAL,      edgecolor=TEAL, linewidth=1.0)
    b3 = ax.bar(x + 0.5 * w, qwen_base, w, label="Qwen Base",      color="#FED7AA", edgecolor=ORANGE, linewidth=1.2)
    b4 = ax.bar(x + 1.5 * w, qwen_ft,   w, label="Qwen Fine-Tuned",color=ORANGE,    edgecolor=ORANGE, linewidth=1.0)

    # Fixed single-model reference lines
    ax.axhline(53.42, color=NAVY, linestyle="--", linewidth=1.6, label="Fixed Qwen 235B (53.42%, $0.0008)")
    ax.axhline(56.55, color=GREEN, linestyle=":", linewidth=1.8, label="Fixed GPT-5 (56.55%, $0.0293)")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.55, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=CHARCOAL,
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.8), zorder=6)

    ax.set_xticks(x)
    ax.set_xticklabels(["0.8B Params\n(Kev FT = 1 ep*)", "4B Params\n(3 epochs)", "9B Params\n(3 epochs)"],
                       fontsize=11, fontweight="bold", color=CHARCOAL)
    ax.set_ylabel("ID Test Routing Accuracy (%)", fontsize=11.5, fontweight="bold", color=CHARCOAL)
    ax.set_title("All 12 Models: ArgMax ID Accuracy (N = 1,213)", fontsize=12.5, fontweight="bold", color=CHARCOAL, pad=10)
    ax.set_ylim(30, 65.5)
    ax.grid(axis="y", color=GRID_CLR, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", ncol=2, fontsize=8.7, frameon=True, facecolor="white", framealpha=0.95)

    fig.tight_layout(pad=0.25)
    fig.savefig(OUT_DIR / "fig4_12model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5_pareto_frontier():
    """ID Test Accuracy vs Recorded Downstream Cost (log scale): Fixed Models + Kev Curves + Qwen Points."""
    fixed = pd.read_csv(ROOT / "outputs/analysis/kev-routing-2026-11-10/fixed_baselines.csv")
    fixed_id = fixed[fixed["split"] == "test_id"]

    pol = pd.read_csv(ROOT / "outputs/analysis/kev-routing-2026-11-10/policy_results.csv")
    kev4_curve = pol[(pol["split"] == "test_id") & (pol["model"] == "4b") & (pol["policy"] == "dev_selected")].sort_values("cost_per_query")
    kev9_curve = pol[(pol["split"] == "test_id") & (pol["model"] == "9b") & (pol["policy"] == "dev_selected")].sort_values("cost_per_query")

    fig, ax = plt.subplots(figsize=(7.4, 4.9))

    # Plot 13 fixed models
    ax.scatter(fixed_id["cost_per_query"], fixed_id["accuracy_pct"],
               marker="x", s=65, color="#374151", linewidths=1.8, zorder=4, label="Fixed Single Models (13)")

    # Label key fixed models cleanly (avoiding overlap)
    label_offsets = {
        "qwen3-235b-a22b-2507": ("Qwen 235B", (6, 5), NAVY, True),
        "gpt-5": ("GPT-5", (-12, -16), GREEN, True),
        "gemini-2.5-pro": ("Gemini 2.5 Pro", (-48, 8), CHARCOAL, True),
        "deepseek-v3-0324": ("DeepSeek V3", (5, -4), SLATE, False),
        "deepseek-v3.1-terminus": ("DS V3.1", (5, -2), SLATE, False),
        "kimi-k2-0905": ("Kimi K2", (5, 3), SLATE, False),
        "gpt-5-chat": ("GPT-5-Chat", (5, -3), SLATE, False),
        "qwen3-235b-a22b-thinking-2507": ("Qwen 235B Think", (-32, 6), SLATE, False),
        "deepseek-r1-0528": ("DeepSeek R1", (5, -3), SLATE, False),
        "claude-sonnet-4": ("Claude Sonnet 4", (5, -3), SLATE, False),
        "intern-s1": ("Intern-S1", (5, -2), SLATE, False),
        "gemini-2.5-flash": ("Gemini Flash", (5, -10), SLATE, False),
        "glm-4.6": ("GLM-4.6", (5, -3), SLATE, False),
    }
    for _, row in fixed_id.iterrows():
        m = row["model"]
        if m in label_offsets:
            txt, (dx, dy), clr, bold = label_offsets[m]
            ax.annotate(txt, (row["cost_per_query"], row["accuracy_pct"]),
                        xytext=(dx, dy), textcoords="offset points",
                        fontsize=8.3 if not bold else 9.0,
                        fontweight="bold" if bold else "normal",
                        color=clr)

    # Kev 4B & 9B dev-selected curves
    ax.plot(kev4_curve["cost_per_query"], kev4_curve["accuracy_pct"],
            "-o", color=TEAL, linewidth=2.2, markersize=6.5, zorder=5, label="Kev 4B (Dev-Selected Budgets)")
    ax.plot(kev9_curve["cost_per_query"], kev9_curve["accuracy_pct"],
            "-s", color=NAVY, linewidth=2.4, markersize=6.8, zorder=6, label="Kev 9B (Dev-Selected Budgets)")

    # Qwen FT argmax operating points
    qwen_pts = [
        ("Qwen 9B FT", 0.01083, 57.71, (-58, 7)),
        ("Qwen 4B FT", 0.01082, 56.55, (-68, -2)),
        ("Qwen 0.8B FT", 0.01128, 55.89, (7, -8)),
    ]
    ax.scatter([p[1] for p in qwen_pts], [p[2] for p in qwen_pts],
               marker="D", s=68, color=ORANGE, edgecolor="white", linewidth=0.9, zorder=7,
               label="Qwen 3.5 FT (ArgMax)")
    for lbl, cx, cy, (dx, dy) in qwen_pts:
        ax.annotate(lbl, (cx, cy), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.6, fontweight="bold", color=ORANGE)

    # Historical Kev 0.8B FT point
    ax.scatter([0.01447], [56.72], marker="^", s=75, color=GOLD_DARK, edgecolor="white",
               linewidth=0.8, zorder=7, label="Kev 0.8B FT (1 ep*)")
    ax.annotate("Kev 0.8B FT*", (0.01447, 56.72), xytext=(4, 7), textcoords="offset points",
                fontsize=8.4, fontweight="bold", color=GOLD_DARK)

    # Annotate $0.005 budget point on Kev 9B
    r9_005 = kev9_curve[kev9_curve["budget"] == 0.005].iloc[0]
    ax.annotate("$0.005\nbudget", (r9_005["cost_per_query"], r9_005["accuracy_pct"]),
                xytext=(0, 8), textcoords="offset points", ha="center",
                fontsize=8.0, fontweight="bold", color=NAVY)

    ax.set_xscale("log")
    ax.set_xlim(0.00058, 0.088)
    ax.set_ylim(35.5, 61.2)
    ax.set_xlabel("Mean Recorded ID Downstream Cost per Query (USD, log scale)", fontsize=10.5, fontweight="bold", color=CHARCOAL)
    ax.set_ylabel("ID Test Routing Accuracy (%)", fontsize=11.0, fontweight="bold", color=CHARCOAL)
    ax.set_title("ID Cost-Accuracy Trade-Off vs. Fixed Baselines", fontsize=12.5, fontweight="bold", color=CHARCOAL, pad=10)
    ax.grid(True, which="major", color=GRID_CLR, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.95)

    fig.tight_layout(pad=0.25)
    fig.savefig(OUT_DIR / "fig5_pareto_frontier.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_dataset()
    make_fig3_compute()
    make_fig4_12model_comparison()
    make_fig5_pareto_frontier()
    print("Generated all 5 poster figures in:", OUT_DIR)
