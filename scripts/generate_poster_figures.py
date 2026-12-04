#!/usr/bin/env python3
"""Generate clean, high-readability 300-DPI figures in strict CU Boulder colors (Black, Gold, Gray, White)."""
from pathlib import Path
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

# Strict Unified CU Boulder Palette (ONLY Black, Gold, Grays, White)
BLACK      = "#000000"
CHARCOAL   = "#222222"
DARK_GRAY  = "#565A5C"   # CU Dark Gray
MID_GRAY   = "#888B8D"   # CU Light/Mid Gray
LIGHT_GRAY = "#D6D8DA"
GRID_GRAY  = "#E2E4E6"
GOLD       = "#CFB87C"   # Official CU Boulder Gold
GOLD_LIGHT = "#E6D8B3"   # Soft CU Gold tint (for Base vs FT distinction)
GOLD_DEEP  = "#A58A43"   # Darker Gold line for high contrast on white
WHITE      = "#FFFFFF"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Calibri", "DejaVu Sans", "Arial"],
    "text.color": BLACK,
    "axes.labelcolor": BLACK,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "axes.edgecolor": BLACK,
    "axes.linewidth": 1.2,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "savefig.dpi": 300,
})


def make_fig1_architecture():
    """Clean, high-contrast CU Gold & Black architecture schematic for What We Built."""
    fig, ax = plt.subplots(figsize=(14.4, 4.0))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc=GOLD, ec=BLACK, lw=2.2, title_sz=15.0, body_sz=12.5):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                fontsize=title_sz, fontweight="bold", color=BLACK)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=body_sz, color=BLACK, linespacing=1.25)

    def arrow(x1, y1, x2, y2):
        arr = FancyArrowPatch((x1, y1), (x2, y2),
                              arrowstyle="-|>,head_length=8,head_width=5",
                              color=BLACK, linewidth=2.4)
        ax.add_patch(arr)

    # 1. Input
    box(0.15, 0.90, 2.25, 1.85, "User Query (x)",
        "Prompt + 13 options\n≤1,024 tok (train)",
        fc=GOLD)

    # 2A. Kev Path
    box(2.95, 2.02, 4.10, 1.45, "Kev Decision Model",
        "Qwen 3.5 (0.8B / 4B / 9B) + LoRA\nPointerHead (d=256) logits",
        fc=GOLD)

    # 2B. Qwen Path
    box(2.95, 0.22, 4.10, 1.45, "Qwen 3.5 LM Baseline",
        "Qwen 3.5 (0.8B / 4B / 9B) + LoRA\nNext-token logits (labels A–M)",
        fc=GOLD)

    # 3. Training & Calibration
    box(7.60, 0.68, 3.05, 2.30, "Training & Calibration",
        "Soft-Target Cost CE\n(β=20, 3 epochs)\n\nTemp Scaling (N=500)\n+ OOD Masking",
        fc=GOLD)

    # 4. Decision Policy
    box(11.20, 0.68, 3.05, 2.30, "Routing Decision",
        "1. Calibrated ArgMax\n2. Cost-Utility:\n    p_m − μ · c_m\n→ Dispatch to 1 of 13",
        fc=GOLD)

    arrow(2.46, 2.15, 2.89, 2.72)
    arrow(2.46, 1.45, 2.89, 0.92)
    arrow(7.11, 2.72, 7.54, 2.12)
    arrow(7.11, 0.92, 7.54, 1.52)
    arrow(10.71, 1.83, 11.14, 1.83)

    ax.text(7.2, 3.82, "Single-Pass Routing Pipeline (Offline Evaluation on LLMRouterBench)",
            ha="center", va="center", fontsize=14.0, fontweight="bold", color=BLACK)

    fig.tight_layout(pad=0.15)
    fig.savefig(OUT_DIR / "fig1_architecture.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_dataset():
    """Clean 8 ID vs 2 OOD (SWE-Bench + tau2-Bench) composition & solvability chart."""
    benchmarks = [
        # 8 Trained In-Distribution Benchmarks
        ("SimpleQA",        4326, 84.3, False),
        ("MMLU-Pro",        2999, 95.0, False),
        ("HLE",             2158, 51.0, False),
        ("LiveCodeBench",   1055, 92.0, False),
        ("ArenaHard",        749, 97.7, False),
        ("GPQA",             198, 97.0, False),
        ("LiveMathBench",    121, 84.3, False),
        ("AIME",              60, 96.7, False),
        # 2 Unseen / OOD Benchmarks (SWE-Bench excluded from training by 1,024-tok filter)
        ("SWE-Bench (OOD)",  500, 64.4, True),
        ("τ²-Bench (OOD)",   278, 93.5, True),
    ]
    benchmarks = benchmarks[::-1]
    names  = [b[0] for b in benchmarks]
    counts = [b[1] for b in benchmarks]
    solv   = [b[2] for b in benchmarks]
    is_ood = [b[3] for b in benchmarks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 6.4), sharey=True,
                                   gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.08})
    y = np.arange(len(names))

    c1 = [GOLD if ood else CHARCOAL for ood in is_ood]
    ec1 = [BLACK if ood else CHARCOAL for ood in is_ood]
    b1 = ax1.barh(y, counts, color=c1, edgecolor=ec1, linewidth=1.2, height=0.68)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=12.5, fontweight="bold", color=BLACK)
    ax1.set_xlabel("Total Queries", fontsize=12.5, fontweight="bold", color=BLACK)
    ax1.set_title("Benchmark Size (N = 12,444)", fontsize=14.0, fontweight="bold", color=BLACK, pad=10)
    ax1.set_xlim(0, 5400)
    ax1.tick_params(axis="x", labelsize=11.0, colors=BLACK)
    ax1.grid(axis="x", color=GRID_GRAY, linestyle="--", linewidth=0.9)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for bar, c in zip(b1, counts):
        ax1.text(c + 85, bar.get_y() + bar.get_height() / 2, f"{c:,}",
                 va="center", ha="left", fontsize=11.5, fontweight="bold", color=BLACK)

    # Clear divider between 8 ID and 2 OOD benchmarks (between index 1 and 2)
    ax1.axhline(1.5, color=BLACK, linestyle="--", linewidth=1.5)
    ax2.axhline(1.5, color=BLACK, linestyle="--", linewidth=1.5)

    c2 = [GOLD if ood else DARK_GRAY for ood in is_ood]
    ec2 = [BLACK if ood else DARK_GRAY for ood in is_ood]
    b2 = ax2.barh(y, solv, color=c2, edgecolor=ec2, linewidth=1.2, height=0.68)
    ax2.set_xlabel("Oracle Solvability (%)", fontsize=12.5, fontweight="bold", color=BLACK)
    ax2.set_title("Any-Model Upper Bound", fontsize=14.0, fontweight="bold", color=BLACK, pad=10)
    ax2.set_xlim(0, 122)
    ax2.tick_params(axis="x", labelsize=11.0, colors=BLACK)
    ax2.grid(axis="x", color=GRID_GRAY, linestyle="--", linewidth=0.9)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, s in zip(b2, solv):
        ax2.text(s + 2.2, bar.get_y() + bar.get_height() / 2, f"{s:.1f}%",
                 va="center", ha="left", fontsize=11.5, fontweight="bold", color=BLACK)

    legend_handles = [
        mpatches.Patch(facecolor=CHARCOAL, edgecolor=CHARCOAL, label="Trained In-Distribution (8 benchmarks)"),
        mpatches.Patch(facecolor=GOLD, edgecolor=BLACK, linewidth=1.2, label="Out-of-Distribution / Unseen in Training (2 benchmarks)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=1, frameon=True,
               facecolor=WHITE, edgecolor=BLACK, fontsize=11.2, bbox_to_anchor=(0.54, -0.06))

    fig.subplots_adjust(left=0.25, right=0.98, top=0.91, bottom=0.14, wspace=0.08)
    fig.savefig(OUT_DIR / "fig2_dataset_composition.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_compute():
    """Clean CU Boulder Black/Gold/Gray compute comparison across all 6 FT models: VRAM & Pure Train Time."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.15),
                                   gridspec_kw={"width_ratios": [1.0, 1.05], "wspace": 0.24})

    # Panel A: Peak VRAM (GB) — Proposal Est. vs All 6 Fine-Tuned Models
    labels_vram = ["Prop.\n9B Est.", "Qwen\n9B", "Kev\n9B", "Kev\n4B", "Qwen\n4B", "Kev\n0.8B*", "Qwen\n0.8B"]
    vals_vram = [44.0, 20.08, 18.19, 10.32, 10.19, 2.33, 2.22]
    clrs_vram = [LIGHT_GRAY, CHARCOAL, GOLD, GOLD, DARK_GRAY, GOLD, MID_GRAY]
    x1 = np.arange(len(labels_vram))
    b1 = ax1.bar(x1, vals_vram, color=clrs_vram, edgecolor=BLACK, linewidth=1.2, width=0.62)
    ax1.axhline(48.0, color=BLACK, linestyle="--", linewidth=1.5, label="A40 Limit (48 GB)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels_vram, fontsize=9.8, fontweight="bold", color=BLACK)
    ax1.set_ylabel("Peak GPU Memory (GB)", fontsize=12.0, fontweight="bold", color=BLACK)
    ax1.set_title("Peak VRAM: Estimate vs. All 6 FT Models", fontsize=13.0, fontweight="bold", color=BLACK, pad=10)
    ax1.set_ylim(0, 55)
    ax1.tick_params(axis="y", labelsize=11.0, colors=BLACK)
    ax1.grid(axis="y", color=GRID_GRAY, linestyle="--", linewidth=0.9)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=9.8, frameon=True, facecolor=WHITE, edgecolor=BLACK)
    for bar, v in zip(b1, vals_vram):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f}",
                 ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=BLACK,
                 bbox=dict(facecolor=WHITE, alpha=0.90, edgecolor="none", pad=0.5), zorder=6)

    # Panel B: Pure 3-Epoch Training Time (hours) across All 6 FT Models
    labels_hr = ["Prop. 9B\n(1 ep)", "Kev\n0.8B*", "Qwen\n0.8B", "Qwen\n4B", "Qwen\n9B", "Kev\n9B", "Kev\n4B"]
    vals_hr = [2.50, 3.47, 5.35, 7.29, 7.35, 9.26, 9.42]
    lbl_hr  = ["2.5h", "3.5h", "5.4h", "7.3h", "7.4h", "9.3h", "9.4h"]
    clrs_hr = [LIGHT_GRAY, GOLD, MID_GRAY, DARK_GRAY, CHARCOAL, GOLD, GOLD]
    x2 = np.arange(len(labels_hr))
    b2 = ax2.bar(x2, vals_hr, color=clrs_hr, edgecolor=BLACK, linewidth=1.2, width=0.62)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_hr, fontsize=9.8, fontweight="bold", color=BLACK)
    ax2.set_ylabel("Pure Training Time (Hours)", fontsize=12.0, fontweight="bold", color=BLACK)
    ax2.set_title("3-Epoch Train Time (batch=1, accum=8)", fontsize=13.0, fontweight="bold", color=BLACK, pad=10)
    ax2.set_ylim(0, 11.4)
    ax2.tick_params(axis="y", labelsize=11.0, colors=BLACK)
    ax2.grid(axis="y", color=GRID_GRAY, linestyle="--", linewidth=0.9)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, v, txt in zip(b2, vals_hr, lbl_hr):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.25, txt,
                 ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=BLACK)
    ax2.text(0.03, 0.96, "Gold = Kev   |   Gray/Black = Qwen\n*Kev 0.8B on RTX 5080; others A100", transform=ax2.transAxes,
             ha="left", va="top", fontsize=9.4, fontweight="bold", color=BLACK,
             bbox=dict(facecolor=WHITE, edgecolor=BLACK, linewidth=0.8, pad=3.0))

    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.18, wspace=0.24)
    fig.savefig(OUT_DIR / "fig3_compute_profile.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_12model_comparison():
    """All 12 models ArgMax Test Accuracy in pure CU Boulder Black/Gold/Gray."""
    groups = ["0.8B\n(3 epochs)", "4B\n(3 epochs)", "9B\n(3 epochs)"]
    kev_base  = [45.59, 43.61, 45.01]
    kev_ft    = [56.64, 56.14, 56.31]
    qwen_base = [38.09, 44.27, 42.29]
    qwen_ft   = [55.89, 56.554, 57.71]

    x = np.arange(len(groups))
    w = 0.19

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    b1 = ax.bar(x - 1.5 * w, kev_base,  w, label="Kev Base",       color=GOLD_LIGHT, edgecolor=BLACK, linewidth=1.2)
    b2 = ax.bar(x - 0.5 * w, kev_ft,    w, label="Kev Fine-Tuned", color=GOLD,       edgecolor=BLACK, linewidth=1.3)
    b3 = ax.bar(x + 0.5 * w, qwen_base, w, label="Qwen Base",      color=LIGHT_GRAY, edgecolor=BLACK, linewidth=1.2)
    b4 = ax.bar(x + 1.5 * w, qwen_ft,   w, label="Qwen Fine-Tuned",color=CHARCOAL,   edgecolor=BLACK, linewidth=1.2)

    ax.axhline(53.42, color=DARK_GRAY, linestyle="--", linewidth=2.0, label="Fixed Qwen 235B (53.4%, $0.0008)")
    ax.axhline(56.55, color=BLACK,     linestyle=":",  linewidth=2.2, label="Fixed GPT-5 (56.6%, $0.0293)")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.65, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=BLACK,
                    bbox=dict(facecolor=WHITE, alpha=0.90, edgecolor="none", pad=0.8), zorder=6)

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=12.5, fontweight="bold", color=BLACK)
    ax.set_ylabel("Routing Accuracy (%)", fontsize=12.5, fontweight="bold", color=BLACK)
    ax.set_title("All 12 Models: ArgMax Test Accuracy (N = 1,213)", fontsize=14.0, fontweight="bold", color=BLACK, pad=10)
    ax.set_ylim(30, 66.5)
    ax.tick_params(axis="y", labelsize=11.5, colors=BLACK)
    ax.grid(axis="y", color=GRID_GRAY, linestyle="--", linewidth=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", ncol=2, fontsize=9.8, frameon=True, facecolor=WHITE, edgecolor=BLACK)

    fig.tight_layout(pad=0.25)
    fig.savefig(OUT_DIR / "fig4_12model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5_pareto_frontier():
    """Simplified, decluttered CU Boulder Cost-Accuracy Trade-Off plot."""
    fixed = pd.read_csv(ROOT / "outputs/analysis/kev-routing-2026-11-10/fixed_baselines.csv")
    fixed_id = fixed[fixed["split"] == "test_id"]

    pol = pd.read_csv(ROOT / "outputs/analysis/kev-routing-2026-11-10/policy_results.csv")
    kev4_curve = pol[(pol["split"] == "test_id") & (pol["model"] == "4b") & (pol["policy"] == "dev_selected")].sort_values("cost_per_query")
    kev9_curve = pol[(pol["split"] == "test_id") & (pol["model"] == "9b") & (pol["policy"] == "dev_selected")].sort_values("cost_per_query")

    fig, ax = plt.subplots(figsize=(7.4, 5.0))

    # Plot all 13 fixed models cleanly in dark gray
    ax.scatter(fixed_id["cost_per_query"], fixed_id["accuracy_pct"],
               marker="x", s=75, color=DARK_GRAY, linewidths=2.0, zorder=4, label="Fixed Single Models (13)")

    # Label ONLY key landmark fixed models to eliminate clutter!
    key_labels = {
        "qwen3-235b-a22b-2507": ("Qwen 235B", (7, 5), "left"),
        "gpt-5": ("GPT-5", (-14, -18), "left"),
        "gemini-2.5-pro": ("Gemini 2.5 Pro", (-58, 9), "left"),
        "deepseek-v3-0324": ("DeepSeek V3", (7, -4), "left"),
        "qwen3-235b-a22b-thinking-2507": ("Qwen 235B Think", (-38, 7), "left"),
        "claude-sonnet-4": ("Claude Sonnet 4", (-8, -4), "right"),
    }
    for _, row in fixed_id.iterrows():
        m = row["model"]
        if m in key_labels:
            txt, (dx, dy), ha = key_labels[m]
            ax.annotate(txt, (row["cost_per_query"], row["accuracy_pct"]),
                        xytext=(dx, dy), textcoords="offset points", ha=ha,
                        fontsize=10.2, fontweight="bold", color=BLACK)

    # Kev 0.8B, 4B & 9B dev-selected curves in unified CU Gold / Gray / Black
    kev08_costs = [0.00174, 0.00604, 0.01145]
    kev08_accs  = [51.53, 54.16, 56.06]
    ax.plot(kev08_costs, kev08_accs,
            "-^", color=GOLD_DEEP, markerfacecolor=GOLD, markeredgecolor=BLACK,
            linewidth=2.4, markersize=8.0, zorder=5, label="Kev 0.8B (Dev Budgets)")
    ax.plot(kev4_curve["cost_per_query"], kev4_curve["accuracy_pct"],
            "-o", color=MID_GRAY, markerfacecolor=LIGHT_GRAY, markeredgecolor=BLACK,
            linewidth=2.3, markersize=7.2, zorder=5, label="Kev 4B (Dev Budgets)")
    ax.plot(kev9_curve["cost_per_query"], kev9_curve["accuracy_pct"],
            "-s", color=BLACK, markerfacecolor=BLACK, markeredgecolor=BLACK,
            linewidth=2.6, markersize=7.5, zorder=6, label="Kev 9B (Dev Budgets)")

    ax.set_xscale("log")
    ax.set_xlim(0.00058, 0.088)
    ax.set_ylim(35.5, 61.5)
    ax.set_xlabel("Mean Recorded Downstream Cost per Query (USD, log)", fontsize=11.8, fontweight="bold", color=BLACK)
    ax.set_ylabel("Routing Accuracy (%)", fontsize=12.5, fontweight="bold", color=BLACK)
    ax.set_title("Accuracy vs. Downstream Cost Trade-Off", fontsize=14.0, fontweight="bold", color=BLACK, pad=10)
    ax.tick_params(axis="both", labelsize=11.0, colors=BLACK)
    ax.grid(True, which="major", color=GRID_GRAY, linestyle="--", linewidth=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=9.6, frameon=True, facecolor=WHITE, edgecolor=BLACK)

    fig.tight_layout(pad=0.25)
    fig.savefig(OUT_DIR / "fig5_pareto_frontier.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_dataset()
    make_fig3_compute()
    make_fig4_12model_comparison()
    make_fig5_pareto_frontier()
    print("Generated all 5 CU Boulder figures in:", OUT_DIR)
