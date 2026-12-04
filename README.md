# KevRouter: Comparing Decision Models with LLMs for the Model Routing Task

**Blake DeHaas & Abhinav Dugar** — *AI Engineering, University of Colorado Boulder (Fall 2026)*

KevRouter compares a specialized single-pass **decision model** (**Kev**, built on Qwen 3.5 with a learned `PointerHead`) against a **language-model next-token router** (**Qwen 3.5 Base**, scoring candidate labels `A–M`) on **LLMRouterBench** across **13 destination LLMs**, balancing routing accuracy against downstream inference cost.

📄 **Final Poster:** [poster/KevRouter_Poster_Final.pdf](poster/KevRouter_Poster_Final.pdf)

---

## What We Built

![Single-Pass Routing Pipeline](poster/figures/fig1_architecture.png)

### System Design (12 Routers)
- **Two Families × 3 Sizes:** Compared **Kev** (`PointerHead`, `d=256`) vs. **Qwen 3.5** (next-token LM logits `A–M`) at **0.8B, 4B, and 9B** — both base and 3-epoch LoRA (`r=16, α=32`).
- **Cost-Sensitive Targets:** Trained with soft-target cross-entropy favoring the cheapest correct LLM (`β=20`).
- **Post-Hoc Cost Control:** Fitted temperature `T*` (`N=500`) and swept `503` `μ` values on dev (`N=715`) for calibrated argmax and cost-utility (`p_m − μ · c_m`) routing.

### Proposal Follow-Through & Pivots
- **Delivered All 12 Models:** Full LoRA fine-tuning, Pareto frontier sweeps, fixed-model comparisons, and clean GitHub repository.
- **Simpler Cost Objective:** Used soft-target CE + post-hoc `μ` sweep instead of a custom expected-cost loss (no retraining per budget).
- **Offline Reproducibility:** Replaced local Opik server with SHA-256 data manifests & JSON logs for CU Alpine HPC.

---

## Dataset

- **12,444** Total Queries (`LLMRouterBench`) · **13 LLMs** Action Space (`$0.002–$0.250/q`) · **8 ID + 2 OOD** Benchmarks (`SWE & τ² unseen`) · **9,193** Train Queries (`≤1,024-tok filter`)

![Benchmark Size and Any-Model Upper Bound](poster/figures/fig2_dataset_composition.png)

| Split | Queries | Role |
| :--- | ---: | :--- |
| **Train (8 ID)** | 9,193 | LoRA training (`≤1,024` tok) |
| **Val (Cal / Dev)** | 500 / 715 | Temp `T*` / `μ` budget sweep |
| **Test (Primary)** | **1,213\*** | Held-out eval (incl. 52 SWE) |
| **Test (τ² OOD)** | 278 | Agentic transfer (12 LLMs) |

### Key Dataset Properties
- **Why 2 OOD Benchmarks:** The `1,024`-token train filter keeps **94.6%** of prompts intact and drops all **398** SWE-Bench train rows — leaving **SWE-Bench** and **τ²-Bench** unseen during training.
- **Zero Leakage Splits:** Doubly stratified (`seed=42`); calibration (`500`) and dev (`715`) are strictly disjoint.
- **Tough Single Baseline:** `Qwen 235B` is cheapest-correct on **48%** of queries (`$0.0008/q`).

---

## Compute

| Model | Peak VRAM (FT) | Pure 3-Epoch Train | ID Latency (Base → FT) |
| :--- | ---: | ---: | ---: |
| **Kev 0.8B\*** | 2.33 GB | 3.47 h | 52.8 → 70.2 ms |
| **Kev 4B** | 10.32 GB | 9.42 h | 132.1 → 159.9 ms |
| **Kev 9B** | 18.19 GB | 9.26 h | 142.2 → 170.8 ms |
| **Qwen 0.8B** | 2.22 GB | 5.35 h | 74.6 → 96.5 ms |
| **Qwen 4B** | 10.19 GB | 7.29 h | 104.1 → 138.2 ms |
| **Qwen 9B** | 20.08 GB | 7.35 h | 118.7 → 153.5 ms |
| **Proposal Est. (9B)** | **44.00 GB** | **2.50 h (1 ep)** | **Not pre-estimated** |

![Peak VRAM and 3-Epoch Train Time](poster/figures/fig3_compute_profile.png)

### Compute Takeaways
- **VRAM Cut >2×:** Gradient checkpointing + `logits_to_keep=1` cut 9B VRAM from `44` → `18.2–20.1 GB` (A100 80GB).
- **Batch-1 Bottleneck:** Unpadded `batch=1` is memory-bound, so 4B & 9B tied (Qwen `7.3/7.4h`; Kev `9.4/9.3h`).
- **Fast Routing:** Single pass adds `~53–171 ms` (`~1–5%` overhead); `*Kev 0.8B` ran on local RTX 5080.

---

## Results

![All 12 Models: ArgMax Test Accuracy (N = 1,213)](poster/figures/fig4_12model_comparison.png)

![Accuracy vs. Downstream Cost Trade-Off](poster/figures/fig5_pareto_frontier.png)

| Model (3-Epoch FT) | Test Acc | Δ Base | Cost/q | τ² OOD |
| :--- | ---: | ---: | ---: | ---: |
| **Qwen 9B FT** | **57.7%** | +15.4 pp | $0.0108 | 48.9% |
| **Kev 0.8B FT** | **56.6%** | +11.1 pp | $0.0117 | 36.3% |
| **Qwen 4B FT** | 56.6% | +12.3 pp | $0.0108 | 39.2% |
| **Kev 9B FT** | 56.3% | +11.3 pp | $0.0112 | 38.1% |
| **Kev 4B FT** | 56.1% | +12.5 pp | $0.0112 | 37.8% |
| **Qwen 0.8B FT** | 55.9% | +17.8 pp | $0.0113 | 61.5%† |
| **Fixed Qwen 235B** | 53.4% | baseline | $0.0008 | 40.3% |
| **Fixed GPT-5 / Gemini** | 56.6 / 58.4% | flagship | $0.029 / .060 | 70.1 / 43.2% |

*\*Primary test (`N=1,213`) includes 52 unseen SWE-Bench rows (8-bench ID acc for FT models: `57.4–59.5%`). Costs are recorded downstream USD/query. 5,000-resample cluster bootstrap.*

### Key Findings
- **Fine-Tuning Wins (+11–18 pp):** Every router improves sharply; `0.8B` (`56.6%`) matches `4B`/`9B` at `2.3 GB` VRAM & `70 ms`.
- **No Family Winner:** Qwen vs. Kev are tied at `9B` (`+1.4 pp`, `[−0.6, +3.5]`) & `0.8B` (`+0.7 pp`, `[−1.3, +2.8]`).
- **Sharp Cost Trade-Off:** Matches `GPT-5` at `~60%` lower cost & beats `Fixed Qwen` on HLE/Code (`+3.2 pp`), but `Fixed Qwen` dominates `<$0.002/q`. OOD (`†`) is exploratory.

---

## Quickstart & Reproduction

### 1. Environment & Data Preparation
```bash
bash setup_env.sh
source kevrouter_venv/bin/activate

# Download & extract LLMRouterBench (~1.28 GB) and Kev checkpoints
python scripts/download_data.py
python scripts/download_models.py

# Deduplicate, align 13 models, build doubly stratified 80/10/10 splits & exact v3 training partition
python scripts/build_dataset.py
python scripts/prepare_experiment_data.py --output-dir data/experiments/kev_4b_9b_v1
python scripts/prepare_kev_experiment_v3.py
```

### 2. Reproducing Experiments (CU Alpine A100 / Local GPU)
```bash
# Kev 0.8B, 4B & 9B (base, pilot, and 3-epoch fine-tuning + calibration + evaluation)
sbatch scripts/run_kev_experiment_v3.slurm

# Qwen 3.5 0.8B, 4B & 9B next-token router baseline
sbatch scripts/run_qwen_router.slurm

# Post-hoc 503-point mu sweep & paired 5,000-resample query-hash cluster bootstrap
python scripts/analyze_kev_results.py
```

### 3. Reproducing Poster & README Figures
```bash
python scripts/generate_poster_figures.py
```
