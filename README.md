# KevRouter: Comparing Decision Models with LLMs for the Model Routing Task

Blake DeHaas, Abhinav Dugar — *AI Engineering, University of Colorado Boulder, Fall 2026*

📄 Final Poster: [poster/KevRouter_Poster_Final.pdf](poster/KevRouter_Poster_Final.pdf)

AI Use Disclosure: AI tools, including ChatGPT and Google Antigravity, were used in collaboration throughout all parts of this project.

---

## What We Built

![Single-Pass Routing Pipeline](poster/figures/fig1_architecture.png)

### System Design (12 Routers)
- Two Families × 3 Sizes: Compared Kev (PointerHead) vs. Qwen 3.5 (LM logits A–M) at 0.8B, 4B, and 9B — base & 3-epoch LoRA (r=16, α=32).
- Cost-Sensitive Targets: Trained with soft-target CE favoring the cheapest correct LLM.
- Post-Hoc Cost Control: Fitted temperature T (N=500) and swept 503 μ values on dev (N=715) for argmax & cost-utility routing.

### Proposal Follow-Through & Pivots
- Delivered 12 Models: Full LoRA fine-tuning, Pareto frontier sweep of Kev, and fixed-model comparisons.
- Simpler Cost Objective: Used soft-target CE + post-hoc μ sweep instead of custom expected-cost loss (no retraining per budget).
- Offline Reproducibility: Replaced Opik with SHA-256 data manifests & JSON logs for CU Alpine HPC.

---

## Dataset

- 12,444 Total Queries (LLMRouterBench) · 13 LLMs Action Space ($0.002–$0.250/q) · 8 ID + 2 OOD Benchmarks (SWE & τ² unseen) · 9,193 Train Queries (≤1,024-tok filter)

![Benchmark Size and Any-Model Upper Bound](poster/figures/fig2_dataset_composition.png)

| Split | Queries | Role |
| :--- | ---: | :--- |
| Train (8 ID) | 9,193 | LoRA training (≤1,024 tok) |
| Val (Cal / Dev) | 500 / 715 | Temp T* / μ budget sweep |
| Test (Primary) | 1,213\* | Held-out eval (incl. 52 SWE) |
| Test (τ² OOD) | 278 | Agentic transfer (12 LLMs) |

### Key Dataset Properties
- 2 OOD Benchmarks: 1,024-tok train filter keeps 94.6% of prompts intact, leaving long-context SWE-Bench & τ²-Bench unseen.
- Zero Leakage Splits: Doubly stratified by benchmark and optimal model, calibration (500) & dev (715) are disjoint.
- Tough Single Baseline: Qwen 235B is cheapest-correct fixed model on 48% of queries ($0.0008/q).

---

## Compute

| Model | Peak VRAM (FT) | 3-Epoch Train | Latency |
| :--- | ---: | ---: | ---: |
| Kev 0.8B\* | 2.33 GB | 3.47 h | 52.8 ms |
| Kev 4B | 10.32 GB | 9.42 h | 132.1 ms |
| Kev 9B | 18.19 GB | 9.26 h | 142.2 ms |
| Qwen 0.8B | 2.22 GB | 5.35 h | 74.6 ms |
| Qwen 4B | 10.19 GB | 7.29 h | 104.1 ms |
| Qwen 9B | 20.08 GB | 7.35 h | 118.7 ms |
| Proposal Est. (9B) | 44.00 GB | 7.5 h | N/A |

![Peak VRAM and 3-Epoch Train Time](poster/figures/fig3_compute_profile.png)

### Compute Takeaways
- VRAM Cut 2× from Estimate: Gradient checkpointing + logits_to_keep=1 cut 9B VRAM from 44 to 18.2–20.1 GB (A100 80GB).
- Batch-1 Bottleneck: Unpadded batch=1 is memory-bound, so 4B & 9B tied (Qwen 7.3/7.4h and Kev 9.4/9.3h).
- Fast Routing: Routing adds ~53–142 ms to inference

---

## Results

![All 12 Models: ArgMax Test Accuracy (N = 1,213)](poster/figures/fig4_12model_comparison.png)

![Accuracy vs. Downstream Cost Trade-Off](poster/figures/fig5_pareto_frontier.png)

| Model (3-Epoch FT) | Test Acc | Δ Base | Cost/q | τ² OOD |
| :--- | ---: | ---: | ---: | ---: |
| Qwen 9B FT | 57.7% | +15.4 pp | $0.0108 | 48.9% |
| Kev 0.8B FT | 56.6% | +11.1 pp | $0.0117 | 36.3% |
| Qwen 4B FT | 56.6% | +12.3 pp | $0.0108 | 39.2% |
| Kev 9B FT | 56.3% | +11.3 pp | $0.0112 | 38.1% |
| Kev 4B FT | 56.1% | +12.5 pp | $0.0112 | 37.8% |
| Qwen 0.8B FT | 55.9% | +17.8 pp | $0.0113 | 61.5%† |
| Fixed Qwen 235B | 53.4% | baseline | $0.0008 | 40.3% |
| Fixed GPT-5 / Gemini | 56.6 / 58.4% | flagship | $0.029 / .060 | 70.1 / 43.2% |

### Key Findings
- Fine-Tuning Wins (+11–18 pp): Every router improves significantly
- Qwen 9B Best Router, Smaller Kev 0.8B Competitive: Qwen 9B gains +1.1pp vs. Kev 0.8B, with -$0.0009 cost savings/q, Kev 0.8B good option in compute-constrained applications where parameter size matters
- Cost Trade-Off: Kev 0.8B matches fixed GPT-5 at ~60% lower cost & beats Fixed Qwen 235B, but Fixed Qwen 235B dominates cost at $0.0008/q.

---

## How to Use this Repository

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
