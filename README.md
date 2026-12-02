# KevRouter: Comparing Decision Models with LLMs for the Model Routing Task

**Blake DeHaas & Abhinav Dugar** — *CSCI 5942: AI Engineering, University of Colorado Boulder (Fall 2026)*

KevRouter evaluates whether a compact single-pass **decision model** (**Kev**, built on Qwen 3.5 with a learned PointerHead) can outperform a **language-model next-token router** (**Qwen 3.5 Base** scoring candidate labels `A–M`) at routing user queries across **13 destination LLMs** from **LLMRouterBench** (`NPULH/LLMRouterBench`), balancing routing accuracy against downstream inference cost.

We evaluate **12 router configurations** — both **Kev** and **Qwen 3.5 Base** across **0.8B, 4B, and 9B** parameters, in both **pretrained (zero-shot)** and **LoRA fine-tuned** (`r=16, α=32`) variants — benchmarked against all 13 fixed single-model baselines and evaluated with paired query-hash-clustered bootstrap confidence intervals.

---

## Key Results Summary

![All 12 Models ArgMax ID Accuracy](poster/figures/fig4_12model_comparison.png)

![ID Cost-Accuracy Trade-Off vs Fixed Baselines](poster/figures/fig5_pareto_frontier.png)

### 1. Full 12-Model ArgMax Comparison (`test_id` $N=1{,}213$, `test_ood` $\tau^2$-Bench $N=278$)

| Router Family | Size | Variant | ID Acc (%) | $\Delta$ Base | ID Opt. Match (%) | ID Downstream Cost ($/q) | OOD Acc (%) | ID Forward Latency |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kev** | 0.8B | Pretrained *(historical)* | 45.75% | — | 3.63% | $0.00765 | 15.47% | 92.9 ms *(RTX 5080)* |
| **Kev** | 0.8B | Fine-tuned, 1 ep *(historical)* | 56.72% | +10.97 pp | 36.44% | $0.01447 | 40.29% | 98.9 ms *(RTX 5080)* |
| **Kev** | 4B | Pretrained | 43.61% | — | — | $0.00801 | 41.01% | — |
| **Kev** | 4B | Fine-tuned, 1 ep | 56.64% | +13.03 pp | — | $0.01464 | 40.29% | — |
| **Kev** | 4B | Fine-tuned, 3 ep | 56.14% | +12.53 pp | — | $0.01118 | 37.77% | — |
| **Kev** | 9B | Pretrained | 45.01% | — | — | $0.00959 | 9.71% | — |
| **Kev** | 9B | Fine-tuned, 1 ep | 56.80% | +11.79 pp | — | $0.01421 | 40.29% | — |
| **Kev** | 9B | Fine-tuned, 3 ep | 56.31% | +11.30 pp | — | $0.01115 | 38.13% | — |
| **Qwen 3.5** | 0.8B | Pretrained | 38.09% | — | 2.14% | $0.00782 | 32.73% | 74.6 ms *(A100)* |
| **Qwen 3.5** | 0.8B | Fine-tuned, 3 ep | 55.89% | +17.80 pp | 27.78% | $0.01128 | **61.51%†** | 96.5 ms *(A100)* |
| **Qwen 3.5** | 4B | Pretrained | 44.27% | — | 5.52% | $0.00533 | 7.19% | 104.1 ms *(A100)* |
| **Qwen 3.5** | 4B | Fine-tuned, 3 ep | 56.55% | +12.28 pp | 24.81% | $0.01082 | 39.21% | 138.2 ms *(A100)* |
| **Qwen 3.5** | 9B | Pretrained | 42.29% | — | 7.17% | $0.00076 | 7.19% | 118.7 ms *(A100)* |
| **Qwen 3.5** | 9B | Fine-tuned, 3 ep | **57.71%** | +15.42 pp | 25.31% | $0.01083 | 48.92% | 153.5 ms *(A100)* |
| *Baseline* | — | **Fixed `qwen3-235b-a22b-2507`** | 53.42% | — | — | **$0.00083** | 40.29% | 0 ms |
| *Baseline* | — | **Fixed `gpt-5`** | 56.55% | — | — | $0.02933 | 70.14% | 0 ms |
| *Baseline* | — | **Fixed `gemini-2.5-pro`** | 58.37% | — | — | $0.06039 | 43.17% | 0 ms |

> **Notes:** Downstream costs reflect recorded LLMRouterBench execution costs per query and exclude router inference cost. Historical Kev 0.8B rows are aggregate metrics from the local RTX 5080 run without record-level prediction dumps. `†` OOD ($\tau^2$-Bench) contains 278 rows across 167 unique query hashes (`gpt-5-chat` absent upstream and masked); OOD comparisons are exploratory.

### 2. Development-Selected Cost-Utility Policies (`Kev 4B` & `Kev 9B`, 3-Epoch)

Using saved calibrated probabilities, 503 values of $\mu \in [0, 100]$ were swept on the disjoint development set ($N=715$) for the decision rule $m^* = \arg\max_m [\hat{p}_m(x) - \mu c_m]$, selecting the highest-accuracy operating point within each prespecified development budget and applying it unchanged to `test_id`:

| Router | Dev Budget | Selected $\mu$ | ID Acc (%) | ID Downstream Cost ($/q) |
| :--- | :---: | :---: | :---: | :---: |
| Kev 4B (3 ep) | $0.001 | 73.7904 | 46.74% | $0.00089 |
| Kev 4B (3 ep) | $0.002 | 15.2757 | 48.39% | $0.00152 |
| Kev 4B (3 ep) | $0.005 | 0.7516 | 53.83% | $0.00475 |
| Kev 4B (3 ep) | $0.010 | 0.0871 | 54.66% | $0.00901 |
| Kev 4B (3 ep) | $0.020 | 0.0000 | 56.14% | $0.01118 |
| Kev 9B (3 ep) | $0.001 | 73.7904 | 46.08% | $0.00092 |
| Kev 9B (3 ep) | $0.002 | 1.5849 | 53.34% | $0.00184 |
| Kev 9B (3 ep) | $0.005 | 1.2706 | 53.83% | $0.00239 |
| Kev 9B (3 ep) | $0.010 | 0.1117 | 55.32% | $0.00940 |
| Kev 9B (3 ep) | $0.020 | 0.0023 | 56.39% | $0.01114 |

### 3. Main Takeaways (Paired 5,000-Resample Query-Hash Cluster Bootstrap)

1. **Fine-tuning substantially improves every router configuration:** In-distribution accuracy rises by **+11.0 to +17.8 percentage points** across all 6 model architectures and sizes, and optimal-model match rates jump from **2–7%** (base) to **25–36%** (fine-tuned).
2. **No statistically significant winner by family or parameter scale:** Qwen 9B achieves the highest observed ID argmax accuracy (**57.71%**), vs. **56.31%** for Kev 9B — a paired difference of **+1.40 pp** (95% bootstrap CI `[-0.58, +3.46]`). Across sizes, 4B vs. 9B differs by **-0.16 pp** (`[-2.06, +1.65]`), though the models pick different destinations on 519 of 1,213 ID queries.
3. **Clear accuracy–cost trade-off against strong fixed baselines:** Three-epoch Kev 9B argmax beats Fixed `qwen3-235b-a22b-2507` by **+2.89 pp** (`[+0.66, +5.11]`), driven by harder benchmarks (**HLE**: 32 vs. 20 / 212; **LiveCodeBench**: 81 vs. 72 / 105), and matches Fixed `gpt-5` accuracy (~56.5%) at **~62% lower downstream cost** (`$0.011` vs. `$0.029`). However, at ultra-low cost (`<$0.002/q`), Fixed `qwen3-235b-a22b-2507` (53.42% at `$0.00083/q`) remains hard to beat.
4. **OOD transfer ($\tau^2$-Bench) is exploratory:** Fine-tuned Qwen 0.8B reaches **61.51%** (`$0.101/q`), outperforming Fixed `qwen3-235b-a22b-thinking-2507` (53.60%, `$0.102/q`), but the paired cluster bootstrap interval spans `[-5.64, +18.37]` across 167 unique query hashes, and Fixed `gpt-5` reaches 70.14% (`$0.222/q`).

---

## Dataset Summary

- **Corpus:** 12,444 total queries from **LLMRouterBench** (`12,166` In-Distribution across 9 benchmarks after dropping 2 normalized prompt duplicates + `278` held-out Out-of-Distribution queries from $\tau^2$-Bench).
- **Destination Pool:** 13 LLMs spanning `>125×` unit cost disparity (`$0.002` to `$0.250` per query). `qwen3-235b-a22b-2507` is cheapest-correct on **47.96%** of ID instances.
- **Doubly Stratified Splits (`seed=42`):** Stratified jointly by `(Benchmark × Optimal Model)` into 80/10/10:
  - **Train:** `9,738` raw $\rightarrow$ **`9,193` admitted** under the 1,024-token training context filter (`545` long prompts excluded, including all `398` SWE-Bench training queries; evaluation expands to `2,048` tokens).
  - **Validation Calibration:** `500` queries (strictly reserved for post-hoc temperature scaling $T^*$).
  - **Validation Development:** `715` queries (strictly reserved for 503-point $\mu$ sweeps & cost-budget selection to prevent circular validation leakage).
  - **Held-Out Test (ID):** `1,213` queries across all 9 ID benchmarks.
  - **Held-Out Test (OOD):** `278` queries (`167` unique hashes) from $\tau^2$-Bench (`gpt-5-chat` absent upstream and masked at inference).

---

## Compute Summary (Proposal vs. Actual)

| Dimension | Original Proposal Estimate | Actual Executed Run |
| :--- | :--- | :--- |
| **Hardware** | 1× NVIDIA A40 (48 GB) on Delta | CU Boulder Alpine **NVIDIA A100 80GB PCIe** (`aa100`) + local **RTX 5080 16GB** (Kev 0.8B) |
| **LoRA & Precision** | Rank 16, $\alpha=32$, BF16 | Rank 16, $\alpha=32$, BF16 + gradient checkpointing (`batch=1`, `accum=8`) |
| **Peak VRAM (9B FT)** | **44.0 GB** (analytic estimate) | **20.1 GB** (`18.7 GiB`) for Qwen 9B; `10.2 GB` (4B); `2.2 GB` (0.8B); `3.9 GB` (Kev 0.8B) |
| **Training Schedule** | 1 epoch (~9.97M tokens) | **3 epochs** (`27,579` record-passes, `3,450` steps; plus 1-epoch Kev runs) |
| **Wall-Clock Time** | 2.5h (9B, 1 ep @ 40% MFU); 7.67h total | Qwen: **5.4h / 7.3h / 7.4h** (0.8B / 4B / 9B); Kev 4B & 9B: **~9.7h each** *(incl. cal + eval)*; Kev 0.8B (1 ep): **1.8h** |
| **Serving Latency** | — | **74.6–153.5 ms/query** (Qwen on A100); **90.8–98.9 ms/query** (Kev 0.8B on RTX 5080) |

- **Why VRAM was >2× lower than estimated:** Gradient checkpointing and last-token-only logits (`logits_to_keep=1`) eliminated the estimated 12 GB full activations and 2.8 GB full-sequence vocabulary logits.
- **Why wall-clock time exceeded the $6ND$ FLOP estimate:** Running unpadded `batch=1` with gradient checkpointing is memory-bandwidth and kernel-launch bound (far below 40% MFU), causing Qwen 4B (7.29h) and Qwen 9B (7.35h) to take nearly the same wall-clock time.

---

## Repository Structure

```text
semester_project/
├── PROJECT_PROPOSAL.md                           # Initial project proposal & compute math
├── README.md                                     # Project overview, full results & quickstart
├── requirements.txt                              # Python dependencies
├── setup_env.sh / setup_env.ps1                  # Cluster (Linux) & local (Windows) environment setup
├── paper/
│   ├── main.tex / main.pdf                       # Research paper draft with all experiments & CIs
│   └── figures/                                  # Paper accuracy-cost figures (ID & OOD)
├── poster/
│   └── figures/                                  # 300-DPI poster & README figures
├── results/qwen_router/                          # Verified Qwen 3.5 Base & FT metrics & metadata
├── outputs/analysis/kev-routing-2026-11-10/      # Verified Kev 4B/9B sweeps, CIs & REPORT.md
├── scripts/
│   ├── download_data.py / download_models.py     # Dataset & model weight downloaders
│   ├── build_dataset.py / run_eda.py             # Deduplication, doubly stratified splits & EDA
│   ├── prepare_experiment_data.py                # Build v1 Kev JSONL splits & calibration partition
│   ├── prepare_kev_experiment_v3.py              # Apply exact Qwen-tokenizer 1,024-token filter (9,193 train)
│   ├── run_kev_experiment_v3.py / .slurm         # Reproducible Kev 0.8B/4B/9B train, cal & eval
│   ├── run_qwen_router.py / .slurm               # Reproducible Qwen 0.8B/4B/9B next-token router pipeline
│   ├── analyze_kev_results.py                    # 503-pt mu sweep & 5,000-resample paired bootstrap
│   └── generate_poster_figures.py                # Reproduces all 5 poster/README figures
└── src/
    ├── data/                                     # Dataset download, splitting, Kev formatting & EDA modules
    └── models/download_models.py                 # Hugging Face Kev checkpoint downloader
```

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
