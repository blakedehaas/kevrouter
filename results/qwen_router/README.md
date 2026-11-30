# Qwen router experiment results

Aggregate results for the Qwen 3.5 Base router experiments described in `paper/main.tex`.

This folder retains run metadata and the aggregate development, ID-test, and OOD-test metrics for each size and variant. It does not include per-query prediction dumps or model weights. The runnable implementation and Slurm submission script are in `scripts/run_qwen_router.py` and `scripts/run_qwen_router.slurm`.

Fine-tuned models use LoRA (rank 16, alpha 32), three epochs, learning rate 2e-4, seed 42, and 9,193 admitted training records. Full configuration and split-level metrics are recorded alongside each run. The OOD test contains 278 rows and 167 unique query hashes; treat its results as exploratory. Historical Kev 0.8B results in the paper are aggregate-only and were measured on different hardware.
