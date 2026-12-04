# Kev router experiment results

Aggregate results for the Kev decision-model router experiments (0.8B, 4B, and 9B) described in `paper/main.tex` and `README.md`.

This folder retains run metadata, compact training metrics (excluding per-step timing arrays), and aggregate development, ID-test, and OOD-test metrics for each size and variant. Per-query prediction dumps and model weights are excluded from git.

All three fine-tuned models (`kev-0.8b`, `kev-4b`, `kev-9b`) use the identical `v3` pipeline (`scripts/run_kev_experiment_v3.py`): 9,193 admitted training records, LoRA (rank 16, alpha 32), 3 epochs, learning rate `2e-4`, batch size 1 with 8-step accumulation, BF16 precision, and `N=500` soft-target NLL L-BFGS-B temperature calibration. Kev 4B and 9B ran on CU Alpine NVIDIA A100 80GB PCIe; Kev 0.8B ran on local NVIDIA RTX 5080 16GB.
