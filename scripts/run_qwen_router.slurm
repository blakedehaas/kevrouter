#!/usr/bin/env bash
#SBATCH --job-name=qwen-router
#SBATCH --account=ucb-general
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100_80gb:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=78G
#SBATCH --time=24:00:00
#SBATCH --array=0-2%1
#SBATCH --output=outputs/experiments/qwen-slurm-%A_%a.out
set -euo pipefail
cd /projects/abdu6273/kevrouter
: "${QWEN_RUN_ROOT:?}" "${QWEN_STAGE:?}"
export QWEN_PROJECT_ROOT="$PWD"
export HF_HOME="$PWD/models/.cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
case "$SLURM_ARRAY_TASK_ID" in 0) size=0.8b ;; 1) size=4b ;; 2) size=9b ;; *) exit 1 ;; esac
case "$QWEN_STAGE" in pilot|base|finetuned) ;; *) exit 1 ;; esac
printf 'Qwen %s %s, job %s\n' "$size" "$QWEN_STAGE" "$SLURM_JOB_ID"
nvidia-smi
exec "$PWD/kevrouter_venv/bin/python" -u "$QWEN_RUN_ROOT/code/run_qwen_router.py" --size "$size" --variant "$QWEN_STAGE" --output-dir "$QWEN_RUN_ROOT/$QWEN_STAGE/qwen-$size"
