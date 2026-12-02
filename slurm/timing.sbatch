#!/usr/bin/env bash
# 3-epoch timing run. Read epoch_s for epoch 3 in runs/timing/log.csv and multiply by your epoch count.
#   sbatch slurm/timing.sbatch
#SBATCH --job-name=simclr_timing
#SBATCH --account=ds4125
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set +u; [[ -f slurm/env.sh ]] && source slurm/env.sh; set -u   # Lmod is not nounset-safe
PY=${PY:-python}
nvidia-smi --query-gpu=name --format=csv,noheader
$PY train.py --epochs 3 --knn-every 3 --no-resume --data "${DATA:-./data}" --workers "$SLURM_CPUS_PER_TASK" --out runs/timing
$PY train.py --epochs 3 --knn-every 0 --no-resume --compile --data "${DATA:-./data}" --workers "$SLURM_CPUS_PER_TASK" --out runs/timing_compile
cat runs/timing/log.csv runs/timing_compile/log.csv
