#!/usr/bin/env bash
# Augmentation / projection-head ablations + floor and ceiling, as one array job.
# Batch size, epochs and temperature are in slurm/sweep.sbatch (paper Fig. B.7 / B.8).
#, at most 2 running at once (one per A100).
#   EPOCHS=200 sbatch slurm/ablations.sbatch          # everything
#   EPOCHS=200 sbatch --array=1 slurm/ablations.sbatch # just baseline
# Jobs near their time limit requeue themselves and resume from ckpt_last.pt.
#SBATCH --job-name=simclr
#SBATCH --array=0-5%2
#SBATCH --account=ds4125
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%A_%a.out
# UVA HPC: A100 nodes have 8 GPUs + 128 cores, so 16 cores per GPU. 40GB vs 80GB A100 doesn't matter
# here (uses <10 GB); add `#SBATCH --constraint=a100_80gb` only if you want to force 80GB nodes.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set +u; [[ -f slurm/env.sh ]] && source slurm/env.sh; set -u   # Lmod is not nounset-safe
PY=${PY:-python}
trap 'echo "time limit near: requeueing $SLURM_JOB_ID"; scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"; exit 0' USR1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

task() {
case $SLURM_ARRAY_TASK_ID in
  0) mkdir -p runs; [[ -f runs/random_init_eval.json ]] || $PY linear_eval.py --random-init --data "${DATA:-./data}" --out runs/random_init_eval.json ;;
  1) slurm/run_experiment.sh baseline ;;                    # crop+color, nonlinear head, bs 512, tau 0.5
  2) slurm/run_experiment.sh crop_only --no-color ;;        # Sec. 3.1
  3) slurm/run_experiment.sh head_linear --head linear ;;   # Sec. 4.2
  4) slurm/run_experiment.sh head_none --head none ;;
  5) [[ -f runs/supervised/eval.json ]] || $PY supervised.py --data "${DATA:-./data}" --workers "$SLURM_CPUS_PER_TASK" --out runs/supervised ;;
esac
}
# background + wait: bash only runs the USR1 trap between commands, and `wait` is interruptible
task & wait $!
