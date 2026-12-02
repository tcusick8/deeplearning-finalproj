#!/usr/bin/env bash
# Headline number: long baseline run. Requeues itself every time limit until done.
#   EPOCHS=1000 sbatch slurm/long_baseline.sbatch
#SBATCH --job-name=simclr_long
#SBATCH --account=ds4125
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set +u; [[ -f slurm/env.sh ]] && source slurm/env.sh; set -u   # Lmod is not nounset-safe
trap 'echo "time limit near: requeueing $SLURM_JOB_ID"; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
# background + wait: bash only runs the USR1 trap between commands, and `wait` is interruptible
EPOCHS=${EPOCHS:-1000} slurm/run_experiment.sh baseline & wait $!
