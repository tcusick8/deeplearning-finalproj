#!/usr/bin/env bash
# Batch-size x epochs grid (paper Fig. B.7 / Fig. 9) and, optionally, temperature x batch size (Fig. B.8).
#   sbatch slurm/sweep.sbatch                      # B.7 grid: bs {256,512,1024} x epochs {100,200,400}  -> 9 tasks
#   MODE=temp sbatch --array=0-5%2 slurm/sweep.sbatch   # B.8: tau {0.1,1.0} x bs {256,512,1024} at 200 epochs -> 6 tasks
#                                                        # (tau 0.5 comes from the B.7 grid)
# Override the grids with BATCHES="..." EPOCH_LIST="..." TAUS="..." (then set --array to match).
# bs 512 / tau 0.5 runs are named "baseline", so they are shared with slurm/ablations.sbatch, not rerun.
#SBATCH --job-name=simclr_sweep
#SBATCH --array=0-8%2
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
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set +u; [[ -f slurm/env.sh ]] && source slurm/env.sh; set -u   # Lmod is not nounset-safe
trap 'echo "time limit near: requeueing"; scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"; exit 0' USR1

MODE=${MODE:-grid}
read -r -a B <<< "${BATCHES:-256 512 1024}"
i=$SLURM_ARRAY_TASK_ID
if [[ $MODE == grid ]]; then
  read -r -a E <<< "${EPOCH_LIST:-100 200 400}"
  bs=${B[i % ${#B[@]}]}; export EPOCHS=${E[i / ${#B[@]}]}; tau=0.5
else
  read -r -a T <<< "${TAUS:-0.1 1.0}"
  bs=${B[i % ${#B[@]}]}; tau=${T[i / ${#B[@]}]}; export EPOCHS=${EPOCHS:-200}
fi
name="bs${bs}"; [[ $tau != 0.5 ]] && name="${name}_tau${tau}"
[[ $name == bs512 ]] && name=baseline
echo "task $i: batch $bs, epochs $EPOCHS, tau $tau -> $name"
slurm/run_experiment.sh "$name" --batch-size "$bs" --temperature "$tau" & wait $!
