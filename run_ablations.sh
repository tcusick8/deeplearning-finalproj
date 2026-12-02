#!/usr/bin/env bash
# Non-Slurm version of slurm/ablations.sbatch for a machine with 2 GPUs you can use directly.
# (Batch-size/epoch/temperature sweep: see slurm/sweep.sbatch.)
# Two lanes run in parallel, one per GPU. On the cluster, use `sbatch slurm/ablations.sbatch` instead.
#   EPOCHS=200 bash run_ablations.sh
export PY=${PY:-python}
export EPOCHS=${EPOCHS:-200} SEED=${SEED:-0} DATA=${DATA:-./data}
mkdir -p runs logs

lane0() {
  export CUDA_VISIBLE_DEVICES=0
  [[ -f runs/random_init_eval.json ]] || $PY linear_eval.py --random-init --data "$DATA" --out runs/random_init_eval.json
  slurm/run_experiment.sh baseline
  slurm/run_experiment.sh head_linear --head linear
  [[ -f runs/supervised/eval.json ]] || $PY supervised.py --data "$DATA" --out runs/supervised
}
lane1() {
  export CUDA_VISIBLE_DEVICES=1
  slurm/run_experiment.sh crop_only --no-color
  slurm/run_experiment.sh head_none --head none
}
lane0 > logs/lane0.out 2>&1 &
lane1 > logs/lane1.out 2>&1 &
wait
echo "done; results in runs/*/eval_*.json"
