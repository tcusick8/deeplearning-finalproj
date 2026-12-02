#!/usr/bin/env bash
# run_experiment.sh <name> [extra train.py args...]
# Pretrain (resuming if a checkpoint exists, skipping if already DONE), then linear-eval on h.
# Output: runs/<name>_e<EPOCHS>_s<SEED>/{log.csv,ckpt.pt,eval_h.json}
set -euo pipefail
name=$1; shift
EPOCHS=${EPOCHS:-200}; SEED=${SEED:-0}; DATA=${DATA:-./data}
PY=${PY:-python}   # set by slurm/env.sh to the Apptainer pytorch container
WORKERS=${SLURM_CPUS_PER_TASK:-8}
out="runs/${name}_e${EPOCHS}_s${SEED}"
head_arg=""   # linear_eval must build the same head to load the checkpoint
args=("$@")
for ((i = 0; i + 1 < ${#args[@]}; i++)); do
  if [[ "${args[i]}" == "--head" ]]; then head_arg="--head ${args[i+1]}"; fi
done

if [[ ! -f "$out/DONE" ]]; then
  $PY train.py --epochs "$EPOCHS" --seed "$SEED" --data "$DATA" --workers "$WORKERS" --out "$out" "$@"
fi
[[ -f "$out/eval_h.json" ]] || $PY linear_eval.py --ckpt "$out/ckpt.pt" --data "$DATA" $head_arg --layer h --out "$out/eval_h.json"
if [[ "$name" == baseline* && ! -f "$out/eval_z.json" ]]; then   # h-vs-z gap (paper Sec. 4.2)
  $PY linear_eval.py --ckpt "$out/ckpt.pt" --data "$DATA" --layer z --out "$out/eval_z.json"
fi
