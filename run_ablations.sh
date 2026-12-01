#!/usr/bin/env bash
# Baseline + ablations, each followed by linear eval. Adjust EPOCHS to your compute budget.
# Time one 2-epoch run first:  python train.py --epochs 2 --out runs/timing
set -e
EPOCHS=${EPOCHS:-100}
SEED=${SEED:-0}

run() {  # run <name> <extra train args...>
  name=$1; shift
  python train.py --epochs "$EPOCHS" --seed "$SEED" --out "runs/${name}_s${SEED}" "$@"
  python linear_eval.py --ckpt "runs/${name}_s${SEED}/ckpt.pt" --layer h --out "runs/${name}_s${SEED}/eval_h.json" \
    $( [[ "$name" == head_* ]] && echo "--head ${name#head_}" )
}

# floor (untrained encoder)
python linear_eval.py --random-init --out runs/random_init_eval.json

run baseline                                   # crop+color, nonlinear head, bs 512, tau 0.5
run crop_only --no-color                       # Sec. 3.1 augmentation composition

run head_linear --head linear                  # Sec. 4.2 projection head
run head_none   --head none
# also evaluate the baseline on z (after the head) to reproduce the h-vs-z gap:
python linear_eval.py --ckpt "runs/baseline_s${SEED}/ckpt.pt" --layer z --out "runs/baseline_s${SEED}/eval_z.json"

run bs256 --batch-size 256                     # Sec. 5.2 batch size
run bs128 --batch-size 128
