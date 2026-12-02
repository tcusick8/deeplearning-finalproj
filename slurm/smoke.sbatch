#!/usr/bin/env bash
# Cluster smoke test (~10-15 min on one A100): checks the container, GPU, data, a 3-epoch pretrain
# with kNN monitor, resume, linear eval on h, and the results table. Writes to smoke_runs/ (not runs/).
#   sbatch slurm/smoke.sbatch
#SBATCH --job-name=simclr_smoke
#SBATCH --account=ds4125
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set +u; source slurm/env.sh; set -u   # Lmod is not nounset-safe
out=smoke_runs/baseline_e3_s0
rm -rf smoke_runs

echo "== environment"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -c "import torch, torchvision, matplotlib; print('torch', torch.__version__, '| torchvision', torchvision.__version__, '| matplotlib', matplotlib.__version__, '| cuda', torch.cuda.is_available(), '| bf16', torch.cuda.is_bf16_supported())"
ls "$DATA"/cifar-10-batches-py >/dev/null && echo "data ok: $DATA"

echo "== loss unit tests"
$PY test_loss.py

echo "== 3-epoch pretrain, stopped after epoch 2 and resumed (tests resume)"
$PY train.py --epochs 3 --knn-every 1 --data "$DATA" --workers "$SLURM_CPUS_PER_TASK" --out $out --max-steps 194   # 194 = 2 epochs x 97 steps (50k // 512)
$PY train.py --epochs 3 --knn-every 1 --data "$DATA" --workers "$SLURM_CPUS_PER_TASK" --out $out
cat $out/log.csv

echo "== linear eval on h"
$PY linear_eval.py --ckpt $out/ckpt.pt --data "$DATA" --out $out/eval_h.json

echo "== results table"
$PY make_figures.py --runs smoke_runs --out smoke_runs/figures
cat smoke_runs/figures/results.md
echo "SMOKE TEST PASSED. Seconds/epoch for planning: epoch_s column above (use epoch 2 or 3)."
