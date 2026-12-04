# SimCLR on CIFAR-10 (ResNet-18) — reproduction 

PyTorch re-implementation of Chen et al. (2020), with the CIFAR-10 adjustments from the paper's
Appendix B.9 (3x3 stride-1 stem, no max-pool, color strength 0.5, no blur).

## Files
- `simclr.py`        encoder, projection head, augmentations, NT-Xent loss
- `test_loss.py`     unit tests for NT-Xent (matches a literal Eq. 1 implementation) — run these first
- `train.py`         self-supervised pretraining (LARS, warmup + cosine, sqrt LR scaling, bf16, auto-resume, kNN monitor)
- `linear_eval.py`   linear evaluation on frozen h (or z); tunes weight decay on a held-out val split
- `supervised.py`    supervised ResNet-18 baseline (the ceiling, ~95%)
- `prepare_data.py`  downloads CIFAR-10 (run once on a node with internet)
- `make_figures.py`  collects all runs into results.csv/md and draws the paper-comparable figures
- `slurm/`           `timing.sbatch`, `ablations.sbatch`, `sweep.sbatch` (Fig. B.7/B.8 grids), `long_baseline.sbatch`, `run_experiment.sh`
- `run_ablations.sh` same experiments without Slurm, two parallel lanes on GPUs 0 and 1

## Run on UVA HPC (Rivanna/Afton, allocation `ds4125`)
The sbatch files already request `--account=ds4125 --partition=gpu --gres=gpu:a100:1 --cpus-per-task=16`
(A100 nodes have 8 GPUs and 128 cores). `slurm/env.sh` loads the Apptainer PyTorch container
(`module load apptainer/1.4.5 pytorch/2.9.0`) and sets `$PY` to run python inside it, and puts the
data in `/scratch/$USER/simclr_data`.

    # on the login node (ssh login.hpc.virginia.edu), ideally with the repo cloned under /scratch/$USER
    source slurm/env.sh
    $PY prepare_data.py --data $DATA          # download CIFAR-10 once
    $PY test_loss.py
    sbatch slurm/timing.sbatch                # ~5 min; epoch_s of epoch 3 in runs/timing/log.csv = s/epoch
    EPOCHS=200 sbatch slurm/ablations.sbatch  # 6 tasks, max 2 at a time
    sbatch slurm/sweep.sbatch                 # Fig. B.7 grid: batch {256,512,1024} x epochs {100,200,400}
    MODE=temp sbatch --array=0-5%2 slurm/sweep.sbatch   # optional Fig. B.8: tau {0.1,1.0} x batch, 200 epochs
    EPOCHS=1000 sbatch slurm/long_baseline.sbatch



Ablation array tasks: 0 random-init floor, 1 baseline (+ eval on z), 2 crop-only, 3 linear head, 4 no head,
5 supervised. Re-run a subset with `sbatch --array=2,4 slurm/ablations.sbatch`. Runs with batch 512 and
tau 0.5 are all named `baseline`, so the sweep and the ablations share them instead of training twice.

Outputs go to `runs/<name>_e<EPOCHS>_s<SEED>/`: `log.csv` (loss, contrastive acc, kNN val acc, s/epoch),
`ckpt.pt` (weights), `ckpt_last.pt` (full resumable state), `eval_h.json` / `eval_z.json`, and `DONE`.

### Resuming and time limits
`train.py` writes `ckpt_last.pt` every epoch (atomically) and resumes from it automatically when re-run
with the same `--out`. The sbatch files ask Slurm for `SIGUSR1` five minutes before the time limit and
requeue themselves, so long runs continue across several allocations.

### Monitoring
Every `--knn-every` epochs (default 10), `train.py` logs a weighted-kNN accuracy (k=200) on h, using the
45k train split as the bank and the 5k val split as queries. It climbs steadily ( ~50-70%
after 10 epochs, ~90% by 100). 

## Figures comparable to the paper
    $PY make_figures.py --runs runs --out figures     # or locally after copying runs/ back
- `fig_b7_batch_epochs` mirrors **paper Fig. B.7** (CIFAR-10, ResNet-50 with the same adjusted stem): grouped
  bars of linear-eval accuracy, x = training epochs, one bar per batch size. Expected trend from the paper:
  more epochs and bigger batches help, and the batch-size gap shrinks with more epochs.
- `fig_b8_temperature` mirrors **paper Fig. B.8**: x = batch size, one bar per temperature. Paper: tau 0.5 is
  best when trained to convergence; tau 0.1 improves as batch size grows.
- `fig_ablations`: crop-only vs crop+color (Sec. 3), no / linear / non-linear head and h vs z (Sec. 4.2, Fig. 8),
  with the random-init floor and supervised ceiling as reference lines.
- `results.csv` / `results.md`: every run in one table, for the write-up.


Compute for the B.7 grid: about 700 epochs per batch size x 3 batch sizes, roughly 17-20 A100-hours (~1,000-1,200 SU),
minus the baseline runs it shares with the ablations. The B.8 add-on is 6 x 200 epochs, ~10 A100-hours (~600 SU).

## Expected runtime (one A100, estimates, check with timing.sbatch)
- Pretraining, bs 512: ~25-40 s/epoch (bs 256/128: ~1.2x/1.5x slower). 200 epochs ~ 1.5-2 h; 1000 ~ 8-10 h.
- `--compile` can save a further 10-30%; the timing job measures both.
- Linear eval: ~2-4 min per checkpoint. Supervised baseline: ~1 h for 200 epochs.

## Verified vs. not verified
- Verified: loss tests pass; all scripts run end to end on CPU with `--fake-data`, including resume.
- NOT verified: real CIFAR-10 accuracy and GPU speed. Sanity targets: random-init floor ~35-40% <<
  SimCLR (ResNet-18: ~85% at 100 ep, ~88% at 200, ~90-91% at 1000) < supervised ~95%.
  The paper reports 94.0% for ResNet-50 at 1000 epochs, batch 1024-4096.

## Known deviations from the paper
- ResNet-18 instead of ResNet-50; 100-1000 epochs; batch 512 instead of 4096.
- Projection head is Linear-ReLU-Linear as in the paper text; the official code also uses BatchNorm in it.
- LARS is a minimal implementation; BN/bias params are excluded from weight decay and trust-ratio scaling.
- Linear eval uses precomputed, standardized features (no augmentation) + SGD logistic regression,
  not the paper's exact schedule.
- Single GPU per run, so no global BN needed (both views share one batch, which is equivalent).
- bf16 mixed precision.

