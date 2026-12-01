# SimCLR on CIFAR-10 (ResNet-18) — reproduction starter

Minimal PyTorch re-implementation of Chen et al. (2020), with the CIFAR-10 adjustments from the paper's
Appendix B.9 (3x3 stride-1 stem, no max-pool, color strength 0.5, no blur).

## Files
- `simclr.py`      encoder, projection head, augmentations, NT-Xent loss
- `test_loss.py`   unit tests for NT-Xent (matches a literal Eq. 1 implementation) — run these first
- `train.py`       self-supervised pretraining (LARS, warmup + cosine, sqrt LR scaling)
- `linear_eval.py` linear evaluation on frozen h (or z); tunes weight decay on a held-out val split
- `run_ablations.sh` baseline + ablations (crop-only, projection head, batch size)

## Run
    pip install torch torchvision
    python test_loss.py
    python train.py --epochs 2 --out runs/timing        # time it, then size EPOCHS
    EPOCHS=100 bash run_ablations.sh

## Verified vs. not verified
- Verified: loss tests pass; model/augmentation shapes; train + eval scripts run end to end (on fake data).
- NOT verified: real CIFAR-10 accuracy. The sandbox could not download CIFAR-10, so no result here is a
  reproduction number yet. Targets for sanity: random-init frozen encoder (floor) << SimCLR < supervised
  ResNet-18 (ceiling). The official repo reports ~91% for its ResNet-18 recipe; the paper reports 94.0% for ResNet-50.

## Known deviations from the paper (state these in the write-up)
- ResNet-18 instead of ResNet-50; 100-200 epochs instead of 1000; batch 512 instead of 4096.
- LARS is a minimal implementation; BN/bias params are excluded from weight decay and trust-ratio scaling.
- Linear eval uses standardized features + SGD logistic regression, not the paper's exact schedule.
- Single GPU, so no global BN (the paper needs it only for multi-device training).

## Things worth checking if accuracy is poor
1. Evaluate on h, not z.   2. Positive-pair indexing (loss test covers this).   3. LR too high/low
(try `--lr-scale linear` or `--optimizer sgd`).   4. Too few epochs: SimCLR is slow to converge.
