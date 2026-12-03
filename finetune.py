"""Semi-supervised fine-tuning with few labels: CIFAR-10 version of the paper's Table 7 / Table B.4.

  python finetune.py --ckpt runs/baseline_e1000_s0/ckpt.pt --label-frac 0.01   # start from SimCLR encoder
  python finetune.py --scratch --label-frac 0.01                                # random init, same labels

The labelled subset is class-balanced and drawn from the 50k training images with --subset-seed, so a SimCLR
run and a scratch run with the same seed train on exactly the same images. All weights are trained (not just a
linear layer). The 10k test set is used once, at the end.

Recipes
  SimCLR fine-tuning follows paper App. B.5: Nesterov momentum 0.9, lr = 0.05 x batch/256, no weight decay,
  no warmup, only random crop + flip, 60 epochs for 1% labels and 30 for 10%. Batch 64 instead of 4,096
  because the subsets are tiny (500 / 5,000 images); cosine decay over training.
  Scratch baseline uses the standard supervised CIFAR recipe (as in supervised.py): lr 0.1, weight decay 5e-4,
  cosine, for about 4,000 optimizer steps. That is far more steps than fine-tuning gets, so the baseline is not
  handicapped by a short schedule.
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10

from simclr import NORM, make_encoder


def balanced_subset(targets, frac, seed, n_cls=10):
    """Indices of a class-balanced subset with `frac` of each class."""
    g = torch.Generator().manual_seed(seed)
    t = torch.as_tensor(targets)
    idx = []
    for c in range(n_cls):
        ids = (t == c).nonzero().flatten()
        n = max(1, round(frac * len(ids)))
        idx += ids[torch.randperm(len(ids), generator=g)[:n]].tolist()
    return sorted(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="SimCLR checkpoint (ckpt.pt or ckpt_last.pt)")
    ap.add_argument("--scratch", action="store_true", help="random init instead of SimCLR")
    ap.add_argument("--label-frac", type=float, required=True, help="fraction of training labels, e.g. 0.01 or 0.1")
    ap.add_argument("--subset-seed", type=int, default=0, help="which random labelled subset")
    ap.add_argument("--epochs", type=int, default=None, help="override the recipe's epoch count")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--data", default="./data")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None, help="result json (default runs/finetune/<mode>_frac<f>_seed<s>.json)")
    ap.add_argument("--fake-data", action="store_true", help="debug: random images instead of CIFAR-10")
    args = ap.parse_args()
    assert bool(args.ckpt) != args.scratch, "give exactly one of --ckpt or --scratch"

    torch.manual_seed(args.subset_seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    mode = "scratch" if args.scratch else "simclr"
    out = args.out or f"runs/finetune/{mode}_frac{args.label_frac:g}_seed{args.subset_seed}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    # ------------------------------------------------------------------ data
    tf_train = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                                   transforms.ToTensor(), NORM])
    tf_test = transforms.Compose([transforms.ToTensor(), NORM])
    if args.fake_data:
        from torchvision.datasets import FakeData
        train = FakeData(1000, (3, 32, 32), 10, transform=tf_train)
        test = FakeData(200, (3, 32, 32), 10, transform=tf_test, random_offset=1000)
        targets = [int(FakeData(1000, (3, 32, 32), 10)[i][1]) for i in range(1000)]
    else:
        train = CIFAR10(args.data, train=True, download=False, transform=tf_train)
        test = CIFAR10(args.data, train=False, download=False, transform=tf_test)
        targets = train.targets
    idx = balanced_subset(targets, args.label_frac, args.subset_seed)
    labelled = Subset(train, idx)

    # ---------------------------------------------------------------- recipe
    if args.scratch:
        bs = args.batch_size or 128
        lr = args.lr or 0.1 * bs / 128
        wd = 5e-4
    else:
        bs = args.batch_size or 64
        lr = args.lr or 0.05 * bs / 256
        wd = 0.0
    bs = min(bs, len(idx))
    steps_per_epoch = max(1, len(idx) // bs)
    if args.epochs:
        epochs = args.epochs
    elif args.scratch:
        epochs = max(1, math.ceil(4000 / steps_per_epoch))
    else:
        epochs = 60 if args.label_frac <= 0.05 else 30
    total = epochs * steps_per_epoch

    dl = DataLoader(labelled, batch_size=bs, shuffle=True, drop_last=True, num_workers=args.workers,
                    pin_memory=(dev == "cuda"), persistent_workers=args.workers > 0)
    tdl = DataLoader(test, batch_size=1000, num_workers=min(4, args.workers))

    # ----------------------------------------------------------------- model
    enc, d = make_encoder()
    if args.ckpt:
        st = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        st = st.get("model", st)
        enc.load_state_dict({k[len("encoder."):]: v for k, v in st.items() if k.startswith("encoder.")})
    model = nn.Sequential(enc, nn.Linear(d, 10)).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    amp = dict(device_type=dev, dtype=torch.bfloat16, enabled=dev == "cuda")
    print(f"{mode}: {len(idx)} labels ({args.label_frac:g}), batch {bs}, lr {lr:g}, wd {wd:g}, "
          f"{epochs} epochs = {total} steps", flush=True)

    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True).contiguous(memory_format=torch.channels_last), y.to(dev)
            with torch.autocast(**amp):
                loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if (epoch + 1) % max(1, epochs // 10) == 0 or epoch + 1 == epochs:
            print(f"epoch {epoch+1}/{epochs} loss {loss.item():.3f} ({time.time()-t0:.0f}s)", flush=True)

    model.eval(); correct = 0
    with torch.no_grad(), torch.autocast(**amp):
        for x, y in tdl:
            correct += (model(x.to(dev).contiguous(memory_format=torch.channels_last)).argmax(1).cpu() == y).sum().item()
    res = dict(mode=mode, ckpt=args.ckpt, label_frac=args.label_frac, n_labels=len(idx), subset_seed=args.subset_seed,
               epochs=epochs, steps=total, batch_size=bs, lr=lr, weight_decay=wd,
               test_acc=correct / len(test), minutes=round((time.time() - t0) / 60, 2))
    print(json.dumps(res))
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
