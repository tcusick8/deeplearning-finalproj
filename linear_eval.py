"""Linear evaluation protocol: freeze the encoder, train a linear classifier on top.

  python linear_eval.py --ckpt runs/baseline/ckpt.pt            # eval on h (default)
  python linear_eval.py --ckpt runs/baseline/ckpt.pt --layer z  # eval on z = g(h) (Table 3 / Fig. 8)
  python linear_eval.py --random-init                           # floor: untrained frozen encoder

Hyperparameters are chosen on a held-out validation split of the TRAIN set; the
test set is only used once, for the final number.
"""
import argparse
import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import CIFAR10

from simclr import NORM, SimCLR


@torch.no_grad()
def extract(model, loader, layer, dev):
    model.eval()
    feats, ys = [], []
    for x, y in loader:
        with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            h, z = model(x.to(dev))
        feats.append((h if layer == "h" else z).float().cpu())
        ys.append(y)
    return torch.cat(feats), torch.cat(ys)


def train_linear(ftr, ytr, fva, yva, dev, wd, epochs=100, lr=0.1):
    """Logistic regression on frozen, standardized features (full-batch-ish SGD)."""
    clf = nn.Linear(ftr.shape[1], 10).to(dev)
    opt = torch.optim.SGD(clf.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    ftr, ytr = ftr.to(dev), ytr.to(dev)
    for _ in range(epochs):
        perm = torch.randperm(len(ftr), device=dev)
        for i in range(0, len(ftr), 512):
            idx = perm[i:i + 512]
            loss = nn.functional.cross_entropy(clf(ftr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    with torch.no_grad():
        acc = (clf(fva.to(dev)).argmax(1).cpu() == yva).float().mean().item()
    return clf, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--head", choices=["nonlinear", "linear", "none"], default="nonlinear")
    ap.add_argument("--layer", choices=["h", "z"], default="h")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="optional json path for the result")
    ap.add_argument("--fake-data", action="store_true", help="debug: random images instead of CIFAR-10")
    args = ap.parse_args()
    assert args.ckpt or args.random_init, "give --ckpt or --random-init"

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tf = transforms.Compose([transforms.ToTensor(), NORM])  # no augmentation at eval
    if args.fake_data:
        from torchvision.datasets import FakeData
        full, test = FakeData(1000, (3, 32, 32), 10, transform=tf), FakeData(200, (3, 32, 32), 10, transform=tf)
        train, val = random_split(full, [900, 100], generator=torch.Generator().manual_seed(0))
    else:
        # download=False: run prepare_data.py on a login node first
        full = CIFAR10(args.data, train=True, download=False, transform=tf)
        test = CIFAR10(args.data, train=False, download=False, transform=tf)
        # same 45k/5k split as the kNN monitor in train.py
        train, val = random_split(full, [45000, 5000], generator=torch.Generator().manual_seed(0))

    model = SimCLR(head=args.head).to(dev)
    if args.ckpt:
        st = torch.load(args.ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"] if "model" in st else st)  # ckpt.pt or ckpt_last.pt
    for p in model.parameters():
        p.requires_grad = False

    mk = lambda d: DataLoader(d, batch_size=1000, num_workers=4)
    ftr, ytr = extract(model, mk(train), args.layer, dev)
    fva, yva = extract(model, mk(val), args.layer, dev)
    fte, yte = extract(model, mk(test), args.layer, dev)
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6   # standardize with train stats only
    ftr, fva, fte = [(f - mu) / sd for f in (ftr, fva, fte)]

    best = max(((train_linear(ftr, ytr, fva, yva, dev, wd)[1], wd) for wd in (0, 1e-6, 1e-5, 1e-4, 1e-3)))
    val_acc, wd = best
    # refit on train+val with the chosen weight decay, then touch the test set once
    clf, _ = train_linear(torch.cat([ftr, fva]), torch.cat([ytr, yva]), fva, yva, dev, wd)
    with torch.no_grad():
        test_acc = (clf(fte.to(dev)).argmax(1).cpu() == yte).float().mean().item()
    res = dict(ckpt=args.ckpt, layer=args.layer, val_acc=val_acc, weight_decay=wd, test_acc=test_acc)
    print(json.dumps(res))
    if args.out:
        json.dump(res, open(args.out, "w"))


if __name__ == "__main__":
    main()
