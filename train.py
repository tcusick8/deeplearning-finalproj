"""SimCLR pretraining on CIFAR-10 (no labels used).

Example:
  python train.py --epochs 100 --batch-size 512 --out runs/baseline
Ablations:
  python train.py --no-color --out runs/crop_only
  python train.py --head linear --out runs/head_linear
  python train.py --head none --out runs/head_none
  python train.py --batch-size 256 --out runs/bs256
  python train.py --temperature 0.1 --out runs/tau0.1
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from simclr import SimCLR, TwoViews, get_augmentation, nt_xent


class LARS(torch.optim.Optimizer):
    """Minimal LARS (You et al., 2017) with momentum, as used in the paper.

    BN params and biases are excluded from weight decay and trust-ratio scaling,
    which is the standard SimCLR recipe.
    """

    def __init__(self, params, lr, momentum=0.9, weight_decay=1e-6, eta=1e-3):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, eta=eta))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                d = p.grad
                if p.ndim > 1:  # weights only
                    d = d.add(p, alpha=g["weight_decay"])
                    pn, dn = torch.norm(p), torch.norm(d)
                    if pn > 0 and dn > 0:
                        d = d * (g["eta"] * pn / dn)
                st = self.state[p]
                buf = st.setdefault("mu", torch.zeros_like(p))
                buf.mul_(g["momentum"]).add_(d)
                p.add_(buf, alpha=-g["lr"])


def lr_at(step, total, warmup, base_lr):
    """Linear warmup then cosine decay without restarts (paper Sec. 2.3)."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="runs/baseline")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--head", choices=["nonlinear", "linear", "none"], default="nonlinear")
    ap.add_argument("--no-color", action="store_true", help="crop-only ablation")
    ap.add_argument("--color-strength", type=float, default=0.5)
    ap.add_argument("--optimizer", choices=["lars", "sgd"], default="lars")
    ap.add_argument("--lr-scale", choices=["sqrt", "linear"], default="sqrt",
                    help="paper App. B.1: sqrt scaling works better with LARS at small batch")
    ap.add_argument("--weight-decay", type=float, default=1e-6)
    ap.add_argument("--warmup-epochs", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop after N steps")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(f"{args.out}/args.json", "w"), indent=2)

    aug = get_augmentation(args.color_strength, use_color=not args.no_color)
    ds = CIFAR10(args.data, train=True, download=True, transform=TwoViews(aug))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                    num_workers=args.workers, pin_memory=(dev == "cuda"),
                    persistent_workers=args.workers > 0)

    model = SimCLR(head=args.head).to(dev)
    if args.lr_scale == "sqrt":
        base_lr = 0.075 * math.sqrt(args.batch_size)   # App. B.1 (= 4.8 at bs 4096)
    else:
        base_lr = 0.3 * args.batch_size / 256          # main-text linear scaling
    if args.optimizer == "lars":
        opt = LARS(model.parameters(), lr=base_lr, weight_decay=args.weight_decay)
    else:  # fallback; lr is usually much smaller for plain SGD
        base_lr = 0.06 * args.batch_size / 256
        opt = torch.optim.SGD(model.parameters(), lr=base_lr, momentum=0.9,
                              weight_decay=5e-4, nesterov=True)

    scaler = torch.amp.GradScaler(enabled=(args.amp and dev == "cuda"))
    steps_per_epoch = len(dl)
    total = args.epochs * steps_per_epoch
    warmup = args.warmup_epochs * steps_per_epoch
    log = open(f"{args.out}/log.csv", "w")
    log.write("epoch,loss,contrastive_acc,lr,time_s\n")

    step, t0 = 0, time.time()
    for epoch in range(args.epochs):
        model.train()
        tot_loss = tot_acc = 0.0
        for (x1, x2), _ in dl:  # labels are never used
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, warmup, base_lr)
            x = torch.cat([x1, x2]).to(dev, non_blocking=True)
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=(args.amp and dev == "cuda")):
                _, z = model(x)
            loss, acc = nt_xent(z[: len(x1)].float(), z[len(x1):].float(), args.temperature)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += loss.item()
            tot_acc += acc
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        n = steps_per_epoch if not args.max_steps else step
        msg = f"{epoch+1},{tot_loss/n:.4f},{tot_acc/n:.4f},{opt.param_groups[0]['lr']:.4f},{time.time()-t0:.0f}"
        log.write(msg + "\n"); log.flush()
        print(f"epoch {epoch+1}/{args.epochs} loss {tot_loss/n:.4f} contrastive_acc {tot_acc/n:.3f}")
        if (epoch + 1) % 25 == 0 or epoch + 1 == args.epochs:
            torch.save(model.state_dict(), f"{args.out}/ckpt.pt")
        if args.max_steps and step >= args.max_steps:
            break


if __name__ == "__main__":
    main()
