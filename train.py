"""SimCLR pretraining on CIFAR-10 (no labels used for training).

Example:
  python train.py --epochs 100 --batch-size 512 --out runs/baseline
Ablations:
  python train.py --no-color --out runs/crop_only
  python train.py --head linear --out runs/head_linear
  python train.py --head none --out runs/head_none
  python train.py --batch-size 256 --out runs/bs256
  python train.py --temperature 0.1 --out runs/tau0.1

Resuming: the full training state (model, optimizer, epoch, RNG) is written to
<out>/ckpt_last.pt after every epoch. Re-running the same command picks up from
there automatically, so a Slurm job that hits its time limit can simply be resubmitted.
<out>/ckpt.pt holds the model weights only (what linear_eval.py loads).
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import transforms
from torchvision.datasets import CIFAR10

from simclr import NORM, SimCLR, TwoViews, get_augmentation, nt_xent


class LARS(torch.optim.Optimizer):
    """Minimal LARS (You et al., 2017) with momentum, as used in the paper.

    BN params and biases (ndim <= 1) are excluded from weight decay and trust-ratio
    scaling, which is the standard SimCLR recipe. The trust ratio is computed with
    torch.where so there is no GPU->CPU sync per parameter.
    """

    def __init__(self, params, lr, momentum=0.9, weight_decay=1e-6, eta=1e-3):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, eta=eta))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                d = p.grad
                if p.ndim > 1:  # weights only
                    d = d.add(p, alpha=g["weight_decay"])
                    pn, dn = torch.linalg.vector_norm(p), torch.linalg.vector_norm(d)
                    ratio = torch.where((pn > 0) & (dn > 0), g["eta"] * pn / dn, torch.ones_like(pn))
                    d = d * ratio
                st = self.state[p]
                if "mu" not in st:
                    st["mu"] = torch.zeros_like(p)
                buf = st["mu"]
                buf.mul_(g["momentum"]).add_(d)
                p.add_(buf, alpha=-g["lr"])


def lr_at(step, total, warmup, base_lr):
    """Linear warmup then cosine decay without restarts (paper Sec. 2.3)."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * t))


# --------------------------------------------------------------- kNN monitor
@torch.no_grad()
def _features(encoder, loader, dev, amp_dtype):
    encoder.eval()
    fs, ys = [], []
    for x, y in loader:
        x = x.to(dev, non_blocking=True).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=dev, dtype=amp_dtype, enabled=amp_dtype is not None):
            h = encoder(x)
        fs.append(F.normalize(h.float(), dim=1))
        ys.append(y.to(dev))
    return torch.cat(fs), torch.cat(ys)


@torch.no_grad()
def knn_acc(encoder, bank_loader, query_loader, dev, amp_dtype, k=200, t=0.1, n_cls=10):
    """Weighted kNN accuracy on h (Wu et al., 2018). A cheap progress monitor only:
    the bank is the 45k train split and the queries are the 5k val split, so the
    test set is never touched during training."""
    fb, yb = _features(encoder, bank_loader, dev, amp_dtype)
    fq, yq = _features(encoder, query_loader, dev, amp_dtype)
    correct = 0
    for i in range(0, len(fq), 1000):
        sim = fq[i:i + 1000] @ fb.t()
        w, idx = sim.topk(k, dim=1)
        w = (w / t).exp()
        votes = torch.zeros(len(idx), n_cls, device=dev)
        votes.scatter_add_(1, yb[idx], w)
        correct += (votes.argmax(1) == yq[i:i + 1000]).sum().item()
    return correct / len(fq)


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
    ap.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16",
                    help="bf16 is native on A100 and needs no grad scaler")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (faster, slow first epoch)")
    ap.add_argument("--knn-every", type=int, default=10, help="kNN monitor every N epochs (0 = off)")
    ap.add_argument("--save-every", type=int, default=1, help="write resumable ckpt_last.pt every N epochs")
    ap.add_argument("--no-resume", action="store_true", help="ignore an existing ckpt_last.pt")
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop after N steps")
    ap.add_argument("--fake-data", action="store_true", help="debug: random images instead of CIFAR-10")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):  # PyTorch >= 2.9 API
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        torch.backends.cudnn.conv.fp32_precision = "tf32"
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[args.amp]
    if dev == "cpu":
        amp_dtype = None
    os.makedirs(args.out, exist_ok=True)

    # ------------------------------------------------------------------ data
    aug = get_augmentation(args.color_strength, use_color=not args.no_color)
    plain = transforms.Compose([transforms.ToTensor(), NORM])
    if args.fake_data:
        from torchvision.datasets import FakeData
        ds = FakeData(2048, (3, 32, 32), 10, transform=TwoViews(aug))
        bank_ds = query_ds = FakeData(512, (3, 32, 32), 10, transform=plain)
    else:
        # download=False: run prepare_data.py on a login node first (compute nodes often have no internet)
        ds = CIFAR10(args.data, train=True, download=False, transform=TwoViews(aug))
        full_plain = CIFAR10(args.data, train=True, download=False, transform=plain)
        # same 45k/5k split as linear_eval.py
        tr_idx, va_idx = random_split(range(50000), [45000, 5000], generator=torch.Generator().manual_seed(0))
        bank_ds, query_ds = Subset(full_plain, list(tr_idx)), Subset(full_plain, list(va_idx))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                    num_workers=args.workers, pin_memory=(dev == "cuda"),
                    persistent_workers=args.workers > 0)
    mk = lambda d: DataLoader(d, batch_size=1000, num_workers=min(4, args.workers), pin_memory=(dev == "cuda"))
    bank_dl, query_dl = mk(bank_ds), mk(query_ds)

    # ----------------------------------------------------------------- model
    model = SimCLR(head=args.head).to(dev).to(memory_format=torch.channels_last)
    fwd = torch.compile(model) if args.compile else model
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
    scaler = torch.amp.GradScaler(enabled=(amp_dtype == torch.float16))

    steps_per_epoch = len(dl)
    total = args.epochs * steps_per_epoch
    warmup = args.warmup_epochs * steps_per_epoch

    # ---------------------------------------------------------------- resume
    last = f"{args.out}/ckpt_last.pt"
    start_epoch, elapsed = 0, 0.0
    if os.path.exists(last) and not args.no_resume:
        # load to CPU: RNG states must stay CPU ByteTensors; load_state_dict moves weights and
        # optimizer state onto the parameters' device itself
        st = torch.load(last, map_location="cpu", weights_only=False)
        if st["args"]["epochs"] != args.epochs or st["args"]["batch_size"] != args.batch_size:
            raise SystemExit(f"{last} was made with different --epochs/--batch-size; use --no-resume or a new --out")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        torch.set_rng_state(st["rng_cpu"].cpu())
        if dev == "cuda" and st.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(st["rng_cuda"].cpu())
        start_epoch, elapsed = st["epoch"], st["elapsed"]
        print(f"resumed from {last} at epoch {start_epoch}")
        log = open(f"{args.out}/log.csv", "a")
    else:
        json.dump(vars(args), open(f"{args.out}/args.json", "w"), indent=2)
        log = open(f"{args.out}/log.csv", "w")
        log.write("epoch,loss,contrastive_acc,lr,knn_val_acc,epoch_s,time_s\n")

    step = start_epoch * steps_per_epoch
    t0 = time.time() - elapsed
    for epoch in range(start_epoch, args.epochs):
        model.train()
        te = time.time()
        tot_loss = torch.zeros((), device=dev)
        tot_acc, n = 0.0, 0
        for (x1, x2), _ in dl:  # labels are never used
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, warmup, base_lr)
            x = torch.cat([x1, x2]).to(dev, non_blocking=True).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type=dev, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
                _, z = fwd(x)
            loss, acc = nt_xent(z[: len(x1)].float(), z[len(x1):].float(), args.temperature)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += loss.detach()
            tot_acc += acc
            n += 1
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        tot_loss = tot_loss.item()
        epoch_s = time.time() - te

        knn = ""
        if args.knn_every and ((epoch + 1) % args.knn_every == 0 or epoch + 1 == args.epochs):
            knn = f"{knn_acc(model.encoder, bank_dl, query_dl, dev, amp_dtype):.4f}"

        msg = (f"{epoch+1},{tot_loss/n:.4f},{tot_acc/n:.4f},{opt.param_groups[0]['lr']:.4f},"
               f"{knn},{epoch_s:.1f},{time.time()-t0:.0f}")
        log.write(msg + "\n"); log.flush()
        print(f"epoch {epoch+1}/{args.epochs} loss {tot_loss/n:.4f} contrastive_acc {tot_acc/n:.3f} "
              f"{'knn_val ' + knn + ' ' if knn else ''}({epoch_s:.1f}s)", flush=True)

        done = epoch + 1 == args.epochs or (args.max_steps and step >= args.max_steps)
        if (epoch + 1) % args.save_every == 0 or done:
            state = dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                         epoch=epoch + 1, elapsed=time.time() - t0, args=vars(args),
                         rng_cpu=torch.get_rng_state(),
                         rng_cuda=torch.cuda.get_rng_state() if dev == "cuda" else None)
            torch.save(state, last + ".tmp")
            os.replace(last + ".tmp", last)  # atomic: a kill mid-write never corrupts the checkpoint
        if (epoch + 1) % 25 == 0 or done:
            torch.save(model.state_dict(), f"{args.out}/ckpt.pt")
        if done:
            break
    open(f"{args.out}/DONE", "w").close()


if __name__ == "__main__":
    main()
