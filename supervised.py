"""Supervised ResNet-18 baseline (the 'ceiling' for the linear-eval numbers).

Same encoder as SimCLR (CIFAR stem), trained end to end with labels using a standard
recipe: random crop (pad 4) + flip, SGD 0.1 / momentum 0.9 / wd 5e-4, cosine, 200 epochs.
Expect ~95% test accuracy. Takes ~10-15 s/epoch on an A100.

  python supervised.py --epochs 200 --out runs/supervised
"""
import argparse
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10

from simclr import NORM, make_encoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="runs/supervised")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fake-data", action="store_true", help="debug: random images instead of CIFAR-10")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    os.makedirs(args.out, exist_ok=True)

    tf_train = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                                   transforms.ToTensor(), NORM])
    tf_test = transforms.Compose([transforms.ToTensor(), NORM])
    if args.fake_data:
        from torchvision.datasets import FakeData
        train, test = FakeData(512, (3, 32, 32), 10, transform=tf_train), FakeData(128, (3, 32, 32), 10, transform=tf_test)
    else:
        train = CIFAR10(args.data, train=True, download=False, transform=tf_train)
        test = CIFAR10(args.data, train=False, download=False, transform=tf_test)
    dl = DataLoader(train, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.workers,
                    pin_memory=(dev == "cuda"), persistent_workers=args.workers > 0)
    tdl = DataLoader(test, batch_size=1000, num_workers=min(4, args.workers))

    enc, d = make_encoder()
    model = nn.Sequential(enc, nn.Linear(d, 10)).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * len(dl))

    last = f"{args.out}/ckpt_last.pt"
    start = 0
    if os.path.exists(last):
        st = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start = st["epoch"]
        print(f"resumed at epoch {start}")
    amp = dict(device_type=dev, dtype=torch.bfloat16, enabled=dev == "cuda")

    t0 = time.time()
    for epoch in range(start, args.epochs):
        model.train()
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True).contiguous(memory_format=torch.channels_last), y.to(dev)
            with torch.autocast(**amp):
                loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        print(f"epoch {epoch+1}/{args.epochs} loss {loss.item():.3f} ({time.time()-t0:.0f}s)", flush=True)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=epoch + 1),
                   last + ".tmp")
        os.replace(last + ".tmp", last)

    # test set is touched once, after training (no model selection on it)
    model.eval(); correct = 0
    with torch.no_grad(), torch.autocast(**amp):
        for x, y in tdl:
            correct += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()
    res = dict(test_acc=correct / len(test), epochs=args.epochs)
    print(json.dumps(res))
    json.dump(res, open(f"{args.out}/eval.json", "w"))


if __name__ == "__main__":
    main()
