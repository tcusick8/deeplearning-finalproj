"""Download CIFAR-10 once, on a node with internet (e.g. the Slurm login node).

  python prepare_data.py --data ./data

train.py / linear_eval.py / supervised.py use download=False, so compute-node jobs
never hit the network and parallel jobs never race on the same download.
"""
import argparse

from torchvision.datasets import CIFAR10

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="./data")
args = ap.parse_args()
tr = CIFAR10(args.data, train=True, download=True)
te = CIFAR10(args.data, train=False, download=True)
print(f"ok: {len(tr)} train / {len(te)} test images in {args.data}")
