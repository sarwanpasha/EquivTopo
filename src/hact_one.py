import argparse
from hact import train, W
ap = argparse.ArgumentParser()
for k in ("--dataset", "--task", "--variant"): ap.add_argument(k)
ap.add_argument("--seed", type=int); ap.add_argument("--lr", type=float)
a = ap.parse_args()
train(a.dataset, a.seed, a.lr, 100, W + "/results")
