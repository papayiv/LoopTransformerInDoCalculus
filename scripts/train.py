#!/usr/bin/env python3
"""Build the collection and train the loop transformer without Jupyter (CPU).

    python scripts/train.py                      # 2500 models, 40 epochs → results/loop_transformer.pt
    python scripts/train.py --models 400 --epochs 5   # quick check

The notebook loads results/loop_transformer.pt if it exists.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT.parent / "rlc_project" / "RLC.lab", ROOT.parent / "euler-quadrants-lab" / "src"):
    if p.exists():
        sys.path.insert(0, str(p))

from scmformer import collection  # noqa: E402
from scmformer.model import LoopConfig  # noqa: E402
from scmformer.train import TrainConfig, save, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=int, default=2500)
    ap.add_argument("--val-models", type=int, default=250)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--loops", type=int, default=4)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    cols = {}
    for k, n, seed in (("train", a.models, 1), ("val", a.val_models, 2)):
        path = data / f"{k}.npz"
        if path.exists() and len(collection.Collection.load(path).group) == 2 * n:
            cols[k] = collection.Collection.load(path)
        else:
            print(f"building {k}: {n} models")
            cols[k] = collection.build(n, seed=seed, verbose=True)
            cols[k].save(path)
    cfg = TrainConfig(epochs=a.epochs, threads=a.threads)
    model, hist = train(cols["train"], cols["val"], LoopConfig(loops=a.loops), cfg)
    (ROOT / "results").mkdir(exist_ok=True)
    save(model, hist, ROOT / "results" / "loop_transformer.pt", cfg)
    print("saved results/loop_transformer.pt")


if __name__ == "__main__":
    main()
