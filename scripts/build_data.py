#!/usr/bin/env python3
"""Build per-family pools of the extended collection (features + raw cells).

    python scripts/build_data.py                 # data/pools/<family>_{train,val,test}.npz
    python scripts/build_data.py --scale 0.2     # quick check

Each family is simulated separately, so any training mix – the first version
(rlc, euler, random), everything, or leave-one-project-out – is a concatenation
of pools (:func:`scmformer.experiments.load_pools`).
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scmformer import collection  # noqa: E402

MODELS = {"rlc": 700, "euler": 700, "random": 900, "maxwell": 500, "yeoh": 500, "wave": 500,
          "acoustic": 500, "burgers": 500, "navier": 500, "quarter_car": 500}
SPLITS = {"train": (1.0, 11), "val": (0.08, 12), "test": (0.15, 13)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--families", nargs="*", default=list(MODELS))
    a = ap.parse_args()
    out = ROOT / "data" / "pools"
    out.mkdir(parents=True, exist_ok=True)
    for f in a.families:
        for split, (frac, seed) in SPLITS.items():
            path = out / f"{f}_{split}.npz"
            if path.exists():
                continue
            n = max(4, int(round(MODELS[f] * frac * a.scale)))
            t = time.time()
            col = collection.build(n, seed=seed * 1000 + collection.FAMILIES.index(f), mix={f: 1.0})
            col.save(path)
            print(f"{f:12s} {split:5s} {n:4d} models  {time.time() - t:6.1f}s", flush=True)


if __name__ == "__main__":
    main()
