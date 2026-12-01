#!/usr/bin/env python3
"""Pools of the third version: features only (no raw cells), plus wide random SCMs.

    python scripts/build_data_v3.py                       # data/pools_v3/<family>_{train,val,test}.npz
    python scripts/build_data_v3.py --families random_big # one family

The ten families of version 2 are stored with N = 12 columns, ``random_big``
(random SCMs with 13–20 columns) with N = 20; :meth:`Collection.pad` aligns them.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scmformer import collection  # noqa: E402

MODELS = {"rlc": 700, "euler": 700, "random": 900, "maxwell": 500, "yeoh": 500, "wave": 500,
          "acoustic": 500, "burgers": 500, "navier": 500, "quarter_car": 500, "random_big": 900}
N_COLUMNS = {"random_big": 20}
SPLITS = {"train": (1.0, 11), "val": (0.08, 12), "test": (0.15, 13)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--families", nargs="*", default=list(MODELS))
    a = ap.parse_args()
    out = ROOT / "data" / "pools_v3"
    out.mkdir(parents=True, exist_ok=True)
    for f in a.families:
        for split, (frac, seed) in SPLITS.items():
            path = out / f"{f}_{split}.npz"
            if path.exists():
                continue
            n = max(4, int(round(MODELS[f] * frac * a.scale)))
            t = time.time()
            col = collection.build(n, seed=seed * 1000 + collection.ALL_FAMILIES.index(f), mix={f: 1.0},
                                   raw=False, n_max=N_COLUMNS.get(f, collection.N_MAX))
            col.save(path)
            print(f"{f:12s} {split:5s} {n:4d} models  {time.time() - t:6.1f}s", flush=True)


if __name__ == "__main__":
    main()
