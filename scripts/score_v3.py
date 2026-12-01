#!/usr/bin/env python3
"""Score the v3 runs on the v3 test pools and on an observational-only test set.

    python scripts/score_v3.py                         # all runs found in results/runs
    python scripts/score_v3.py --runs loop_all v3_frozen

Outputs (results/v3/):
  thr_<run>.csv   per sample × loop, Γ ≥ 0.5, all test samples (with interventions as in the collection)
  ilp_<run>.csv   per sample, last loop, DAG by the lab-3 ILP, one view per model (≤ --ilp-max samples)
  obs_<run>.csv   per sample, last loop, ILP, *no interventions at all* (the CarDekho situation)
  summary_v3.json tables used by the notebook
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from scmformer import augment, collection  # noqa: E402
from scmformer.collection import ALL_FAMILIES, FAMILIES, GENERATORS, Collection, encode_case  # noqa: E402
from scmformer.experiments import load_pools, obs_only_cases  # noqa: E402
from scmformer.pipeline import evaluate  # noqa: E402
from scmformer.train import load  # noqa: E402

POOLS = ROOT / "data" / "pools_v3"
RUNS = ROOT / "results" / "runs"
OUT = ROOT / "results" / "v3"
DEFAULT_RUNS = ["loop_all", "loop_v3", "v3_frozen", "v3_scratch", "v3_frozen_40"]


def obs_only_collection(n_per_family: int = 30, seed: int = 77):
    """Per family a collection of fresh models, one view each, only the observational regime."""
    parts = []
    for f, cases in obs_only_cases(n_per_family, seed).items():
        n_max = 20 if f == "random_big" else collection.N_MAX
        rows = [encode_case(c, n_max) for c in cases]
        parts.append(Collection(*(np.stack([r[k] for r in rows]) for k in range(4)),
                                np.arange(len(cases)), np.full(len(cases), ALL_FAMILIES.index(f)),
                                [list(c.variables) for c in cases], [c.name for c in cases]))
    return parts


def one_view(col: Collection, max_n: int, seed: int = 0) -> Collection:
    idx = np.flatnonzero(np.r_[True, col.group[1:] != col.group[:-1]])      # first view of every model
    rng = np.random.default_rng(seed)
    if len(idx) > max_n:
        idx = np.sort(rng.choice(idx, max_n, replace=False))
    return col.subset(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    ap.add_argument("--ilp-max", type=int, default=600)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    small, big = load_pools(POOLS, FAMILIES, "test"), load_pools(POOLS, ["random_big"], "test")
    obs_path = OUT / "obs_test.npz"
    if obs_path.exists():
        obs_parts = [Collection.load(OUT / f"obs_test_{k}.npz") for k in range(len(ALL_FAMILIES))]
    else:
        obs_parts = obs_only_collection()
        for k, c in enumerate(obs_parts):
            c.save(OUT / f"obs_test_{k}.npz")
        np.savez(obs_path, done=1)
    for r in a.runs:
        path = RUNS / f"{r}.pt"
        if not path.exists():
            print("missing", path)
            continue
        model, _ = load(path)
        t = time.time()
        f = OUT / f"thr_{r}.csv"
        if not f.exists():
            pd.concat([evaluate(model, c, ilp=False) for c in (small, big)]).to_csv(f, index=False)
        f = OUT / f"ilp_{r}.csv"
        if not f.exists():
            parts = [one_view(small, a.ilp_max), one_view(big, a.ilp_max // 6)]
            pd.concat([evaluate(model, c, ilp=True, loops=[-1]) for c in parts]).to_csv(f, index=False)
        f = OUT / f"obs_{r}.csv"
        if not f.exists():
            pd.concat([evaluate(model, c, ilp=True, loops=[-1]) for c in obs_parts]).to_csv(f, index=False)
        print(f"{r}: scored in {time.time() - t:.0f} s", flush=True)
    summarise(a.runs)


def summarise(runs):
    out = {}
    for kind in ("thr", "ilp", "obs"):
        tab = {}
        for r in runs:
            f = OUT / f"{kind}_{r}.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f)
            d = d[d.loop == d.loop.max()]
            fam = d.groupby("family")[["f1", "shd"]].mean()
            tab[r] = {"F1 по семействам": fam.f1.round(4).to_dict(), "SHD по семействам": fam.shd.round(3).to_dict(),
                      "F1 среднее (10 семейств v2)": round(float(fam.f1.reindex(FAMILIES).mean()), 4),
                      "SHD среднее (10 семейств v2)": round(float(fam.shd.reindex(FAMILIES).mean()), 3),
                      "F1 random_big": round(float(fam.f1.get("random_big", np.nan)), 4)}
        out[kind] = tab
    per_loop = {}
    for r in runs:
        f = OUT / f"thr_{r}.csv"
        if f.exists():
            d = pd.read_csv(f)
            per_loop[r] = d[d.family != "random_big"].groupby("loop").f1.mean().round(4).to_dict()
    out["thr_per_loop"] = per_loop
    (OUT / "summary_v3.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: {r: {kk: vv for kk, vv in v.items() if "среднее" in kk or "big" in kk}
                          for r, v in t.items()} for k, t in out.items() if k != "thr_per_loop"},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
