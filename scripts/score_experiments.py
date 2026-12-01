#!/usr/bin/env python3
"""Score every trained run on the held-out test pools → results/v2/*.csv.

    python scripts/score_experiments.py            # all available runs
    python scripts/score_experiments.py --no-ilp   # skip the (slow) ILP scoring

Threshold metrics (``Γ ≥ 0.5``) for every run and iteration; the DAG metric
(lab-3 ILP, up to 5 parents) for the three main models of H2 on one view per
test model.  H4: 100 random SCMs with 14–20 variables (12–20 columns after the augmentation's column drop).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from scmformer import collection, graphs, sources  # noqa: E402
from scmformer.collection import BASE_FAMILIES, FAMILIES, Collection  # noqa: E402
from scmformer.experiments import load_pools, score  # noqa: E402
from scmformer.team_sources import TEAM_FAMILIES  # noqa: E402
from scmformer.train import load  # noqa: E402

RUNS, OUT, POOLS = ROOT / "results" / "runs", ROOT / "results" / "v2", ROOT / "data" / "pools"
MAIN = ["loop_all", "perceiver_L64_K4", "perceiver_pool_L64_K4", "perceiver_hybrid_L64_K4"]


def big_random(n_models=100, seed=99) -> Collection:
    gens = {"big": lambda rng: sources.random_case(rng, n_vars=int(rng.integers(14, 21)))}
    return collection.build(n_models, seed=seed, mix={"big": 1.0}, generators=gens, n_max=20,
                            raw_rows=(32, 6), n_views=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ilp", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    test = load_pools(POOLS, FAMILIES, "test")
    runs = sorted(p.stem for p in RUNS.glob("*.pt"))
    print("runs:", runs)
    # ---- threshold metrics, every run, every iteration -----------------
    frames = []
    for r in runs:
        path = OUT / f"thr_{r}.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
            continue
        model, hist = load(RUNS / f"{r}.pt")
        if r.startswith("loop_lopo_"):
            held = r[len("loop_lopo_"):]
            col = test.where([held])
        else:
            col = test
        df = score(model, col).assign(run=r)
        df.to_csv(path, index=False)
        frames.append(df)
        print(f"{r:28s} F1(last) {df[df.loop == df.loop.max()].f1.mean():.3f}", flush=True)
    pd.concat(frames).to_csv(OUT / "threshold_all.csv", index=False)
    # ---- histories ---------------------------------------------------
    hist_rows = []
    for r in runs:
        _, hist = load(RUNS / f"{r}.pt")
        for h in hist:
            hist_rows.append(dict(run=r, **{k: v for k, v in h.items() if not isinstance(v, (list, dict))}))
    pd.DataFrame(hist_rows).to_csv(OUT / "histories.csv", index=False)
    # ---- H4: larger graphs -------------------------------------------
    path = OUT / "h4_big.csv"
    if not path.exists() and all((RUNS / f"{r}.pt").exists() for r in MAIN + ["loop_base"]):
        big = big_random()
        frames = []
        for r in MAIN + ["loop_base"]:
            if (RUNS / f"{r}.pt").exists():
                model, _ = load(RUNS / f"{r}.pt")
                frames.append(score(model, big, batch=32).assign(run=r))
        pd.concat(frames).to_csv(path, index=False)
    # ---- ILP DAG metric for the main models --------------------------
    if not a.no_ilp:
        one_view = test.subset(np.flatnonzero(np.r_[True, test.group[1:] != test.group[:-1]]))
        for r in MAIN + ["loop_base"]:
            path = OUT / f"ilp_{r}.csv"
            if path.exists() or not all((RUNS / f"{q}.pt").exists() for q in MAIN):
                continue
            model, _ = load(RUNS / f"{r}.pt")
            G, _ = _predict_last(model, one_view)
            rows = []
            for k in range(len(one_view)):
                n = int(one_view.mask[k].sum())
                names = [str(i) for i in range(n)]
                truth = graphs.edges_from_matrix(one_view.Z[k, :n, :n], names)
                est = graphs.ilp_graph(G[k, :n, :n], names, max_parents=5, max_candidates=7)[0].edges()
                rows.append(dict(sample=k, family=FAMILIES[one_view.family[k]], n_vars=n, run=r,
                                 **graphs.metrics(est, truth)))
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"ILP {r}: F1 {pd.DataFrame(rows).f1.mean():.3f}", flush=True)


def _predict_last(model, col, batch=128):
    from scmformer.pipeline import col_batch
    out = []
    for s in range(0, len(col), batch):
        idx = np.arange(s, min(s + batch, len(col)))
        G, M = model.predict_batch(col_batch(col, idx))
        out.append(G[-1])
    return np.concatenate(out), None


if __name__ == "__main__":
    main()
