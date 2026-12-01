#!/usr/bin/env python3
"""Train every model of the hypothesis experiments (resumable: finished runs are skipped).

    python scripts/run_experiments.py --worker A     # Perceiver pure / hybrid on everything (H2)
    python scripts/run_experiments.py --worker B     # loop transformer runs (H1, H2) and the L × K grid (H3)
    python scripts/run_experiments.py --worker C     # Perceiver with the learned do-embedding of pairs (H2)
    python scripts/run_experiments.py --worker D     # H3 on the full data: L = 256 / 16, one iteration

Checkpoints: results/runs/<name>.pt.  Scoring: scripts/score_experiments.py.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scmformer.collection import BASE_FAMILIES, FAMILIES  # noqa: E402
from scmformer.experiments import H3_GRID, fit, load_pools, subsample_groups  # noqa: E402
from scmformer.model import LoopConfig  # noqa: E402
from scmformer.perceiver import PerceiverConfig  # noqa: E402
from scmformer.team_sources import TEAM_FAMILIES  # noqa: E402

POOLS = ROOT / "data" / "pools"
RUNS = ROOT / "results" / "runs"
LOOP_EPOCHS, PERC_EPOCHS, GRID_EPOCHS, GRID_SAMPLES = 40, 20, 12, 3000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["A", "B", "C", "D"], required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--hybrid-epochs", type=int, default=PERC_EPOCHS)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    everything = load_pools(POOLS, FAMILIES, "train")
    val_all = subsample_groups(load_pools(POOLS, FAMILIES, "val"), 600, seed=1)
    if a.worker == "D":                    # H3 on the full data with the learned do-embedding, 8 epochs
        for L in (256, 16):
            fit(f"h3full_pool_L{L}_K1", PerceiverConfig(pair_pool=True, latents=L, loops=1), everything, val_all,
                RUNS, 8, lr=1e-3)
        return
    if a.worker == "C":
        fit("perceiver_pool_L64_K4", PerceiverConfig(pair_pool=True), everything, val_all, RUNS, PERC_EPOCHS, lr=1e-3)
        return
    if a.worker == "A":
        fit("perceiver_L64_K4", PerceiverConfig(), everything, val_all, RUNS, PERC_EPOCHS, lr=1e-3)
        fit("perceiver_hybrid_L64_K4", PerceiverConfig(hybrid=True), everything, val_all, RUNS, a.hybrid_epochs,
            lr=1e-3)
        return
    # ---- worker B --------------------------------------------------------
    base = load_pools(POOLS, BASE_FAMILIES, "train")
    val_base = load_pools(POOLS, BASE_FAMILIES, "val")
    budget = len(base)
    fit("loop_base", LoopConfig(), base, val_base, RUNS, LOOP_EPOCHS)                       # first version
    for held in TEAM_FAMILIES:                                                               # H1: LOPO
        fams = list(BASE_FAMILIES) + [f for f in TEAM_FAMILIES if f != held]
        tr = subsample_groups(load_pools(POOLS, fams, "train"), budget, seed=FAMILIES.index(held))
        fit(f"loop_lopo_{held}", LoopConfig(), tr, val_base, RUNS, LOOP_EPOCHS)
    fit("loop_all", LoopConfig(), everything, val_all, RUNS, LOOP_EPOCHS)                    # H2 baseline
    small = subsample_groups(everything, GRID_SAMPLES, seed=7)                               # H3 grid
    for L, K in H3_GRID:
        fit(f"grid_L{L}_K{K}", PerceiverConfig(latents=L, loops=K), small, val_all, RUNS, GRID_EPOCHS, lr=1e-3)
    fit("grid_loop", LoopConfig(), small, val_all, RUNS, GRID_EPOCHS * 3)


if __name__ == "__main__":
    main()
