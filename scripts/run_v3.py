#!/usr/bin/env python3
"""Training runs of the third version (resumable: finished runs are skipped).

    python scripts/run_v3.py --run v3_frozen      # Feature Perceiver, latents of the v2 Perceiver frozen
    python scripts/run_v3.py --run v3_scratch     # the same, latents trained from a random start (ablation)
    python scripts/run_v3.py --run loop_v3        # loop transformer on the same v3 pools (fair baseline)

All runs see the same data: data/pools_v3 – ten families of v2 (N = 12) and random_big (13–20 columns, N = 20).
Checkpoints: results/runs/<name>.pt.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scmformer.collection import ALL_FAMILIES, FAMILIES  # noqa: E402
from scmformer.experiments import load_pools, subsample_groups  # noqa: E402
from scmformer.feature_perceiver import FeatPerceiverConfig, FeaturePerceiver, load_v2_latents  # noqa: E402
from scmformer.model import LoopConfig  # noqa: E402
from scmformer.train import TrainConfig, save, train  # noqa: E402

POOLS = ROOT / "data" / "pools_v3"
RUNS = ROOT / "results" / "runs"
V2_PERCEIVER = RUNS / "perceiver_pool_L64_K4.pt"


def data(split: str, n_val: int = 0):
    small = load_pools(POOLS, FAMILIES, split)
    big = load_pools(POOLS, ["random_big"], split)
    if n_val:
        small, big = subsample_groups(small, n_val, seed=1), subsample_groups(big, n_val // 6, seed=1)
    return [small, big]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=["v3_frozen", "v3_scratch", "v3_both", "loop_v3", "v3_frozen_40"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    path = RUNS / f"{a.run}.pt"
    if path.exists():
        print("exists:", path)
        return
    tr, va = data("train"), data("val", n_val=600)
    print(f"== {a.run}: {sum(len(c) for c in tr)} samples ({[len(c) for c in tr]}), {a.epochs} epochs", flush=True)
    init, cfg = None, None
    prev_hist = []
    if a.run == "v3_frozen_40":              # 20 more epochs of v3_frozen (second OneCycle, peak lr / 2)
        from scmformer.train import load
        init, prev_hist = load(RUNS / "v3_frozen.pt")
        init.set_frozen(True)
        cfg, lr = init.cfg, a.lr / 2
    elif a.run == "loop_v3":
        cfg = LoopConfig()
        lr = 2e-3
    else:
        cfg = FeatPerceiverConfig(freeze_latents=a.run != "v3_scratch",
                                  schedule="both" if a.run == "v3_both" else "node_then_pair")
        init = FeaturePerceiver(cfg)
        if a.run != "v3_scratch":
            copied = load_v2_latents(init, V2_PERCEIVER, freeze=True)
            print(f"   frozen from {V2_PERCEIVER.name}: {len(copied)} tensors, trainable/frozen = {init.n_params()}")
        lr = a.lr
    tcfg = TrainConfig(epochs=a.epochs, lr=lr, threads=a.threads)
    model, hist = train(tr, va, cfg, tcfg, init=init)
    if prev_hist:
        t0, e0 = prev_hist[-1]["time_s"], prev_hist[-1]["epoch"]
        hist = prev_hist + [dict(h, epoch=h["epoch"] + e0, time_s=h["time_s"] + t0) for h in hist]
    hist[-1]["total_time_s"] = hist[-1]["time_s"]
    save(model, hist, path, tcfg)
    print("saved", path)


if __name__ == "__main__":
    main()
