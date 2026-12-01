"""Hypothesis experiments of the second version (pools → runs → tables).

H1  *More, more diverse data reduces overfitting.*  Leave-one-project-out:
    the loop transformer trained on the first-version families
    (``rlc, euler, random``) vs. the same plus six of the seven team families,
    tested on the held-out team family (physics it has never seen); the
    training budget (number of samples) is the same in both arms.
H2  *A Perceiver on raw cells can replace the hand-made features.*
    Perceiver (pure), Perceiver + hand-made features (hybrid) and the loop
    transformer, all trained on the whole extended collection.
H3  *A big latent array gives the graph in one iteration.*  Grid
    ``L ∈ {16, 64, 256} × K ∈ {1, 4}``; per-iteration quality.
H4  *No dependence on the input dimension.*  Models trained on ≤ 12 columns,
    tested on random SCMs with 14–20 columns.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import graphs
from .collection import BASE_FAMILIES, FAMILIES, Collection
from .pipeline import col_batch
from .team_sources import TEAM_FAMILIES

__all__ = ["load_pools", "subsample_groups", "fit", "score", "score_table", "H3_GRID"]

H3_GRID = [(L, K) for L in (16, 64, 256) for K in (1, 4)]


def load_pools(root: Path, families: Iterable[str], split: str) -> Collection:
    return Collection.concat([Collection.load(Path(root) / f"{f}_{split}.npz") for f in families])


def subsample_groups(col: Collection, n_samples: int, seed: int = 0) -> Collection:
    """Random models (both views kept) until ``n_samples`` samples."""
    rng = np.random.default_rng(seed)
    groups = rng.permutation(np.unique(col.group))
    take, count = [], 0
    for g in groups:
        k = np.flatnonzero(col.group == g)
        take.append(k)
        count += len(k)
        if count >= n_samples:
            break
    return col.subset(np.sort(np.concatenate(take)))


def fit(name: str, model_cfg, train_col: Collection, val_col: Optional[Collection], out: Path,
        epochs: int, threads: int = 0, verbose: bool = True, **train_kw):
    """Train (or load if ``out/name.pt`` exists)."""
    from .train import TrainConfig, load, save, train
    path = Path(out) / f"{name}.pt"
    if path.exists():
        return load(path)
    cfg = TrainConfig(epochs=epochs, threads=threads, **train_kw)
    t = time.time()
    if verbose:
        print(f"== {name}: {len(train_col)} samples, {epochs} epochs", flush=True)
    model, hist = train(train_col, val_col, model_cfg, cfg, verbose=verbose)
    hist[-1]["total_time_s"] = time.time() - t
    path.parent.mkdir(parents=True, exist_ok=True)
    save(model, hist, path, cfg)
    return model, hist


def score(model, col: Collection, ilp: bool = False, batch: int = 128, draws: int = 1) -> pd.DataFrame:
    """Per sample and loop: ``shd, precision, recall, f1`` (``ilp`` – DAG via the lab-3 ILP,
    otherwise ``Γ ≥ 0.5``) plus ``family, n_vars, frac_do``."""
    rows = []
    kw = dict(draws=draws) if getattr(model.cfg, "kind", "loop") == "perceiver" else {}
    for s in range(0, len(col), batch):
        idx = np.arange(s, min(s + batch, len(col)))
        G, _ = model.predict_batch(col_batch(col, idx), **kw)
        for b, k in enumerate(idx):
            n = int(col.mask[k].sum())
            names = [str(a) for a in range(n)]
            truth = graphs.edges_from_matrix(col.Z[k, :n, :n], names)
            n_do = int(len(np.unique(col.regime[k][col.regime[k] > 0]))) if col.regime is not None else -1
            for loop in range(G.shape[0]):
                g = G[loop, b, :n, :n]
                est = graphs.ilp_graph(g, names)[0].edges() if ilp else graphs.threshold_graph(g, names)
                fam = FAMILIES[col.family[k]] if col.family[k] >= 0 else "other"
                rows.append(dict(sample=int(k), family=fam, loop=loop + 1, n_vars=n,
                                 frac_do=n_do / n if n_do >= 0 else np.nan, **graphs.metrics(est, truth)))
    return pd.DataFrame(rows)


def score_table(df: pd.DataFrame, by: Sequence[str] = ("family",), last: bool = True) -> pd.DataFrame:
    """Mean F1 / SHD per group at the last loop (micro-F1 over edges is close; we report the mean)."""
    d = df[df.loop == df.loop.max()] if last else df
    return d.groupby(list(by))[["f1", "shd", "precision", "recall"]].mean()
