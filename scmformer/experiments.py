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
from .collection import BASE_FAMILIES, FAMILIES, ALL_FAMILIES, Collection
from .pipeline import col_batch
from .team_sources import TEAM_FAMILIES

__all__ = ["obs_only_cases", "pc_baseline", "load_pools", "subsample_groups", "fit", "score", "score_table", "H3_GRID"]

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
                fam = ALL_FAMILIES[col.family[k]] if col.family[k] >= 0 else "other"
                rows.append(dict(sample=int(k), family=fam, loop=loop + 1, n_vars=n,
                                 frac_do=n_do / n if n_do >= 0 else np.nan, **graphs.metrics(est, truth)))
    return pd.DataFrame(rows)


def score_table(df: pd.DataFrame, by: Sequence[str] = ("family",), last: bool = True) -> pd.DataFrame:
    """Mean F1 / SHD per group at the last loop (micro-F1 over edges is close; we report the mean)."""
    d = df[df.loop == df.loop.max()] if last else df
    return d.groupby(list(by))[["f1", "shd", "precision", "recall"]].mean()


def obs_only_cases(n_per_family: int = 30, seed: int = 77) -> Dict[str, list]:
    """Fresh models of every family (incl. ``random_big``), one view each with **no interventions**:
    a random drop of ≤ 2 columns, a permutation, only the observational regime – the situation of a
    real observational data set such as CarDekho."""
    from . import augment
    from .collection import GENERATORS
    rng = np.random.default_rng(seed)
    out = {}
    for f in ALL_FAMILIES:
        cases = []
        for _ in range(n_per_family):
            case = GENERATORS[f](rng)
            k = len(case.variables)
            n_drop = int(rng.integers(0, min(2, k - 4) + 1)) if k > 4 else 0
            c = augment.drop_columns(case, [str(v) for v in rng.choice(case.variables, n_drop, replace=False)]
                                     if n_drop else [])
            cases.append(augment.view(augment.permute(c, rng), [], None, rng))
        out[f] = cases
    return out


def pc_baseline(df: pd.DataFrame, alpha: float = 0.01, seed: int = 0):
    """PC algorithm (causal-learn, Fisher-z test) on observational data – a classical reference.

    Returns ``(directed, undirected)`` edge sets; for scoring directed F1 the undirected edges of the
    CPDAG are oriented at random (``seed``) – PC cannot orient them without interventions.
    """
    from causallearn.search.ConstraintBased.PC import pc
    X = df.to_numpy(float)
    X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
    G = pc(X, alpha=alpha, indep_test="fisherz", show_progress=False, stable=True).G.graph
    v = list(df.columns)
    directed, undirected = set(), set()
    for i in range(len(v)):
        for j in range(len(v)):
            if G[i, j] == -1 and G[j, i] == 1:          # i → j
                directed.add((v[i], v[j]))
            elif G[i, j] == -1 and G[j, i] == -1 and i < j:
                undirected.add((v[i], v[j]))
    rng = np.random.default_rng(seed)
    oriented = set(directed) | {(a, b) if rng.random() < 0.5 else (b, a) for a, b in undirected}
    return oriented, undirected
