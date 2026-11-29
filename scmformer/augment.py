"""Augmentation: one simulated model gives many samples of the collection.

* :func:`drop_columns` – a column becomes unobserved; the target graph is its
  *latent projection*: every parent of the removed column is joined to every
  child of it (``a → h → b`` becomes ``a → b``).  The data are just the
  remaining columns, so data and target stay consistent.
* :func:`permute` – the order of columns is arbitrary; the network must not rely on it.
* :func:`view` – a random subset of interventions and a random subsample of rows.
  Two views of the same model are the pair for the stability term of the loss.
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import numpy as np

from rlcfreq.structure import OBS, regime_name

from .sources import Case

__all__ = ["latent_projection", "drop_columns", "permute", "view", "random_views"]


def latent_projection(edges: Iterable, removed: Iterable[str]) -> set:
    """Edges among the kept columns after removing ``removed`` one by one.

    Removing ``h``: add ``a → b`` for every ``a → h``, ``h → b`` (``a ≠ b``),
    then delete the edges of ``h``.  For a DAG the result does not depend on
    the order of removal and stays a DAG.
    """
    E = set(edges)
    for h in removed:
        pa = {a for a, b in E if b == h}
        ch = {b for a, b in E if a == h}
        E = {(a, b) for a, b in E if h not in (a, b)} | {(a, b) for a in pa for b in ch if a != b}
    return E


def drop_columns(case: Case, removed: Sequence[str]) -> Case:
    removed = [r for r in removed if r in case.variables]
    keep = [v for v in case.variables if v not in removed]
    regimes = {}
    for r, df in case.regimes.items():
        if any(r == regime_name(h) for h in removed):
            continue
        regimes[r] = df[keep]
    return Case(case.name + (f"−{{{','.join(removed)}}}" if removed else ""), case.family, keep,
                latent_projection(case.edges, removed), regimes,
                roots=tuple(v for v in case.roots if v in keep), meta=dict(case.meta, dropped=list(removed)))


def permute(case: Case, rng: np.random.Generator) -> Case:
    order = [str(v) for v in rng.permutation(case.variables)]
    return Case(case.name, case.family, order, set(case.edges),
                {r: df[order] for r, df in case.regimes.items()}, case.roots, dict(case.meta))


def view(case: Case, intervened: Sequence[str], n_rows: Optional[int] = None,
         rng: Optional[np.random.Generator] = None) -> Case:
    """Keep the observational regime and ``do(X_j)`` for ``j ∈ intervened``; subsample rows."""
    rng = rng or np.random.default_rng(0)
    regimes = {}
    for r in [OBS] + [regime_name(j) for j in intervened]:
        df = case.regimes[r]
        if n_rows is not None and n_rows < len(df):
            df = df.iloc[np.sort(rng.choice(len(df), n_rows, replace=False))].reset_index(drop=True)
        regimes[r] = df
    return Case(case.name, case.family, list(case.variables), set(case.edges), regimes,
                case.roots, dict(case.meta, intervened=list(intervened)))


def random_views(case: Case, rng: np.random.Generator, n_views: int = 2, max_drop: int = 2,
                 min_rows: int = 150) -> List[Case]:
    """Views of one model for the collection: same columns (after a random drop and
    permutation), different interventions and rows."""
    k = len(case.variables)
    n_drop = int(rng.integers(0, min(max_drop, k - 4) + 1)) if k > 4 else 0
    c = drop_columns(case, [str(v) for v in rng.choice(case.variables, n_drop, replace=False)] if n_drop else [])
    c = permute(c, rng)
    out = []
    n_all = len(c.regimes[OBS])
    for _ in range(n_views):
        frac = rng.choice([0.0, rng.uniform(0.2, 0.8), 1.0], p=[0.15, 0.55, 0.30])
        m = int(round(frac * len(c.variables)))
        targets = [str(v) for v in rng.choice(c.variables, m, replace=False)] if m else []
        out.append(view(c, targets, int(rng.integers(min(min_rows, n_all), n_all + 1)), rng))
    return out
