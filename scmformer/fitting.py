"""Parameters of the SCM ``f_G(w, x)`` on a predicted graph, kept along the sequence of graphs.

Every column ``X_i`` with parents ``S`` gets the structural equation

    X_i = Σ_t w_t θ_t(X_S),     θ ∈ {1, X_j, X_j X_k, X_j X_k X_l, X_j / X_k},

a sparse regression on a library of terms (as in SINDy – Brunton, Proctor &
Kutz 2016; the Euler lab uses its weak form), terms chosen by greedy forward
selection.  The
library covers both projects: the RLC equations are linear, the Euler
equations need ratios ``m_x/ρ``, products ``(E + p)u`` and the cubic
``ρu²/2``.  Division is only by columns of one sign (``ρ > 0``).

Remark 2 of the assignment: along a sequence of graphs the models gain and
lose parameters.  :func:`fit_sequence` refits a column only when its parent
set changes and otherwise *keeps* the values of the previous step;
:func:`parameter_table` lists every parameter over the steps (``NaN`` where
it is absent).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement, permutations
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = ["Equation", "library", "fit_equation", "fit_graph", "predict", "fit_sequence",
           "parameter_table", "physical_parameters", "r2_table"]


@dataclass
class Equation:
    child: str
    parents: Tuple[str, ...]
    terms: Dict[str, float]            # term name -> coefficient (zeros dropped)
    r2: float
    kept: bool = False                 # True: copied from the previous step (parents unchanged)

    def __str__(self) -> str:
        rhs = " + ".join(f"{w:.4g}·{t}" if t != "1" else f"{w:.4g}" for t, w in self.terms.items()) or "0"
        return f"{self.child} = {rhs}"


def library(df: pd.DataFrame, parents: Sequence[str], degree: int = 3,
            ratios: bool = True) -> Dict[str, np.ndarray]:
    """Terms ``θ_t`` of the columns ``parents`` evaluated on ``df``."""
    X = {p: df[p].to_numpy(float) for p in parents}
    out = {"1": np.ones(len(df))}
    for d in range(1, degree + 1):
        for combo in combinations_with_replacement(parents, d):
            out["·".join(combo)] = np.prod([X[p] for p in combo], axis=0)
    if ratios:
        for a, b in permutations(parents, 2):
            xb = X[b]
            if xb.min() > 0 or xb.max() < 0:          # one sign: safe denominator
                out[f"{a}/{b}"] = X[a] / xb
    return out


def _eval_terms(terms: Mapping[str, float], df: pd.DataFrame, parents) -> np.ndarray:
    lib = library(df, parents)
    y = np.zeros(len(df))
    for t, w in terms.items():
        y = y + w * lib[t] if t in lib else y + w * _term(t, df)
    return y


def _term(t: str, df: pd.DataFrame) -> np.ndarray:
    if t == "1":
        return np.ones(len(df))
    if "/" in t:
        a, b = t.split("/")
        return df[a].to_numpy(float) / df[b].to_numpy(float)
    return np.prod([df[p].to_numpy(float) for p in t.split("·")], axis=0)


def fit_equation(df: pd.DataFrame, child: str, parents: Sequence[str], min_gain: float = 0.003,
                 max_terms: int = 4, degree: int = 3) -> Equation:
    """Greedy forward selection of library terms (always with an intercept).

    At every step the term that lowers the residual sum of squares most is
    added; the selection stops when the gain in ``R²`` is below ``min_gain``
    or ``max_terms`` terms are taken.  Sparse equations are easier to read and
    keep their physical meaning (``u = m_x/ρ`` rather than a cubic fit of it).
    """
    parents = tuple(parents)
    y = df[child].to_numpy(float)
    lib = library(df, parents, degree=degree)
    names = [t for t in lib if t != "1"]
    vy = max(np.var(y), 1e-300)

    def ls(sel):
        Th = np.column_stack([lib["1"]] + [lib[t] for t in sel])
        sc = np.linalg.norm(Th, axis=0)
        sc[sc == 0] = 1.0
        w = np.linalg.lstsq(Th / sc, y, rcond=None)[0] / sc
        return w, 1 - np.mean((y - Th @ w) ** 2) / vy

    sel: List[str] = []
    w, r2 = ls(sel)
    while len(sel) < max_terms:
        best = None
        for t in names:
            if t in sel:
                continue
            wt, r2t = ls(sel + [t])
            if best is None or r2t > best[2]:
                best = (t, wt, r2t)
        if best is None or best[2] - r2 < min_gain:
            break
        sel.append(best[0])
        w, r2 = best[1], best[2]
    terms = {"1": float(w[0]), **{t: float(w[k + 1]) for k, t in enumerate(sel)}}
    return Equation(child, parents, terms, float(r2))


def fit_graph(edges: set, df: pd.DataFrame, variables: Sequence[str], **kw) -> Dict[str, Equation]:
    """One equation per column with parents; columns without parents are inputs."""
    parents = {v: tuple(sorted(p for p, c in edges if c == v)) for v in variables}
    return {c: fit_equation(df, c, ps, **kw) for c, ps in parents.items() if ps}


def _topological(eqs: Mapping[str, Equation], variables: Sequence[str]) -> Optional[List[str]]:
    done, order = set(v for v in variables if v not in eqs), []
    while len(order) < len(eqs):
        ready = [c for c, e in eqs.items() if c not in done and set(e.parents) <= done]
        if not ready:
            return None
        done |= set(ready)
        order += ready
    return order


def predict(eqs: Mapping[str, Equation], df: pd.DataFrame, chain: bool = True,
            given: Sequence[str] = ()) -> pd.DataFrame:
    """Columns computed by the fitted SCM.

    ``chain=True``: inputs (and ``given`` columns, e.g. an intervened one) come
    from ``df``, the rest through the chain of equations in topological order
    (errors accumulate along the paths, as in lab 3); if the graph has a cycle
    or ``chain=False`` – every equation from the measured parents.
    """
    variables = list(df.columns)
    order = _topological(eqs, variables) if chain else None
    out = df.copy()
    if order is None:
        for c, e in eqs.items():
            if c not in given:
                out[c] = _eval_terms(e.terms, df, e.parents)
        return out
    for c in order:
        if c in given:
            continue
        out[c] = _eval_terms(eqs[c].terms, out, eqs[c].parents)
    return out


def r2_table(pred: pd.DataFrame, df: pd.DataFrame) -> pd.Series:
    return pd.Series({c: float(1 - np.mean((df[c] - pred[c]) ** 2) / max(np.var(df[c]), 1e-300))
                      for c in df.columns})


def fit_sequence(edge_sets: Sequence[set], df: pd.DataFrame, variables: Sequence[str],
                 **kw) -> List[Dict[str, Equation]]:
    """Fits along a sequence of graphs; an equation whose parent set did not change is kept."""
    out: List[Dict[str, Equation]] = []
    prev: Dict[str, Equation] = {}
    for edges in edge_sets:
        parents = {v: tuple(sorted(p for p, c in edges if c == v)) for v in variables}
        cur = {}
        for c, ps in parents.items():
            if not ps:
                continue
            if c in prev and prev[c].parents == ps:
                e = prev[c]
                cur[c] = Equation(e.child, e.parents, dict(e.terms), e.r2, kept=True)
            else:
                cur[c] = fit_equation(df, c, ps, **kw)
        out.append(cur)
        prev = cur
    return out


def parameter_table(fits: Sequence[Mapping[str, Equation]], drop_intercepts: bool = True) -> pd.DataFrame:
    """Rows ``child: term``, columns – steps; ``NaN`` where the parameter is absent."""
    rows: Dict[str, Dict[int, float]] = {}
    for k, eqs in enumerate(fits):
        for c, e in eqs.items():
            for t, w in e.terms.items():
                if drop_intercepts and t == "1":
                    continue
                rows.setdefault(f"{c} ← {t}", {})[k] = w
    return pd.DataFrame(rows).T.sort_index().reindex(columns=range(len(fits)))


def physical_parameters(eqs: Mapping[str, Equation], family: str) -> Dict[str, float]:
    """Physical constants read off the equations (``NaN`` if the term is absent).

    RLC: ``v_R = R i``, ``v_C = q/C``, ``di/dt = v_L/L``.
    Euler: ``p = (γ − 1)E − (γ − 1)K``.
    """
    def coef(c, t):
        return eqs[c].terms.get(t, np.nan) if c in eqs else np.nan

    if family == "rlc":
        inv_c, inv_l = coef("v_C", "q"), coef("di/dt", "v_L")
        return dict(R=coef("v_R", "i"), L=1 / inv_l if inv_l else np.nan, C=1 / inv_c if inv_c else np.nan)
    if family == "euler":
        return dict(gamma_from_E=1 + coef("p", "E"), gamma_from_K=1 - coef("p", "K"))
    return {}
