"""Forecast of an SCM for one sample: ``x_B ↦ Γ_1..Γ_K ↦ Z_1..Z_K ↦ f_G(ŵ, x)``.

Works with any predictor that has ``predict_batch(batch) → (Γ, masks)`` with
``Γ`` of shape ``(K, B, N, N)`` and ``batch`` a dict of ``node, pair, mask``
(+ raw ``cells, regime``) – the loop transformer, the Perceiver, or the
logistic baseline wrapped in :class:`OneStep`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from rlcfreq.structure import OBS

from . import fitting, graphs
from .collection import encode_case, raw_cells
from .sources import Case

__all__ = ["OneStep", "Forecast", "forecast", "evaluate", "case_batch", "col_batch"]


class OneStep:
    """Adapter: a one-shot pair model (``predict(node, pair) → Γ``) as a sequence of length 1."""

    def __init__(self, model):
        self.model = model

    def predict(self, node, pair, mask):
        G = self.model.predict(node, pair)
        m = mask[:, :, None] & mask[:, None, :]
        return (G * m)[None], np.stack([m, m])

    def predict_batch(self, b, **_):
        return self.predict(b["node"], b["pair"], b["mask"])


def case_batch(case: Case, raw: Optional[bool] = None) -> Dict[str, np.ndarray]:
    """Batch dict of one case (batch size 1).  Cases wider than ``N_MAX`` are padded to their own width;
    the raw cells (v2 Perceiver only) are kept for ``N ≤ N_MAX`` unless ``raw`` says otherwise."""
    from .collection import N_MAX
    n_max = max(N_MAX, len(case.variables))
    node, pair, Z, mask = encode_case(case, n_max)
    b = dict(node=node[None], pair=pair[None], mask=mask[None])
    if raw if raw is not None else n_max == N_MAX:
        cells, regime = raw_cells(case, n_max)
        b.update(cells=cells[None], regime=regime[None])
    return b


def _predict(predictor, b, **kw):
    """``predict_batch`` if the predictor has it, else the first-version ``predict(node, pair, mask)``."""
    if hasattr(predictor, "predict_batch"):
        return predictor.predict_batch(b, **kw)
    return predictor.predict(b["node"], b["pair"], b["mask"])


def col_batch(col, idx) -> Dict[str, np.ndarray]:
    b = dict(node=col.node[idx], pair=col.pair[idx], mask=col.mask[idx])
    if col.cells is not None:
        b.update(cells=col.cells[idx], regime=col.regime[idx])
    return b


@dataclass
class Forecast:
    case: Case
    gammas: List[np.ndarray]                 # Γ_k, n × n
    masks: List[np.ndarray]                  # attention masks A_0..A_K, n × n
    graphs: List[set]                        # Z_k = ILP(Γ_k)
    fits: List[Dict[str, fitting.Equation]]  # f_G(ŵ_k) on every Z_k (parameters kept, Remark 2)
    metrics: List[Dict[str, float]] = field(default_factory=list)

    @property
    def final(self) -> set:
        return self.graphs[-1]

    @property
    def gamma(self) -> np.ndarray:
        return self.gammas[-1]

    def table(self) -> pd.DataFrame:
        rows = []
        for k, (E, m) in enumerate(zip(self.graphs, self.metrics)):
            kept = sum(e.kept for e in self.fits[k].values())
            rows.append(dict(loop=k + 1, pairs_in_mask=int((self.masks[k + 1].sum() - len(self.case.variables)) // 2),
                             edges=len(E), kept_equations=kept, **{kk: m[kk] for kk in ("shd", "precision", "recall", "f1")}))
        return pd.DataFrame(rows).set_index("loop")

    def parameters(self) -> pd.DataFrame:
        return fitting.parameter_table(self.fits)


def forecast(predictor, case: Case, lam: float = 0.0, alpha: float = 0.0, fit: bool = True,
             max_parents: int = 5, **kw) -> Forecast:
    """Run the predictor on ``case`` (a view: the interventions it contains are used)."""
    G, M = _predict(predictor, case_batch(case), **kw)
    n = len(case.variables)
    gammas = [g[0, :n, :n] for g in G]
    masks = [m[0, :n, :n] for m in M]
    regimes = case.regimes if alpha > 0 else None
    edge_sets = [graphs.ilp_graph(g, case.variables, lam=lam, regimes=regimes, alpha=alpha,
                                  max_parents=max_parents, max_candidates=max(6, max_parents + 2))[0].edges()
                 for g in gammas]
    fits = fitting.fit_sequence(edge_sets, case.regimes[OBS], case.variables) if fit else [{} for _ in gammas]
    mets = [graphs.metrics(E, case.edges) for E in edge_sets]
    return Forecast(case, gammas, masks, edge_sets, fits, mets)


def evaluate(predictor, col, ilp: bool = True, lam: float = 0.0, batch: int = 256,
             loops: Optional[Sequence[int]] = None, **kw) -> pd.DataFrame:
    """Metrics of every sample of a collection at every loop.

    ``ilp=True``: ``Z_k = ILP(Γ_k)`` (a DAG); otherwise ``Z_k = [Γ_k ≥ 0.5]``.
    ``loops`` – 1-based loop numbers to evaluate (``-1`` – the last one); all by default.
    Columns: ``sample, family, loop, frac_do, n_vars, shd, precision, recall, f1, skeleton_f1``.
    """
    from .collection import ALL_FAMILIES as FAMILIES
    from .features import NODE_FEATURES

    i_do = NODE_FEATURES.index("frac_do")
    rows = []
    for s in range(0, len(col), batch):
        idx = np.arange(s, min(s + batch, len(col)))
        G, _ = _predict(predictor, col_batch(col, idx), **kw)
        for b, k in enumerate(idx):
            n = int(col.mask[k].sum())
            names = [str(a) for a in range(n)]
            truth = graphs.edges_from_matrix(col.Z[k, :n, :n], names)
            K = G.shape[0]
            sel = range(K) if loops is None else sorted({(l - 1) % K if l > 0 else K + l for l in loops})
            for loop in sel:
                g = G[loop, b, :n, :n]
                est = graphs.ilp_graph(g, names, lam=lam)[0].edges() if ilp else graphs.threshold_graph(g, names)
                m = graphs.metrics(est, truth)
                rows.append(dict(sample=int(k), family=FAMILIES[col.family[k]], loop=loop + 1,
                                 frac_do=float(col.node[k, 0, i_do]), n_vars=n, **m))
    return pd.DataFrame(rows)
