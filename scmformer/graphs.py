"""From edge probabilities Γ to a DAG ``Z``; quality measures; a baseline without attention.

``ILP(Γ, P_X) → Z`` (assignment, p. 2) is the integer programme of lab 3
(:func:`rlcfreq.structure.solve_ilp`, GOBNILP form, cluster constraints for
acyclicity).  The cost of parent set ``S`` of column ``i`` is

    c(i, S) = Σ_{j ∈ S} [−logit Γ_ij + λ]  +  α · score_lab3(i, S),

the first term is the negative log-likelihood of the edge indicators under
independent Bernoulli(Γ_ij) (up to a constant that does not depend on ``S``),
``λ`` – price of an edge (complexity), the optional second term is the lab-3
local score of the data (accuracy + BIC + stability under interventions).
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from rlcfreq.structure import Graph, ParentSet, local_scores, shd, solve_ilp

__all__ = ["edges_from_matrix", "matrix_from_edges", "threshold_graph", "ilp_graph", "metrics",
           "metrics_matrix", "PairLogit", "pair_design"]


def edges_from_matrix(Z: np.ndarray, variables: Sequence[str]) -> set:
    """``{(parent, child)}`` for ``Z[i, j] = 1`` (row – child)."""
    n = len(variables)
    return {(variables[j], variables[i]) for i in range(n) for j in range(n) if i != j and Z[i, j] > 0.5}


def matrix_from_edges(edges, variables: Sequence[str]) -> np.ndarray:
    k = {v: n for n, v in enumerate(variables)}
    Z = np.zeros((len(variables), len(variables)))
    for p, c in edges:
        Z[k[c], k[p]] = 1
    return Z


def threshold_graph(Gamma: np.ndarray, variables: Sequence[str], tau: float = 0.5) -> set:
    return edges_from_matrix(np.asarray(Gamma) >= tau, variables)


def ilp_graph(Gamma: np.ndarray, variables: Sequence[str], lam: float = 0.0, max_parents: int = 3,
              max_candidates: int = 6, min_prob: float = 0.02, regimes: Optional[Mapping] = None,
              alpha: float = 0.0, k_best: int = 1) -> List[Graph]:
    """Most probable DAG(s) under Γ, optionally combined with the lab-3 data score.

    Candidates of column ``i``: the ``max_candidates`` parents with the largest
    ``Γ_ij ≥ min_prob``; parent sets up to ``max_parents``.
    """
    variables = list(variables)
    n = len(variables)
    G = np.clip(np.asarray(Gamma, float)[:n, :n], 1e-6, 1 - 1e-6)
    logit = np.log(G) - np.log1p(-G)
    cand: Dict[str, List[str]] = {}
    for i, c in enumerate(variables):
        order = [j for j in np.argsort(-G[i]) if j != i and G[i, j] >= min_prob][:max_candidates]
        cand[c] = [variables[j] for j in order]
    data_cost: Dict[Tuple[str, Tuple[str, ...]], float] = {}
    if regimes is not None and alpha > 0:
        for s in local_scores(regimes, cand, max_parents=max_parents):
            data_cost[(s.child, tuple(sorted(s.parents)))] = s.cost
    k = {v: m for m, v in enumerate(variables)}
    scores: List[ParentSet] = []
    for c in variables:
        i = k[c]
        for size in range(0, min(max_parents, len(cand[c])) + 1):
            for S in combinations(cand[c], size):
                cost = float(sum(-logit[i, k[p]] + lam for p in S))
                if data_cost:
                    cost += alpha * data_cost[(c, tuple(sorted(S)))]
                scores.append(ParentSet(c, tuple(S), 0.0, 0.0, 0.0, cost, {}, 0.0))
    return solve_ilp(scores, variables, k_best=k_best)


def metrics(est: set, truth: set) -> Dict[str, float]:
    """SHD (lab 3), precision, recall, F1 of directed edges and F1 of the skeleton."""
    tp = len(est & truth)
    prec = tp / len(est) if est else float(not truth)
    rec = tp / len(truth) if truth else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    sk_e, sk_t = {frozenset(e) for e in est}, {frozenset(e) for e in truth}
    stp = len(sk_e & sk_t)
    sp = stp / len(sk_e) if sk_e else float(not sk_t)
    sr = stp / len(sk_t) if sk_t else 1.0
    return dict(shd=shd(est, truth), precision=prec, recall=rec, f1=f1,
                skeleton_f1=2 * sp * sr / (sp + sr) if sp + sr else 0.0, n_edges=len(est))


def metrics_matrix(Zhat: np.ndarray, Z: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    n = int(mask.sum())
    names = [str(k) for k in range(n)]
    return metrics(edges_from_matrix(Zhat[:n, :n], names), edges_from_matrix(Z[:n, :n], names))


# ==========================================================================
# baseline: logistic regression on pair features (no attention, no loops)
# ==========================================================================
def pair_design(node: np.ndarray, pair: np.ndarray) -> np.ndarray:
    """Design of edge ``j → i``: pair features ``[i, j]`` and ``[j, i]``, node features of ``i`` and ``j``."""
    N = node.shape[-2]
    ni = np.repeat(node[..., :, None, :], N, axis=-2)
    nj = np.repeat(node[..., None, :, :], N, axis=-3)
    return np.concatenate([pair, np.swapaxes(pair, -2, -3), ni, nj], axis=-1)


class PairLogit:
    """``Γ_ij = σ(wᵀ φ_ij + b)`` with ``φ`` from :func:`pair_design` and its squares; L2, balanced classes."""

    def __init__(self, l2: float = 1e-3):
        self.l2 = l2
        self.w = None

    @staticmethod
    def _phi(node, pair):
        X = pair_design(node, pair)
        return np.concatenate([X, X ** 2], axis=-1)

    def fit(self, node, pair, Z, mask) -> "PairLogit":
        X = self._phi(node, pair)
        N = Z.shape[-1]
        valid = mask[:, :, None] & mask[:, None, :] & ~np.eye(N, dtype=bool)[None]
        X, y = X[valid].astype(float), Z[valid].astype(float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        X = (X - self.mu) / self.sd
        wpos = 0.5 / max(y.mean(), 1e-3)
        wneg = 0.5 / max(1 - y.mean(), 1e-3)
        sw = np.where(y > 0, wpos, wneg)

        def f(theta):
            z = X @ theta[:-1] + theta[-1]
            p = 1 / (1 + np.exp(-z))
            loss = np.sum(sw * (np.logaddexp(0, z) - y * z)) / len(y) + self.l2 * theta[:-1] @ theta[:-1]
            g = X.T @ (sw * (p - y)) / len(y)
            return loss, np.r_[g + 2 * self.l2 * theta[:-1], np.sum(sw * (p - y)) / len(y)]

        res = minimize(f, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B", options=dict(maxiter=500))
        self.w = res.x
        return self

    def predict(self, node, pair) -> np.ndarray:
        X = (self._phi(node, pair) - self.mu) / self.sd
        G = 1 / (1 + np.exp(-(X @ self.w[:-1] + self.w[-1])))
        N = G.shape[-1]
        return G * (1 - np.eye(N))
