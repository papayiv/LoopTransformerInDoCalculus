"""Input of the network: features of columns (tokens) and of ordered pairs (attention bias).

All features are computed from the sample alone, so the same code serves the
collection and a new data set.  Pair features are indexed ``[i, j]`` for the
candidate edge ``j → i`` (row – child, column – parent), the convention of
the adjacency matrix ``Z`` of labs 1–3.

Pair features (``PAIR_FEATURES``)
---------------------------------
* dependence in the observational regime: Pearson, partial and Spearman
  correlation; the same in ``log|x|`` (products and ratios become sums,
  which is what the Euler graph needs); ``corr(z_i, z_j²)`` and
  ``corr(z_i², z_j)`` for even nonlinearities;
* the lab-2 criterion: symmetric KL (Jeffreys) between the distribution of
  ``X_i`` in the observational regime and under ``do(X_j)``, with the normal
  approximation :func:`rlcfreq.intervention.kl_gauss`, the rule ``J ≥ 2``
  and the reverse direction ``J_ji``; a flag says whether ``do(X_j)`` exists;
  (``log(1 + J)/5`` keeps the scale of the other features);
* the total effect ``Δ mean X_i / Δ mean X_j`` under ``do(X_j)``.

Missing interventions give zeros and a zero flag – the network learns to
trust the observational features there.
"""
from __future__ import annotations

from typing import Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from rlcfreq.intervention import kl_gauss
from rlcfreq.structure import OBS, regime_name

__all__ = ["PAIR_FEATURES", "NODE_FEATURES", "jeffreys_gauss", "criterion_matrix",
           "pair_features", "node_features", "encode"]

PAIR_FEATURES = ("corr", "pcorr", "spearman", "corr_log", "pcorr_log", "corr_x_sq", "corr_sq_x",
                 "J_ij", "do_j", "J_ji", "do_i", "J_ij>=2", "effect")
NODE_FEATURES = ("skew", "kurt", "R2", "R2_log", "do_self", "desc_frac", "anc_frac",
                 "frac_do", "n_vars", "log_n")
J_THRESHOLD = 2.0


def jeffreys_gauss(p: np.ndarray, q: np.ndarray) -> float:
    """``½(KL(P‖Q) + KL(Q‖P))`` of the normal approximations (lab 2 criterion, fast form)."""
    return 0.5 * (kl_gauss(p, q) + kl_gauss(q, p))


def criterion_matrix(regimes: Mapping[str, pd.DataFrame], variables: Sequence[str]) -> np.ndarray:
    """``J[i, j]`` for every intervened ``j`` (``NaN`` otherwise and on the diagonal)."""
    n = len(variables)
    J = np.full((n, n), np.nan)
    obs = regimes[OBS]
    for j, vj in enumerate(variables):
        reg = regimes.get(regime_name(vj))
        if reg is None:
            continue
        for i, vi in enumerate(variables):
            if i != j:
                J[i, j] = jeffreys_gauss(obs[vi].to_numpy(), reg[vi].to_numpy())
    return J


def _corr(X: np.ndarray) -> np.ndarray:
    C = np.corrcoef(X, rowvar=False)
    return np.nan_to_num(np.atleast_2d(C))


def _pcorr(C: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    P = np.linalg.inv(C + ridge * np.eye(len(C)))
    d = np.sqrt(np.clip(np.diag(P), 1e-12, None))
    R = -P / np.outer(d, d)
    np.fill_diagonal(R, 1.0)
    return np.clip(R, -1, 1)


def _r2_all(Z: np.ndarray) -> np.ndarray:
    """R² of every column regressed on all the others: ``1 − 1/P_ii`` for the correlation precision."""
    C = _corr(Z)
    P = np.linalg.inv(C + 1e-3 * np.eye(len(C)))
    return np.clip(1.0 - 1.0 / np.clip(np.diag(P), 1.0, None), 0.0, 1.0)


def _standardise(obs: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = obs.to_numpy(float)
    m, s = X.mean(0), X.std(0)
    s[s == 0] = 1.0
    return (X - m) / s, m, s


def _log_abs(X: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.log(np.abs(X) + 0.05 * s)


def pair_features(regimes: Mapping[str, pd.DataFrame], variables: Sequence[str]) -> np.ndarray:
    """Array ``(n, n, len(PAIR_FEATURES))``; the diagonal is zero."""
    variables = list(variables)
    n = len(variables)
    obs = regimes[OBS][variables]
    Z, m, s = _standardise(obs)
    Lg = _log_abs(obs.to_numpy(float), s)
    C = _corr(Z)
    CL = _corr(Lg)
    F = np.zeros((n, n, len(PAIR_FEATURES)), dtype=np.float32)
    F[..., 0] = C
    F[..., 1] = _pcorr(C)
    F[..., 2] = np.nan_to_num(np.atleast_2d(stats.spearmanr(Z).statistic)) if n > 2 else \
        stats.spearmanr(Z[:, 0], Z[:, 1]).statistic
    F[..., 3] = CL
    F[..., 4] = _pcorr(CL)
    Z2 = Z ** 2
    Zc = (Z - Z.mean(0)) / Z.std(0).clip(1e-12)
    Z2c = (Z2 - Z2.mean(0)) / Z2.std(0).clip(1e-12)
    F[..., 5] = Zc.T @ Z2c / len(Z)          # corr(z_i, z_j²)  [i, j]
    F[..., 6] = Z2c.T @ Zc / len(Z)          # corr(z_i², z_j)
    J = criterion_matrix(regimes, variables)
    done = np.array([regime_name(v) in regimes for v in variables])
    Jl = np.log1p(np.nan_to_num(J, nan=0.0)) / 5.0         # J = 2 → 0.22, J = 1e4 → 1.8
    F[..., 7] = Jl
    F[..., 8] = done[None, :]
    F[..., 9] = Jl.T
    F[..., 10] = done[:, None]
    F[..., 11] = np.nan_to_num(J, nan=0.0) >= J_THRESHOLD
    for j, vj in enumerate(variables):
        if not done[j]:
            continue
        reg = regimes[regime_name(vj)][variables].to_numpy(float)
        dmean = (reg.mean(0) - m) / s
        if abs(dmean[j]) > 1e-9:
            F[:, j, 12] = np.clip(dmean / dmean[j], -5, 5)
    idx = np.arange(n)
    F[idx, idx, :] = 0.0
    return np.nan_to_num(F)


def node_features(regimes: Mapping[str, pd.DataFrame], variables: Sequence[str],
                  J: np.ndarray | None = None) -> np.ndarray:
    """Array ``(n, len(NODE_FEATURES))``."""
    variables = list(variables)
    n = len(variables)
    obs = regimes[OBS][variables]
    Z, m, s = _standardise(obs)
    Lg = _log_abs(obs.to_numpy(float), s)
    J = criterion_matrix(regimes, variables) if J is None else J
    done = np.array([regime_name(v) in regimes for v in variables])
    big = np.nan_to_num(J, nan=0.0) >= J_THRESHOLD
    G = np.zeros((n, len(NODE_FEATURES)), dtype=np.float32)
    G[:, 0] = np.clip(stats.skew(Z, axis=0), -5, 5) / 5
    G[:, 1] = np.clip(stats.kurtosis(Z, axis=0), -2, 10) / 10
    G[:, 2] = _r2_all(Z)
    G[:, 3] = _r2_all(Lg)
    G[:, 4] = done
    G[:, 5] = np.where(done, big.sum(0) / max(n - 1, 1), 0.0)
    G[:, 6] = big.sum(1) / max(done.sum(), 1)
    G[:, 7] = done.mean()
    G[:, 8] = n / 12.0
    G[:, 9] = np.log(len(obs)) / np.log(1000.0)
    return np.nan_to_num(G)


def encode(regimes: Mapping[str, pd.DataFrame], variables: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """``(node features, pair features)`` of one sample."""
    return node_features(regimes, variables), pair_features(regimes, variables)
