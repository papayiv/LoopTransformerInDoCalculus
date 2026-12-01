"""Cell-local structural models written as formulas.

A physical equation tree (the object of labs 1–3 of every team member) becomes
an SCM over the measured columns:

* **roots** – state variables taken from a simulation or from measurements
  (field values and their derivatives in a cell, states of an ODE at a time);
* **nodes** – intermediate terms of the equation, each computed from its
  declared parents by a formula.

``do(X_j)`` is the shift ``X_j := X_j + δ·s_j`` (as in lab 3 and in
:mod:`scmformer.sources`); it reaches the descendants of ``X_j`` through the
formulas and only them.  A node may be *measured* (e.g. ``u_t`` of a real
flow): then its value is the measurement plus the change the formula predicts
under the intervention – the same rule as the measured pressure of The Well.

The declared parents are the ground truth graph, so every formula must use
only its parents – :func:`check_parents` verifies it numerically (tests).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from rlcfreq.structure import OBS, regime_name

from .sources import Case

__all__ = ["Node", "FormulaSCM", "formula_case", "check_parents", "FourierField"]

Values = Dict[str, np.ndarray]


@dataclass
class Node:
    name: str
    parents: Tuple[str, ...] = ()
    fn: Optional[Callable[[Values], np.ndarray]] = None      # None for roots

    @property
    def is_root(self) -> bool:
        return self.fn is None


@dataclass
class FormulaSCM:
    """Nodes in a topological order; roots first is not required."""

    nodes: List[Node]
    meta: Dict = field(default_factory=dict)

    def __post_init__(self):
        seen = set()
        for nd in self.nodes:
            missing = [p for p in nd.parents if p not in seen]
            if missing:
                raise ValueError(f"{nd.name}: parents {missing} are not defined before it")
            if nd.is_root and nd.parents:
                raise ValueError(f"root {nd.name} has parents")
            seen.add(nd.name)

    @property
    def variables(self) -> List[str]:
        return [nd.name for nd in self.nodes]

    @property
    def roots(self) -> Tuple[str, ...]:
        return tuple(nd.name for nd in self.nodes if nd.is_root)

    @property
    def edges(self) -> set:
        return {(p, nd.name) for nd in self.nodes for p in nd.parents}

    def evaluate(self, roots: Mapping[str, np.ndarray], do: Optional[Mapping[str, float]] = None,
                 measured: Optional[Mapping[str, np.ndarray]] = None) -> pd.DataFrame:
        """Values of all nodes; ``do = {node: shift}``; ``measured = {node: values}``."""
        do = dict(do or {})
        measured = dict(measured or {})
        if measured:
            base = self.evaluate(roots)            # formula values without intervention
        val: Values = {}
        for nd in self.nodes:
            if nd.is_root:
                x = np.asarray(roots[nd.name], dtype=float).copy()
            else:
                x = np.asarray(nd.fn(val), dtype=float)
                if nd.name in measured:
                    x = np.asarray(measured[nd.name], float) + (x - base[nd.name].to_numpy())
            if nd.name in do:
                x = x + do[nd.name]
            val[nd.name] = x
        return pd.DataFrame(val, columns=self.variables)


def check_parents(scm: FormulaSCM, roots: Mapping[str, np.ndarray], tol: float = 1e-9) -> List[str]:
    """Names of nodes whose value changes under a shift of a non-ancestor (should be empty).

    For every node ``j`` the shift ``do(X_j)`` must change exactly the
    descendants of ``j`` (descendants with a zero partial effect are allowed
    to stay unchanged, so only the *forbidden* direction is checked).
    """
    base = scm.evaluate(roots)
    children = {v: set() for v in scm.variables}
    for p, c in scm.edges:
        children[p].add(c)

    def desc(v):
        out, stack = set(), [v]
        while stack:
            for c in children[stack.pop()]:
                if c not in out:
                    out.add(c)
                    stack.append(c)
        return out

    bad = []
    for v in scm.variables:
        s = float(base[v].std() or 1.0)
        shifted = scm.evaluate(roots, do={v: 3.0 * s})
        allowed = desc(v) | {v}
        for w in scm.variables:
            if w not in allowed and not np.allclose(shifted[w], base[w], atol=tol, rtol=1e-9):
                bad.append(f"do({v}) changed {w}")
    return bad


def formula_case(scm: FormulaSCM, sample_roots: Callable[[int], Tuple[Dict[str, np.ndarray], Optional[Dict]]],
                 rng: np.random.Generator, n: int, family: str, name: str,
                 noise: Optional[float] = None, size: Optional[float] = None, meta: Optional[Dict] = None) -> Case:
    """Observational regime and ``do(X_j)`` for every node; fresh rows per regime.

    ``sample_roots(n) -> (roots, measured_or_None)``.  Shifts are ``size · s_j``
    with ``s_j`` the observational standard deviation; measurement noise is
    ``noise · s_j`` on every column (as in :mod:`scmformer.sources`).
    """
    noise = float(rng.uniform(0.005, 0.05)) if noise is None else noise
    size = float(rng.uniform(2.0, 10.0)) if size is None else size
    r, m = sample_roots(n)
    clean = scm.evaluate(r, measured=m)
    scales = clean.std(ddof=0).replace(0, 1.0)
    scales = scales.where(np.isfinite(scales), 1.0)

    def measure(df):
        return df + noise * rng.standard_normal(df.shape) * scales.to_numpy()

    regimes = {OBS: measure(clean)}
    for v in scm.variables:
        r, m = sample_roots(n)
        regimes[regime_name(v)] = measure(scm.evaluate(r, do={v: size * float(scales[v])}, measured=m))
    return Case(name, family, scm.variables, scm.edges, regimes, roots=scm.roots,
                meta=dict(meta or {}, **scm.meta, noise=noise, size=size))


class FourierField:
    """Random smooth field ``f(x) = Σ_m A_m sin(k_m·x + φ_m)`` with exact derivatives.

    Used for the roots of PDE models (a field and its derivatives in a cell):
    with several modes the derivatives are correlated with the field but not
    functions of it, as in a real flow.
    """

    def __init__(self, rng: np.random.Generator, dim: int, n_modes: int = 8,
                 k_range: Tuple[float, float] = (0.5, 3.0), amplitude: float = 1.0, offset: float = 0.0):
        kn = np.exp(rng.uniform(np.log(k_range[0]), np.log(k_range[1]), n_modes))
        d = rng.standard_normal((n_modes, dim))
        self.k = d / np.linalg.norm(d, axis=1, keepdims=True) * kn[:, None]
        self.A = amplitude * rng.standard_normal(n_modes) / np.sqrt(n_modes)
        self.phi = rng.uniform(0, 2 * np.pi, n_modes)
        self.offset = offset
        self.dim = dim

    def __call__(self, X: np.ndarray, *axes: int) -> np.ndarray:
        """Value (no axes) or the mixed derivative ``∂^|axes| f / ∂x_axes`` at points ``X (n, dim)``."""
        arg = X @ self.k.T + self.phi
        c = self.A * np.prod([self.k[:, a] for a in axes], axis=0) if axes else self.A
        trig = (np.sin, np.cos, lambda z: -np.sin(z), lambda z: -np.cos(z))[len(axes) % 4]
        out = trig(arg) @ c
        return out + (self.offset if not axes else 0.0)
