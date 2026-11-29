"""Sources of the collection: pairs (sample, ground-truth graph).

Every generator returns a :class:`Case` – data of the columns in the
observational regime and under ``do(X_j)`` for **every** column ``j``, plus
the true edge set.  Which interventions the network actually sees is decided
later (:mod:`scmformer.augment`), so one simulation gives many samples.

Three families
--------------
``rlc``     series RLC circuit of labs 1–3 (``rlcfreq.structure``): 8 columns,
            linear SCM, random ``R, L, C``, noise and intervention size.
``euler``   cell-local SCM of the Euler equations of the Euler lab
            (``euler_lab``): 10 columns ``ρ, m_x, m_y, E, u, v, K, p, F^E_x,
            F^E_y``, nonlinear (ratios, products), states from the
            finite-volume solver started from ANU or random quadrant data.
``random``  random DAGs with 4–12 columns and linear / nonlinear mechanisms –
            for volume and for models with more variables.

Interventions are shifts ``X_j := X_j + δ·s_j`` (``s_j`` – standard deviation
of the column in the observational regime), as in lab 3; the change reaches
the descendants of ``X_j`` and only them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from rlcfreq.structure import OBS, ColumnExperiment, SeriesRLC, regime_name

Edge = Tuple[str, str]           # (parent, child)

__all__ = ["Case", "rlc_case", "euler_case", "well_case", "random_case", "EULER_VARIABLES",
           "EULER_EDGES", "EULER_ROOTS", "euler_nodes", "anu_quadrants", "default_euler_data_dir"]


@dataclass
class Case:
    """One model of the collection: columns, true edges and data in every regime."""

    name: str
    family: str
    variables: List[str]
    edges: set
    regimes: Dict[str, pd.DataFrame]
    roots: Tuple[str, ...] = ()
    meta: Dict = field(default_factory=dict)

    def adjacency(self, order: Optional[Sequence[str]] = None) -> np.ndarray:
        """``Z[i, j] = 1`` if column ``j`` is a parent of column ``i`` (row – child)."""
        order = list(order or self.variables)
        k = {v: n for n, v in enumerate(order)}
        Z = np.zeros((len(order), len(order)), dtype=np.float32)
        for p, c in self.edges:
            Z[k[c], k[p]] = 1.0
        return Z

    @property
    def intervened(self) -> List[str]:
        return [v for v in self.variables if regime_name(v) in self.regimes]

    def __repr__(self) -> str:
        n = len(self.regimes[OBS])
        return (f"Case({self.name!r}, {len(self.variables)} columns, {len(self.edges)} edges, "
                f"{len(self.intervened)} do-regimes, n={n})")


def _measure(clean: pd.DataFrame, scales: Mapping[str, float], noise: float, rng) -> pd.DataFrame:
    s = np.array([scales[c] for c in clean.columns])
    return clean + noise * rng.standard_normal(clean.shape) * s


# ==========================================================================
# 1. RLC circuit (labs 1–3)
# ==========================================================================
def rlc_case(rng: np.random.Generator, n: int = 400, R: Optional[float] = None, L: Optional[float] = None,
             C: Optional[float] = None, noise: Optional[float] = None, size: Optional[float] = None,
             name: str = "rlc") -> Case:
    """Series RLC circuit, columns ``v, q, i, dq/dt, v_C, v_R, v_L, di/dt``.

    Without explicit values: resonance ``f0 ~ logU(1, 20) kHz``, ``L ~ logU(0.1, 10) mH``,
    damping ``ζ ~ logU(0.02, 0.5)``, noise ``~ U(0.005, 0.05)``, intervention size ``δ ~ U(2, 10)``.
    The simulation itself is :class:`rlcfreq.structure.ColumnExperiment` of lab 3.
    """
    if L is None or C is None or R is None:
        f0 = np.exp(rng.uniform(np.log(1e3), np.log(2e4)))
        L = np.exp(rng.uniform(np.log(1e-4), np.log(1e-2)))
        C = 1.0 / ((2 * np.pi * f0) ** 2 * L)
        zeta = np.exp(rng.uniform(np.log(0.02), np.log(0.5)))
        R = 2 * zeta * np.sqrt(L / C)
    circ = SeriesRLC(R=R, L=L, C=C)
    f0 = circ.f0
    tau = 2 * L / R                                   # decay time of the transient
    duration = max(60.0 / f0, 60 * tau)              # 10 % burn-in of ColumnExperiment ≥ 6τ
    dt = 1.0 / (40 * f0 * 1.6)
    noise = float(rng.uniform(0.005, 0.05)) if noise is None else noise
    size = float(rng.uniform(2.0, 10.0)) if size is None else size
    exp = ColumnExperiment(circ, n=n, noise=noise, size=size, seed=int(rng.integers(2**31)),
                           duration=duration, dt=dt, f_band=(0.4 * f0, 1.6 * f0))
    data = exp.data(targets=exp.variables)
    return Case(name, "rlc", list(exp.variables), exp.scm.edges(), data, roots=("v", "q", "i"),
                meta=dict(R=R, L=L, C=C, noise=noise, size=size, f0=f0))


# ==========================================================================
# 2. Euler equations: cell-local SCM over the nodes of the lab-1 graph
# ==========================================================================
EULER_ROOTS = ("rho", "mx", "my", "E")
EULER_VARIABLES = ("rho", "mx", "my", "E", "u", "v", "K", "p", "FxE", "FyE")
EULER_EDGES = {("mx", "u"), ("rho", "u"), ("my", "v"), ("rho", "v"),
               ("rho", "K"), ("u", "K"), ("v", "K"),
               ("E", "p"), ("K", "p"),
               ("E", "FxE"), ("p", "FxE"), ("u", "FxE"),
               ("E", "FyE"), ("p", "FyE"), ("v", "FyE")}


def default_euler_data_dir() -> Path:
    """``data/processed`` of the installed ``euler_lab`` checkout."""
    import euler_lab
    return Path(euler_lab.__file__).resolve().parents[2] / "data" / "processed"


def euler_nodes(U: np.ndarray, gamma: float, do: Optional[Mapping[str, float]] = None,
                pressure: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Node values of the Euler graph in every cell, with shift interventions.

    ``U`` – conservative states ``(n, 5)`` = ``(ρ, m_x, m_y, m_z, E)``;
    ``do = {node: shift}`` – absolute shifts.  The first nodes (``u, v, K``)
    are computed by :func:`euler_lab.interventions.node_values` of the Euler
    lab, the rest here::

        p := (γ − 1)(E − K)     F^E_x := (E + p) u     F^E_y := (E + p) v

    ``pressure`` replaces the equation of state by measured values (The Well);
    an intervention on an upstream node then changes ``p`` by the same amount
    the equation of state would.
    """
    from euler_lab.interventions import node_values

    do = dict(do or {})
    U4 = np.asarray(U, dtype=float).reshape(-1, 1, 1, 5)
    fn = {k: (lambda x, s=s: x + s) for k, s in do.items() if k in ("rho", "mx", "my", "mz", "E", "u", "v", "kinetic")}
    if "K" in do:
        fn["kinetic"] = lambda x, s=do["K"]: x + s
    nv = {k: np.ravel(v) for k, v in node_values(U4, fn).items()}
    p = (gamma - 1.0) * (nv["E"] - nv["kinetic"])
    if pressure is not None:
        base = node_values(U4)
        p_base = (gamma - 1.0) * (np.ravel(base["E"]) - np.ravel(base["kinetic"]))
        p = np.ravel(pressure) + (p - p_base)
    p = p + do.get("p", 0.0)
    FxE = (nv["E"] + p) * nv["u"] + do.get("FxE", 0.0)
    FyE = (nv["E"] + p) * nv["v"] + do.get("FyE", 0.0)
    return pd.DataFrame({"rho": nv["rho"], "mx": nv["mx"], "my": nv["my"], "E": nv["E"],
                         "u": nv["u"], "v": nv["v"], "K": nv["kinetic"], "p": p,
                         "FxE": FxE, "FyE": FyE}, columns=list(EULER_VARIABLES))


_QUAD_KEYS = {"UL": "upper_left", "UR": "upper_right", "LL": "lower_left", "LR": "lower_right"}


def anu_quadrants(case_id: int, data_dir: Optional[Path] = None) -> Dict[str, list]:
    """Quadrant states ``rho, u, v, w, p`` of an ANU (Lax–Liu) case in the order of ``quadrant_state``."""
    from euler_lab.data import load_anu_case

    c = load_anu_case(case_id, data_dir or default_euler_data_dir())
    return {k: [c["quadrants"][v][q] for q in ("rho", "u", "v", "w", "p")] for k, v in _QUAD_KEYS.items()}


def _random_quadrants(rng) -> Dict[str, list]:
    return {k: [float(np.exp(rng.uniform(np.log(0.1), np.log(2.0)))),
                float(rng.uniform(-1.2, 1.2)), float(rng.uniform(-1.2, 1.2)), 0.0,
                float(np.exp(rng.uniform(np.log(0.03), np.log(2.0))))] for k in _QUAD_KEYS}


def _euler_regimes(U_pool: np.ndarray, gamma: float, n: int, noise: float, size: float, rng,
                   pressure_pool: Optional[np.ndarray] = None) -> Dict[str, pd.DataFrame]:
    """Sample ``n`` cells per regime and apply ``do(X_j)`` for every node."""
    def cells():
        idx = rng.integers(0, len(U_pool), n)
        return U_pool[idx], None if pressure_pool is None else pressure_pool[idx]

    U, P = cells()
    clean = euler_nodes(U, gamma, pressure=P)
    scales = clean.std(ddof=0).replace(0, 1.0).to_dict()
    out = {OBS: _measure(clean, scales, noise, rng)}
    for v in EULER_VARIABLES:
        U, P = cells()
        clean = euler_nodes(U, gamma, do={v: size * scales[v]}, pressure=P)
        out[regime_name(v)] = _measure(clean, scales, noise, rng)
    return out


def euler_case(rng: np.random.Generator, n: int = 400, anu: Optional[int] = None, gamma: Optional[float] = None,
               grid: int = 32, noise: Optional[float] = None, size: Optional[float] = None,
               data_dir: Optional[Path] = None, name: str = "euler") -> Case:
    """Cells of a 2-D Riemann problem solved by :class:`euler_lab.solver.EulerSolver`.

    ``anu`` – ANU case id (3, 6, 12) or ``None`` for random quadrant states.
    Cells are taken from 4 random frames in ``(0, T]``; ``γ ~ U(1.15, 1.67)``.
    """
    from euler_lab.experiments import quadrant_state
    from euler_lab.solver import EulerSolver, primitive_to_conservative

    gamma = float(rng.uniform(1.15, 1.67)) if gamma is None else gamma
    q = anu_quadrants(anu, data_dir) if anu is not None else _random_quadrants(rng)
    W0 = quadrant_state(q, n=grid, nz=1)
    T = 0.25
    times = np.r_[0.0, np.sort(rng.uniform(0.05, T, 4))]
    for attempt in range(3):
        try:
            prim = EulerSolver(gamma=gamma, cfl=0.4 / (1 + attempt)).solve(W0, times, (1 / grid, 1 / grid, 1.0))
            break
        except RuntimeError:
            if attempt == 2:
                raise
    U = primitive_to_conservative(prim[1:], gamma).reshape(-1, 5)
    noise = float(rng.uniform(0.005, 0.05)) if noise is None else noise
    size = float(rng.uniform(2.0, 10.0)) if size is None else size
    data = _euler_regimes(U, gamma, n, noise, size, rng)
    return Case(name, "euler", list(EULER_VARIABLES), set(EULER_EDGES), data, roots=EULER_ROOTS,
                meta=dict(gamma=gamma, anu=anu, noise=noise, size=size, quadrants=q))


def well_case(rng: np.random.Generator, n: int = 400, noise: float = 0.02, size: float = 6.0,
              data_dir: Optional[Path] = None, name: str = "the_well") -> Case:
    """The Well (Clawpack, γ = 1.4) frames of the Euler lab: measured pressure, our interventions."""
    from euler_lab.data import load_well_sample

    d = load_well_sample(data_dir or default_euler_data_dir())
    U = d["conserved"][1:].reshape(-1, 5)
    P = d["pressure"][1:].reshape(-1)
    gamma = float(d["gamma"])
    data = _euler_regimes(U, gamma, n, noise, size, rng, pressure_pool=P)
    return Case(name, "euler", list(EULER_VARIABLES), set(EULER_EDGES), data, roots=EULER_ROOTS,
                meta=dict(gamma=gamma, noise=noise, size=size, source="The Well"))


# ==========================================================================
# 3. random SCMs with more variables
# ==========================================================================
@dataclass
class Mechanism:
    """``X_child := scale · g(Σ w_j X_j  or  X_a X_b) + σ ε``."""

    child: str
    parents: Tuple[str, ...]
    weights: Tuple[float, ...]
    kind: str            # linear | tanh | square | product | sin
    sigma: float
    scale: float = 1.0

    def __call__(self, val: Mapping[str, np.ndarray], eps: np.ndarray) -> np.ndarray:
        if not self.parents:
            return self.sigma * eps
        lin = sum(w * val[p] for p, w in zip(self.parents, self.weights))
        if self.kind == "linear":
            g = lin
        elif self.kind == "tanh":
            g = 2.0 * np.tanh(lin)
        elif self.kind == "square":
            g = lin ** 2 - 1.0
        elif self.kind == "sin":
            g = np.sin(1.5 * lin)
        elif self.kind == "product":
            g = val[self.parents[0]] * (val[self.parents[1]] if len(self.parents) > 1 else val[self.parents[0]])
            if len(self.parents) > 2:
                g = g + sum(w * val[p] for p, w in zip(self.parents[2:], self.weights[2:]))
        else:
            raise ValueError(self.kind)
        return self.scale * g + self.sigma * eps


def _roots_noise(kind: str, rng, n: int) -> np.ndarray:
    if kind == "gauss":
        return rng.standard_normal(n)
    if kind == "uniform":
        return rng.uniform(-np.sqrt(3), np.sqrt(3), n)
    return rng.laplace(0, 1 / np.sqrt(2), n)


def random_case(rng: np.random.Generator, n: int = 400, n_vars: Optional[int] = None,
                nonlinear: Optional[float] = None, noise: Optional[float] = None,
                size: Optional[float] = None, name: str = "random") -> Case:
    """Random DAG (≤ 3 parents per column) with mixed mechanisms.

    Every mechanism output is rescaled to unit observational variance, so the
    variance does not grow along the causal order (otherwise a network could
    read the order off the variances).
    """
    k = int(rng.integers(4, 13)) if n_vars is None else n_vars
    nonlinear = float(rng.uniform(0.0, 0.7)) if nonlinear is None else nonlinear
    noise = float(rng.uniform(0.005, 0.05)) if noise is None else noise
    size = float(rng.uniform(2.0, 10.0)) if size is None else size
    names = [f"x{j}" for j in range(k)]
    deg = rng.uniform(0.8, 2.0)
    mechs: List[Mechanism] = []
    for j, c in enumerate(names):
        cand = names[:j]
        m = min(len(cand), 3, rng.poisson(deg) if j else 0)
        ps = tuple(str(x) for x in rng.choice(cand, m, replace=False)) if m else ()
        w = tuple(rng.choice([-1, 1], m) * rng.uniform(0.5, 2.0, m))
        kind = "linear"
        if ps and rng.random() < nonlinear:
            kind = rng.choice(["tanh", "square", "sin", "product"] if len(ps) > 1 else ["tanh", "square", "sin"])
        mechs.append(Mechanism(c, ps, w, str(kind), sigma=1.0 if not ps else float(rng.uniform(0.2, 0.7))))
    root_kind = {c: str(rng.choice(["gauss", "uniform", "laplace"])) for c in names}
    # pilot run fixes the scales of the mechanisms
    pilot: Dict[str, np.ndarray] = {}
    for mch in mechs:
        x = mch(pilot, _roots_noise(root_kind[mch.child], rng, 4000))
        s = x.std() or 1.0
        mch.scale, mch.sigma = mch.scale / s, mch.sigma / s
        pilot[mch.child] = x / s

    def simulate(do: Optional[str]) -> pd.DataFrame:
        val: Dict[str, np.ndarray] = {}
        for mch in mechs:
            x = mch(val, _roots_noise(root_kind[mch.child], rng, n))
            if mch.child == do:
                x = x + size
            val[mch.child] = x
        return pd.DataFrame(val, columns=names)

    scales = {c: 1.0 for c in names}
    data = {OBS: _measure(simulate(None), scales, noise, rng)}
    for c in names:
        data[regime_name(c)] = _measure(simulate(c), scales, noise, rng)
    edges = {(p, m.child) for m in mechs for p in m.parents}
    return Case(name, "random", names, edges, data, roots=tuple(m.child for m in mechs if not m.parents),
                meta=dict(noise=noise, size=size, nonlinear=nonlinear,
                          kinds={m.child: m.kind for m in mechs}))
