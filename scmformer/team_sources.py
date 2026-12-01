"""Seven new families of the collection – the physical models of the research team.

Each generator turns the equation tree of a team member's labs 1–3 into a
cell-local SCM (:mod:`scmformer.formula`) with random parameters and, where
the original lab searched over alternative structures, a random choice among
them – so one family gives many different graphs.

=============  ======================  =====================================================
family         repository              model
=============  ======================  =====================================================
maxwell        gkarpeev/fda_lab3       coupled reader–tag circuits (M, R_m, S_m, E_2
                                       couplings) and Sellmeier dispersion n²(λ)
yeoh           VseMeshkov/lab3_...     Yeoh hyperelastic rubber, uniaxial stress P(λ),
                                       orders 1–3 (C20, C30 switched on/off)
wave           mikhmed-nabiev/Wave...  3-D wave equation u_tt = c²Δu + f with
                                       inhomogeneous c, and reaction–diffusion (lab 3)
acoustic       Chessmatus/navie-...    acoustic scattering p_tt = K ∂_i(ρ⁻¹ ∂_i p) with
                                       heterogeneous ρ, optional damping / reaction branch
burgers        TeoSable/fda_lab3       u_t = −θ_A (∇u)u + θ_V ν Δu − θ_D u, 7 branch sets
navier         ILIAHHne63/lab3         2-D Navier–Stokes momentum, cylinder wake Re = 100
                                       (Raissi et al. Nektar++ data) or random fields
quarter_car    RubtsovDN/Mass-Spring   Quanser 2-DOF quarter car (body, wheel, tire)
=============  ======================  =====================================================

All repositories are by members of the same research team; see ``ai/PROVENANCE.md``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
from scipy import signal

from .formula import FormulaSCM, FourierField, Node, formula_case
from .sources import Case

__all__ = ["TEAM_FAMILIES", "REPOSITORIES", "TEAM_GENERATORS", "maxwell_circuit_case", "sellmeier_case",
           "yeoh_case", "wave_case", "diffusion_case", "acoustic_case", "burgers_case", "navier_case",
           "quarter_car_case", "cylinder_wake_case", "load_cylinder_wake"]

REPOSITORIES = {
    "maxwell": "https://github.com/gkarpeev/fda_lab3",
    "yeoh": "https://github.com/VseMeshkov/lab3_intsystems",
    "wave": "https://github.com/mikhmed-nabiev/WavePropagation (branch lab3)",
    "acoustic": "https://github.com/Chessmatus/navie-stocks-aero",
    "burgers": "https://github.com/TeoSable/fda_lab3",
    "navier": "https://github.com/ILIAHHne63/lab3",
    "quarter_car": "https://github.com/RubtsovDN/Mass-Spring",
}
TEAM_FAMILIES = tuple(REPOSITORIES)


def _logu(rng, a, b):
    return float(np.exp(rng.uniform(np.log(a), np.log(b))))


def _pool_sampler(pool: Dict[str, np.ndarray], rng, measured_keys=()):
    """Sampler of rows (with replacement) from a pool of root values."""
    n_pool = len(next(iter(pool.values())))

    def sample(n):
        idx = rng.integers(0, n_pool, n)
        roots = {k: v[idx] for k, v in pool.items() if k not in measured_keys}
        meas = {k: pool[k][idx] for k in measured_keys} or None
        return roots, meas
    return sample


def _lsim_pool(A, B, inputs, t, burn=0.2):
    """States of ``x' = A x + B w`` (zero initial state) after a burn-in fraction."""
    sys = signal.StateSpace(A, B, np.eye(A.shape[0]), np.zeros((A.shape[0], B.shape[1])))
    _, _, x = signal.lsim(sys, inputs, t)
    k = int(burn * len(t))
    return x[k:], inputs[k:]


def _multisine(rng, t, f_lo, f_hi, n=12):
    f = np.exp(rng.uniform(np.log(f_lo), np.log(f_hi), n))
    a = rng.uniform(0.3, 1.0, n)
    ph = rng.uniform(0, 2 * np.pi, n)
    w = 2 * np.pi * f
    val = (a * np.sin(np.outer(t, w) + ph)).sum(1)
    der = (a * w * np.cos(np.outer(t, w) + ph)).sum(1)
    return val, der


# ==========================================================================
# gkarpeev – Maxwell: reader/tag circuits and Sellmeier dispersion
# ==========================================================================
def maxwell_circuit_case(rng: np.random.Generator, n: int = 400, name: str = "maxwell_circuit") -> Case:
    """``L q'' + R q' + S q = e(t)`` for two loops, the candidate couplings of gkarpeev's lab 3.

    Columns ``e, q1, q2, i1, i2, vC1, vC2, vR1, vR2, di1, di2``.  Inductive
    coupling ``M`` is always present (``di1`` depends on loop 2 through
    ``L⁻¹``); resistive ``R_m`` (``vR1 ← i2``), capacitive ``S_m``
    (``vC1 ← q2``) and the pickup ``E_2`` (``di2`` via ``e`` into loop 2) are
    switched on at random.
    """
    L1, L2 = 1.0, _logu(rng, 0.3, 2.0)
    C1, C2 = 1.0 / L1, 1.0 / (L2 * rng.uniform(0.7, 1.4))
    R1 = rng.uniform(0.05, 0.4) * np.sqrt(L1 / C1)
    R2 = rng.uniform(0.05, 0.4) * np.sqrt(L2 / C2)
    k = rng.uniform(0.1, 0.7)
    M = k * np.sqrt(L1 * L2)
    Rm = rng.uniform(0.05, 0.3) * min(R1, R2) if rng.random() < 0.35 else 0.0
    Sm = rng.uniform(0.1, 0.4) / np.sqrt(C1 * C2) if rng.random() < 0.35 else 0.0
    E2 = rng.uniform(0.2, 0.6) if rng.random() < 0.4 else 0.0
    Li = np.linalg.inv([[L1, M], [M, L2]])
    Rmat = np.array([[R1, Rm], [Rm, R2]])
    Smat = np.array([[1 / C1, Sm], [Sm, 1 / C2]])
    A = np.zeros((4, 4))
    A[:2, 2:] = np.eye(2)
    A[2:, :2] = -Li @ Smat
    A[2:, 2:] = -Li @ Rmat
    B = np.r_[np.zeros((2, 2)), Li]
    t = np.arange(0, 400, 0.05)
    e, _ = _multisine(rng, t, 0.05, 0.35)
    e = e + 0.3 * rng.standard_normal(len(t))
    x, w = _lsim_pool(A, B, np.c_[e, E2 * e], t)
    pool = dict(e=w[:, 0], q1=x[:, 0], q2=x[:, 1], i1=x[:, 2], i2=x[:, 3])

    vC1_par = ("q1", "q2") if Sm else ("q1",)
    vR1_par = ("i1", "i2") if Rm else ("i1",)
    vC2_par = ("q2", "q1") if Sm else ("q2",)
    vR2_par = ("i2", "i1") if Rm else ("i2",)
    loop2 = ("e",) if E2 else ()
    nodes = [Node(v) for v in ("e", "q1", "q2", "i1", "i2")] + [
        Node("vC1", vC1_par, lambda v: v["q1"] / C1 + (Sm * v["q2"] if Sm else 0.0)),
        Node("vC2", vC2_par, lambda v: v["q2"] / C2 + (Sm * v["q1"] if Sm else 0.0)),
        Node("vR1", vR1_par, lambda v: R1 * v["i1"] + (Rm * v["i2"] if Rm else 0.0)),
        Node("vR2", vR2_par, lambda v: R2 * v["i2"] + (Rm * v["i1"] if Rm else 0.0)),
    ]
    u1 = lambda v: v["e"] - v["vR1"] - v["vC1"]
    u2 = lambda v: (E2 * v["e"] if E2 else 0.0) - v["vR2"] - v["vC2"]
    par = tuple(dict.fromkeys(("e", "vR1", "vC1") + loop2 + ("vR2", "vC2")))
    nodes += [Node("di1", par, lambda v: Li[0, 0] * u1(v) + Li[0, 1] * u2(v)),
              Node("di2", par, lambda v: Li[1, 0] * u1(v) + Li[1, 1] * u2(v))]
    scm = FormulaSCM(nodes, meta=dict(M=M, Rm=Rm, Sm=Sm, E2=E2, L2=L2, R1=R1, R2=R2))
    return formula_case(scm, _pool_sampler(pool, rng), rng, n, "maxwell", name)


def sellmeier_case(rng: np.random.Generator, n: int = 400, name: str = "sellmeier") -> Case:
    """``n² − 1 = Σ_k B_k x²/(x² − C_k) (+ c₁ x)``, the dispersion problem of gkarpeev's lab 3."""
    K = int(rng.integers(2, 4))
    Cs = sorted([_logu(rng, 0.003, 0.03), _logu(rng, 0.01, 0.06), _logu(rng, 50, 150)][:K])
    Bs = [rng.uniform(0.3, 1.2) for _ in range(K)]
    poly = rng.random() < 0.4
    c1 = rng.uniform(-0.05, 0.05) if poly else 0.0
    lo, hi = 0.4, rng.uniform(1.6, 3.0)
    nodes = [Node("x"), Node("x2", ("x",), lambda v: v["x"] ** 2)]
    for j, (B, C) in enumerate(zip(Bs, Cs)):
        nodes.append(Node(f"phi{j + 1}", ("x2",), lambda v, B=B, C=C: B * v["x2"] / (v["x2"] - C)))
    terms = [f"phi{j + 1}" for j in range(K)]
    if poly:
        nodes.append(Node("cx", ("x",), lambda v: c1 * v["x"]))
        terms.append("cx")
    nodes += [Node("S", tuple(terms), lambda v: sum(v[t] for t in terms)),
              Node("n", ("S",), lambda v: np.sqrt(1.0 + np.maximum(v["S"], -0.99)))]
    scm = FormulaSCM(nodes, meta=dict(B=Bs, C=Cs, c1=c1))

    def sample(m):
        return {"x": rng.uniform(lo, hi, m)}, None
    return formula_case(scm, sample, rng, n, "maxwell", name)


# ==========================================================================
# VseMeshkov – Yeoh hyperelastic model
# ==========================================================================
def yeoh_case(rng: np.random.Generator, n: int = 400, name: str = "yeoh") -> Case:
    """Uniaxial nominal stress of the Yeoh model (VseMeshkov's lab 2/3 equation tree)::

        a = λ²,  b = λ⁻¹,  I₁ = a + 2b,  s = I₁ − 3,  s2 = s²,
        W' = C10 + 2 C20 s + 3 C30 s2,   g = 2(λ − b²),   P = g W',   σ = P λ

    ``C20`` and ``C30`` are switched off at random (orders 1, 2, 3 – the
    structure choice of lab 3), which removes the edges ``s → W'`` / ``s2 → W'``.
    """
    C10 = rng.uniform(0.1, 0.6)
    C20 = rng.choice([-1, 1]) * _logu(rng, 1e-3, 3e-2) if rng.random() < 0.7 else 0.0
    C30 = _logu(rng, 1e-5, 1e-3) if rng.random() < 0.5 else 0.0
    if not (C20 or C30):                       # W' = const would make a constant column
        C20 = _logu(rng, 1e-3, 3e-2)
    wp_par = tuple(p for p, c in (("s", C20), ("s2", C30)) if c)
    nodes = [Node("lam"),
             Node("a", ("lam",), lambda v: v["lam"] ** 2),
             Node("b", ("lam",), lambda v: 1.0 / v["lam"]),
             Node("I1", ("a", "b"), lambda v: v["a"] + 2 * v["b"]),
             Node("s", ("I1",), lambda v: v["I1"] - 3.0),
             Node("s2", ("s",), lambda v: v["s"] ** 2),
             Node("Wp", wp_par, lambda v: C10 + 2 * C20 * v["s"] + 3 * C30 * v["s2"]),
             Node("g", ("lam", "b"), lambda v: 2 * (v["lam"] - v["b"] ** 2)),
             Node("P", ("g", "Wp"), lambda v: v["g"] * v["Wp"])]
    if rng.random() < 0.5:
        nodes.append(Node("sigma", ("P", "lam"), lambda v: v["P"] * v["lam"]))
    scm = FormulaSCM(nodes, meta=dict(C10=C10, C20=C20, C30=C30))
    hi = rng.uniform(2.0, 7.0)

    def sample(m):
        return {"lam": rng.uniform(1.0, hi, m)}, None
    return formula_case(scm, sample, rng, n, "yeoh", name)


# ==========================================================================
# mikhmed-nabiev – wave equation and reaction–diffusion
# ==========================================================================
def wave_case(rng: np.random.Generator, n: int = 400, name: str = "wave") -> Case:
    """``u_tt = c(x)² Δu + f`` in a cell; ``c = c₀(1 + a e^{−r²/w})`` as in the inhomogeneous source."""
    u = FourierField(rng, 3, int(rng.integers(5, 12)), (1.0, 6.0))
    f = FourierField(rng, 3, 6, (0.5, 3.0), amplitude=rng.uniform(0.5, 4.0)) if rng.random() < 0.6 else None
    c0, a, w = _logu(rng, 0.5, 2.0), rng.uniform(0.2, 1.0), rng.uniform(0.03, 0.2)
    ctr = rng.uniform(0.3, 0.7, 3)
    nodes = [Node("u"), Node("u_xx"), Node("u_yy"), Node("u_zz"), Node("c")]
    if f is not None:
        nodes.append(Node("f"))
    nodes += [Node("lap", ("u_xx", "u_yy", "u_zz"), lambda v: v["u_xx"] + v["u_yy"] + v["u_zz"]),
              Node("c2", ("c",), lambda v: v["c"] ** 2),
              Node("T", ("c2", "lap"), lambda v: v["c2"] * v["lap"]),
              Node("u_tt", ("T", "f") if f is not None else ("T",),
                   lambda v: v["T"] + (v["f"] if f is not None else 0.0))]
    scm = FormulaSCM(nodes, meta=dict(c0=c0, a=a, w=w, source=f is not None))

    def sample(m):
        X = rng.uniform(0, 1, (m, 3))
        r2 = ((X - ctr) ** 2).sum(1)
        out = dict(u=u(X), u_xx=u(X, 0, 0), u_yy=u(X, 1, 1), u_zz=u(X, 2, 2), c=c0 * (1 + a * np.exp(-r2 / w)))
        if f is not None:
            out["f"] = f(X)
        return out, None
    return formula_case(scm, sample, rng, n, "wave", name)


def diffusion_case(rng: np.random.Generator, n: int = 400, name: str = "diffusion") -> Case:
    """``u_t = D Δu + k u − k₃ u³ + q`` – the reaction–diffusion grammar of the lab-3 branch (random branches)."""
    u = FourierField(rng, 3, int(rng.integers(5, 12)), (1.0, 5.0), offset=rng.uniform(-0.5, 0.5))
    D = _logu(rng, 0.01, 0.5)
    react, cube = rng.random() < 0.6, rng.random() < 0.4
    q = FourierField(rng, 3, 5, (0.5, 3.0), amplitude=rng.uniform(0.3, 2.0)) if rng.random() < 0.4 else None
    k, k3 = rng.uniform(0.5, 2.0), rng.uniform(0.3, 1.5)
    nodes = [Node("u"), Node("u_xx"), Node("u_yy"), Node("u_zz")] + ([Node("q")] if q is not None else [])
    nodes.append(Node("lap", ("u_xx", "u_yy", "u_zz"), lambda v: v["u_xx"] + v["u_yy"] + v["u_zz"]))
    par = ["lap"]
    if cube:
        nodes.append(Node("u3", ("u",), lambda v: v["u"] ** 3))
        par.append("u3")
    if react:
        par.append("u")
    if q is not None:
        par.append("q")
    nodes.append(Node("u_t", tuple(par), lambda v: D * v["lap"] + (k * v["u"] if react else 0.0)
                      - (k3 * v["u3"] if cube else 0.0) + (v["q"] if q is not None else 0.0)))
    scm = FormulaSCM(nodes, meta=dict(D=D, reaction=react, cube=cube, source=q is not None))

    def sample(m):
        X = rng.uniform(0, 1, (m, 3))
        out = dict(u=u(X), u_xx=u(X, 0, 0), u_yy=u(X, 1, 1), u_zz=u(X, 2, 2))
        if q is not None:
            out["q"] = q(X)
        return out, None
    return formula_case(scm, sample, rng, n, "wave", name)


# ==========================================================================
# Chessmatus – acoustic scattering in a heterogeneous medium (The Well maze)
# ==========================================================================
def acoustic_case(rng: np.random.Generator, n: int = 400, name: str = "acoustic") -> Case:
    """``p_tt = K (F_x + F_y) [− γ p_t | − β p]``, ``F_x = ∂_x(ρ⁻¹ p_x) = r p_xx − r² ρ_x p_x``, ``r = 1/ρ``.

    ``ρ = ρ₀ exp(h(x))`` with a random smooth ``h`` (material contrast of the
    maze); at most one extra branch of Chessmatus' six switches (damping or
    reaction), so the model fits into 12 columns.
    """
    p = FourierField(rng, 2, int(rng.integers(5, 12)), (1.0, 6.0))
    h = FourierField(rng, 2, 6, (0.5, 3.0), amplitude=rng.uniform(0.3, 1.2))
    pt = FourierField(rng, 2, 6, (1.0, 5.0))
    rho0, K = _logu(rng, 0.5, 3.0), _logu(rng, 0.5, 4.0)
    extra = rng.choice(["none", "damping", "reaction"], p=[0.4, 0.3, 0.3])
    g, b = rng.uniform(0.2, 1.5), rng.uniform(0.5, 3.0)
    nodes = [Node("p_x"), Node("p_y"), Node("p_xx"), Node("p_yy"), Node("rho"), Node("rho_x"), Node("rho_y")]
    if extra == "damping":
        nodes.append(Node("p_t"))
    if extra == "reaction":
        nodes.append(Node("p"))
    nodes += [Node("r", ("rho",), lambda v: 1.0 / v["rho"]),
              Node("Fx", ("r", "p_xx", "rho_x", "p_x"), lambda v: v["r"] * v["p_xx"] - v["r"] ** 2 * v["rho_x"] * v["p_x"]),
              Node("Fy", ("r", "p_yy", "rho_y", "p_y"), lambda v: v["r"] * v["p_yy"] - v["r"] ** 2 * v["rho_y"] * v["p_y"])]
    par = ("Fx", "Fy") + (("p_t",) if extra == "damping" else ()) + (("p",) if extra == "reaction" else ())
    nodes.append(Node("p_tt", par, lambda v: K * (v["Fx"] + v["Fy"]) - (g * v["p_t"] if extra == "damping" else 0.0)
                      - (b * v["p"] if extra == "reaction" else 0.0)))
    scm = FormulaSCM(nodes, meta=dict(K=K, rho0=rho0, extra=str(extra)))

    def sample(m):
        X = rng.uniform(0, 1, (m, 2))
        rho = rho0 * np.exp(h(X))
        out = dict(p_x=p(X, 0), p_y=p(X, 1), p_xx=p(X, 0, 0), p_yy=p(X, 1, 1), rho=rho,
                   rho_x=rho * h(X, 0), rho_y=rho * h(X, 1))
        if extra == "damping":
            out["p_t"] = pt(X)
        if extra == "reaction":
            out["p"] = p(X)
        return out, None
    return formula_case(scm, sample, rng, n, "acoustic", name)


# ==========================================================================
# TeoSable – Burgers-type branches A, V, D
# ==========================================================================
BURGERS_BRANCHES = ("A", "V", "D", "AV", "AD", "VD", "AVD")


def burgers_case(rng: np.random.Generator, n: int = 400, branches: Optional[str] = None,
                 name: str = "burgers") -> Case:
    """``u_t = −θ_A (u u_x + v u_y) + θ_V ν Δu − θ_D u`` for a random non-empty branch set (7 structures)."""
    br = branches or str(rng.choice(BURGERS_BRANCHES))
    U = FourierField(rng, 2, int(rng.integers(5, 12)), (1.0, 5.0), offset=rng.uniform(-0.5, 0.5))
    V = FourierField(rng, 2, int(rng.integers(5, 12)), (1.0, 5.0))
    tA, tV, tD = rng.uniform(0.5, 1.5), rng.uniform(0.5, 1.5) * _logu(rng, 0.02, 0.3), rng.uniform(0.2, 1.0)
    nodes = [Node(x) for x in ("u", "v", "u_x", "u_y", "u_xx", "u_yy")]
    nodes += [Node("A", ("u", "u_x", "v", "u_y"), lambda d: d["u"] * d["u_x"] + d["v"] * d["u_y"]),
              Node("V", ("u_xx", "u_yy"), lambda d: d["u_xx"] + d["u_yy"])]
    par = tuple(p for p, k in (("A", "A"), ("V", "V"), ("u", "D")) if k in br)
    nodes.append(Node("u_t", par, lambda d: (-tA * d["A"] if "A" in br else 0.0) + (tV * d["V"] if "V" in br else 0.0)
                      - (tD * d["u"] if "D" in br else 0.0)))
    scm = FormulaSCM(nodes, meta=dict(branches=br))

    def sample(m):
        X = rng.uniform(0, 1, (m, 2))
        return dict(u=U(X), v=V(X), u_x=U(X, 0), u_y=U(X, 1), u_xx=U(X, 0, 0), u_yy=U(X, 1, 1)), None
    return formula_case(scm, sample, rng, n, "burgers", name)


# ==========================================================================
# ILIAHHne63 – 2-D Navier–Stokes, cylinder wake
# ==========================================================================
_CYL_CACHE: Dict[str, Dict[str, np.ndarray]] = {}


def default_cylinder_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "external" / "cylinder_wake.npz"


def _d(a, step, axis, order=1):
    """Central five-point stencil (ILIAHHne63's ``lab2_reference.model.derivative``)."""
    w, den = ((1, -8, 0, 8, -1), 12 * step) if order == 1 else ((-1, 16, -30, 16, -1), 12 * step ** 2)
    return sum(c * np.roll(a, -o, axis=axis) for o, c in zip(range(-2, 3), w)) / den


def load_cylinder_wake(path: Optional[Path] = None, component: str = "u") -> Dict[str, np.ndarray]:
    """Roots (and measured ``u_t``) of every interior point of the cylinder wake (Re = 100)."""
    path = Path(path or default_cylinder_path())
    key = f"{path}:{component}"
    if key in _CYL_CACHE:
        return _CYL_CACHE[key]
    z = np.load(path)
    u, v, p = (z[k].astype(float) for k in ("u", "v", "p"))       # (t, y, x)
    dt, dy, dx = (float(np.diff(z[k])[0]) for k in ("time", "y", "x"))
    a, b = (u, v) if component == "u" else (v, u)                  # momentum along a, cross velocity b
    ax_main, ax_cross = (2, 1) if component == "u" else (1, 2)
    st_main, st_cross = (dx, dy) if component == "u" else (dy, dx)
    cut = (slice(2, -2),) * 3
    f = {"u": a, "v": b,
         "u_x": _d(a, st_main, ax_main), "u_y": _d(a, st_cross, ax_cross),
         "u_xx": _d(a, st_main, ax_main, 2), "u_yy": _d(a, st_cross, ax_cross, 2),
         "p_x": _d(p, st_main, ax_main), "u_t": _d(a, dt, 0)}
    out = {k: x[cut].ravel() for k, x in f.items()}
    _CYL_CACHE[key] = out
    return out


def _navier_scm(beta: float, nu: float, rho: float = 1.0) -> FormulaSCM:
    nodes = [Node(x) for x in ("u", "v", "u_x", "u_y", "u_xx", "u_yy", "p_x")]
    nodes += [Node("adv", ("u", "u_x", "v", "u_y"), lambda d: d["u"] * d["u_x"] + d["v"] * d["u_y"]),
              Node("lap", ("u_xx", "u_yy"), lambda d: d["u_xx"] + d["u_yy"]),
              Node("u_t", ("adv", "p_x", "lap"), lambda d: -beta * d["adv"] - d["p_x"] / rho + nu * d["lap"])]
    return FormulaSCM(nodes, meta=dict(beta=beta, nu=nu))


def navier_case(rng: np.random.Generator, n: int = 400, real: Optional[bool] = None,
                path: Optional[Path] = None, name: str = "navier") -> Case:
    """Momentum ``u_t = −β(u u_x + v u_y) − p_x/ρ + ν Δu`` (one component).

    Roots come from the cylinder wake (Re = 100, Raissi et al. 2019; the data
    file of ILIAHHne63's lab 2/3) when available and ``real`` is not False,
    otherwise from random smooth fields.  ``β, ν`` are random so that the
    simulated ``u_t`` is not the measured one (that is :func:`cylinder_wake_case`).
    """
    beta, nu = rng.uniform(0.6, 1.4), _logu(rng, 0.003, 0.08)
    scm = _navier_scm(beta, nu)
    real = (rng.random() < 0.5) if real is None else real
    available = Path(path or default_cylinder_path()).exists()
    if real and available:
        pool = load_cylinder_wake(path, component=str(rng.choice(["u", "v"])))
        pool = {k: v for k, v in pool.items() if k != "u_t"}
        sampler = _pool_sampler(pool, rng)
    else:
        U = FourierField(rng, 2, int(rng.integers(5, 12)), (1.0, 5.0), offset=rng.uniform(-1, 1))
        Vf = FourierField(rng, 2, int(rng.integers(5, 12)), (1.0, 5.0))
        P = FourierField(rng, 2, 6, (0.5, 4.0), amplitude=rng.uniform(0.3, 2.0))

        def sampler(m):
            X = rng.uniform(0, 1, (m, 2))
            return dict(u=U(X), v=Vf(X), u_x=U(X, 0), u_y=U(X, 1), u_xx=U(X, 0, 0), u_yy=U(X, 1, 1),
                        p_x=P(X, 0)), None
    return formula_case(scm, sampler, rng, n, "navier", name, meta=dict(real=bool(real)))


def cylinder_wake_case(rng: np.random.Generator, n: int = 1000, noise: float = 0.0, size: float = 6.0,
                       path: Optional[Path] = None, name: str = "cylinder_wake") -> Case:
    """Real case: measured ``u_t`` of the Nektar++ wake, the textbook ``β = 1, ν = 0.01``
    for the change under interventions (as The Well's measured pressure)."""
    pool = dict(load_cylinder_wake(path, "u"))
    scm = _navier_scm(1.0, 0.01)
    return formula_case(scm, _pool_sampler(pool, rng, measured_keys=("u_t",)), rng, n, "navier", name,
                        noise=noise, size=size, meta=dict(real=True, source="cylinder wake Re=100"))


# ==========================================================================
# RubtsovDN – Quanser 2-DOF quarter car
# ==========================================================================
def quarter_car_case(rng: np.random.Generator, n: int = 400, name: str = "quarter_car") -> Case:
    """Body ``m_s`` on suspension ``k_s, c_s``, wheel ``m_u`` on tire ``k_t, c_t``, road ``r(t)``.

    Nominal values of RubtsovDN's lab (Quanser, 10.1155/2014/529293) scaled by
    ``logU(0.5, 2)``; tire damping is absent with probability 0.3 (``F_ct``
    is then not a column).
    """
    ms, mu = 2.45 * _logu(rng, 0.6, 1.6), 1.0 * _logu(rng, 0.6, 1.6)
    ks, kt, cs, ct = (v * _logu(rng, 0.5, 2.0) for v in (900.0, 2500.0, 7.5, 5.0))
    tire_damp = rng.random() < 0.7
    ct = ct if tire_damp else 0.0
    A = np.array([[0, 0, 1, 0], [0, 0, 0, 1],
                  [-ks / ms, ks / ms, -cs / ms, cs / ms],
                  [ks / mu, -(ks + kt) / mu, cs / mu, -(cs + ct) / mu]])
    B = np.array([[0, 0], [0, 0], [0, 0], [kt / mu, ct / mu]])
    t = np.arange(0, 60, 0.002)
    r, rd = _multisine(rng, t, 0.3, 15.0)
    r, rd = 0.005 * r, 0.005 * rd
    x, w = _lsim_pool(A, B, np.c_[r, rd], t)
    pool = dict(x_s=x[:, 0], x_u=x[:, 1], v_s=x[:, 2], v_u=x[:, 3], r=w[:, 0], r_d=w[:, 1])
    nodes = [Node(k) for k in ("x_s", "x_u", "v_s", "v_u", "r")] + ([Node("r_d")] if tire_damp else [])
    nodes += [Node("F_s", ("x_u", "x_s"), lambda d: ks * (d["x_u"] - d["x_s"])),
              Node("F_c", ("v_u", "v_s"), lambda d: cs * (d["v_u"] - d["v_s"])),
              Node("F_t", ("r", "x_u"), lambda d: kt * (d["r"] - d["x_u"]))]
    tire = ("F_t",)
    if tire_damp:
        nodes.append(Node("F_ct", ("r_d", "v_u"), lambda d: ct * (d["r_d"] - d["v_u"])))
        tire = ("F_t", "F_ct")
    nodes += [Node("a_s", ("F_s", "F_c"), lambda d: (d["F_s"] + d["F_c"]) / ms),
              Node("a_u", tire + ("F_s", "F_c"), lambda d: (sum(d[k] for k in tire) - d["F_s"] - d["F_c"]) / mu)]
    if not tire_damp:
        pool.pop("r_d")
    scm = FormulaSCM(nodes, meta=dict(ms=ms, mu=mu, ks=ks, kt=kt, cs=cs, ct=ct))
    return formula_case(scm, _pool_sampler(pool, rng), rng, n, "quarter_car", name)


TEAM_GENERATORS = {
    "maxwell": lambda rng: (maxwell_circuit_case if rng.random() < 0.6 else sellmeier_case)(rng),
    "yeoh": lambda rng: yeoh_case(rng),
    "wave": lambda rng: (wave_case if rng.random() < 0.5 else diffusion_case)(rng),
    "acoustic": lambda rng: acoustic_case(rng),
    "burgers": lambda rng: burgers_case(rng),
    "navier": lambda rng: navier_case(rng),
    "quarter_car": lambda rng: quarter_car_case(rng),
}
