"""The collection ``{(x_i, Z_i)}``: padded arrays for the network, saved as ``.npz``.

A sample is one *view* of one model (:func:`scmformer.augment.random_views`):
node features ``(N, G)``, pair features ``(N, N, F)``, target ``Z`` ``(N, N)``
and a mask of real columns (``N = N_MAX = 12``, smaller models are padded).

For the Perceiver (:mod:`scmformer.perceiver`) a sample also keeps its **raw
cells**: ``R_OBS`` observational rows and ``R_DO`` rows of every available
``do(X_j)``, standardised by the observational mean and standard deviation of
each column (``cells (T, N)``), and the regime of every row
(``regime (T,)``: ``0`` – observational, ``j + 1`` – ``do(X_j)``, ``−1`` – padding).
No hand-made statistics – only the numbers.
Consecutive samples ``2k, 2k + 1`` are two views of the same model; ``group``
holds the model id – the stability term of the loss compares them.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from . import augment, features, sources
from .sources import Case
from .team_sources import TEAM_FAMILIES, TEAM_GENERATORS, cylinder_wake_case
from rlcfreq.structure import OBS, regime_name

__all__ = ["N_MAX", "R_OBS", "R_DO", "T_MAX", "BASE_FAMILIES", "FAMILIES", "EXTRA_FAMILIES", "ALL_FAMILIES", "DEFAULT_MIX", "EXTENDED_MIX",
           "Collection", "encode_case", "raw_cells", "build", "special_cases"]

N_MAX = 12
R_OBS, R_DO = 64, 24
T_MAX = R_OBS + N_MAX * R_DO
BASE_FAMILIES = ("rlc", "euler", "random")
FAMILIES = BASE_FAMILIES + TEAM_FAMILIES
EXTRA_FAMILIES = ("random_big",)             # v3: random SCMs with 13–20 columns (stored with N = 20)
ALL_FAMILIES = FAMILIES + EXTRA_FAMILIES
DEFAULT_MIX = {"rlc": 0.3, "euler": 0.3, "random": 0.4}           # the collection of the first version
EXTENDED_MIX = {"rlc": 0.12, "euler": 0.12, "random": 0.16, **{f: 0.6 / len(TEAM_FAMILIES) for f in TEAM_FAMILIES}}


@dataclass
class Collection:
    node: np.ndarray          # (S, N, G)
    pair: np.ndarray          # (S, N, N, F)
    Z: np.ndarray             # (S, N, N)
    mask: np.ndarray          # (S, N) bool
    group: np.ndarray         # (S,)
    family: np.ndarray        # (S,) index into FAMILIES
    variables: List[List[str]] = field(default_factory=list)
    names: List[str] = field(default_factory=list)
    cells: Optional[np.ndarray] = None    # (S, T, N) float16
    regime: Optional[np.ndarray] = None   # (S, T) int8

    def __len__(self) -> int:
        return len(self.Z)

    def subset(self, idx) -> "Collection":
        idx = np.asarray(idx)
        return Collection(self.node[idx], self.pair[idx], self.Z[idx], self.mask[idx], self.group[idx],
                          self.family[idx], [self.variables[k] for k in idx], [self.names[k] for k in idx],
                          None if self.cells is None else self.cells[idx],
                          None if self.regime is None else self.regime[idx])

    def where(self, families) -> "Collection":
        """Samples of the given families (names)."""
        fam = [ALL_FAMILIES.index(f) for f in families]
        return self.subset(np.flatnonzero(np.isin(self.family, fam)))

    @staticmethod
    def concat(cols: List["Collection"]) -> "Collection":
        off, groups = 0, []
        for c in cols:
            groups.append(c.group + off)
            off = groups[-1].max() + 1 if len(c) else off
        cat = lambda k: np.concatenate([getattr(c, k) for c in cols])
        raw = all(c.cells is not None for c in cols)
        return Collection(cat("node"), cat("pair"), cat("Z"), cat("mask"), np.concatenate(groups), cat("family"),
                          sum((c.variables for c in cols), []), sum((c.names for c in cols), []),
                          cat("cells") if raw else None, cat("regime") if raw else None)

    def pad(self, n: int) -> "Collection":
        """The same samples padded to ``n`` columns (raw cells are dropped)."""
        S, N = self.mask.shape
        if n == N:
            return self
        if n < N:
            raise ValueError(f"cannot pad {N} columns down to {n}")
        node = np.zeros((S, n, self.node.shape[-1]), np.float32)
        pair = np.zeros((S, n, n, self.pair.shape[-1]), np.float32)
        Z = np.zeros((S, n, n), np.float32)
        mask = np.zeros((S, n), bool)
        node[:, :N], pair[:, :N, :N], Z[:, :N, :N], mask[:, :N] = self.node, self.pair, self.Z, self.mask
        return Collection(node, pair, Z, mask, self.group, self.family, self.variables, self.names)

    def save(self, path) -> None:
        path = Path(path)
        extra = {} if self.cells is None else dict(cells=self.cells, regime=self.regime)
        np.savez_compressed(path, node=self.node, pair=self.pair, Z=self.Z, mask=self.mask,
                            group=self.group, family=self.family, **extra)
        path.with_suffix(".json").write_text(json.dumps(dict(variables=self.variables, names=self.names),
                                                        ensure_ascii=False))

    @classmethod
    def load(cls, path) -> "Collection":
        path = Path(path)
        d = np.load(path.with_suffix(".npz"))
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        return cls(d["node"], d["pair"], d["Z"], d["mask"], d["group"], d["family"],
                   meta["variables"], meta["names"],
                   d["cells"] if "cells" in d.files else None, d["regime"] if "regime" in d.files else None)

    def summary(self) -> Dict[str, Dict[str, float]]:
        out = {}
        for k, f in enumerate(ALL_FAMILIES):
            sel = self.family == k
            if sel.any():
                nv = self.mask[sel].sum(1)
                ne = self.Z[sel].sum((1, 2))
                out[f] = dict(samples=int(sel.sum()), models=int(len(np.unique(self.group[sel]))),
                              columns_mean=float(nv.mean()), edges_mean=float(ne.mean()),
                              density=float((ne / (nv * (nv - 1))).mean()))
        return out


def raw_cells(case: Case, n_max: int = N_MAX, r_obs: int = R_OBS, r_do: int = R_DO,
              rng: Optional[np.random.Generator] = None):
    """``cells (T, n_max)`` float16 and ``regime (T,)`` int8 of one case (see the module docstring)."""
    rng = rng or np.random.default_rng(0)
    n = len(case.variables)
    obs = case.regimes[OBS][case.variables].to_numpy(float)
    mu, sd = obs.mean(0), obs.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    T = r_obs + n_max * r_do
    cells = np.zeros((T, n_max), np.float32)
    regime = np.full(T, -1, np.int8)

    def put(start, X, r, code):
        idx = rng.choice(len(X), min(r, len(X)), replace=False)
        Y = np.clip((X[idx] - mu) / sd, -20, 20)
        cells[start:start + len(idx), :n] = Y
        regime[start:start + len(idx)] = code
    put(0, obs, r_obs, 0)
    pos = r_obs
    for j, v in enumerate(case.variables):
        df = case.regimes.get(regime_name(v))
        if df is not None:
            put(pos, df[case.variables].to_numpy(float), r_do, j + 1)
            pos += r_do
    return cells.astype(np.float16), regime


def encode_case(case: Case, n_max: int = N_MAX):
    """Padded arrays ``(node, pair, Z, mask)`` of one case (a view)."""
    n = len(case.variables)
    if n > n_max:
        raise ValueError(f"{n} columns > N_MAX = {n_max}")
    G, F = features.encode(case.regimes, case.variables)
    node = np.zeros((n_max, G.shape[1]), np.float32)
    pair = np.zeros((n_max, n_max, F.shape[2]), np.float32)
    Z = np.zeros((n_max, n_max), np.float32)
    mask = np.zeros(n_max, bool)
    node[:n], pair[:n, :n], Z[:n, :n], mask[:n] = G, F, case.adjacency(), True
    return node, pair, Z, mask


GENERATORS: Dict[str, Callable] = {
    "rlc": lambda rng: sources.rlc_case(rng),
    "euler": lambda rng: sources.euler_case(rng, anu=int(rng.choice([3, 6, 12])) if rng.random() < 0.3 else None),
    "random": lambda rng: sources.random_case(rng),
    **TEAM_GENERATORS,
    "random_big": lambda rng: sources.random_case(rng, n_vars=int(rng.integers(13, 21))),
}


def build(n_models: int, seed: int = 0, mix: Optional[Mapping[str, float]] = None, n_views: int = 2,
          verbose: bool = False, raw: bool = True, generators: Optional[Mapping[str, Callable]] = None,
          n_max: int = N_MAX, raw_rows: Tuple[int, int] = (R_OBS, R_DO)) -> Collection:
    """``n_models`` simulated models × ``n_views`` views each (``raw`` – keep the cells for the Perceiver)."""
    gens = dict(GENERATORS, **(generators or {}))
    mix = dict(mix or DEFAULT_MIX)
    fams = list(mix)
    p = np.array([mix[f] for f in fams], float)
    p /= p.sum()
    rng = np.random.default_rng(seed)
    rows = {k: [] for k in ("node", "pair", "Z", "mask", "group", "family", "cells", "regime")}
    variables, names = [], []
    for g in range(n_models):
        fam = str(rng.choice(fams, p=p))
        case = gens[fam](rng)
        for v in augment.random_views(case, rng, n_views=n_views):
            node, pair, Z, mask = encode_case(v, n_max)
            if raw:
                c, r = raw_cells(v, n_max, *raw_rows, rng=rng)
                rows["cells"].append(c)
                rows["regime"].append(r)
            for k, a in zip(("node", "pair", "Z", "mask"), (node, pair, Z, mask)):
                rows[k].append(a)
            rows["group"].append(g)
            rows["family"].append(ALL_FAMILIES.index(fam) if fam in ALL_FAMILIES else -1)
            variables.append(list(v.variables))
            names.append(v.name)
        if verbose and (g + 1) % 200 == 0:
            print(f"  {g + 1}/{n_models} models")
    return Collection(*(np.stack(rows[k]) for k in ("node", "pair", "Z", "mask")),
                      np.array(rows["group"]), np.array(rows["family"]), variables, names,
                      np.stack(rows["cells"]) if raw else None, np.stack(rows["regime"]) if raw else None)


def special_cases(seed: int = 2026, n: int = 1000) -> Dict[str, Case]:
    """The cases shown in the notebook (all interventions available; views are cut later).

    * ``rlc_lab3`` – the circuit of lab 3: ``R = 10 Ом, L = 1 мГн, C = 1 мкФ``, noise 2 %, ``δ = 10``;
    * ``anu3`` – ANU case 3, γ = 1.4, our solver;
    * ``the_well`` – The Well frames (Clawpack, γ = 1.4), measured pressure;
    * ``cylinder_wake`` – cylinder wake Re = 100 (Nektar++), measured ``u_t`` (team data, ILIAHHne63).
    """
    rng = np.random.default_rng(seed)
    return {
        "rlc_lab3": sources.rlc_case(rng, n=n, R=10.0, L=1e-3, C=1e-6, noise=0.02, size=10.0, name="rlc_lab3"),
        "anu3": sources.euler_case(rng, n=n, anu=3, gamma=1.4, noise=0.02, size=6.0, grid=48, name="anu3"),
        "the_well": sources.well_case(rng, n=n, noise=0.02, size=6.0),
        "cylinder_wake": cylinder_wake_case(rng, n=n, noise=0.02, size=6.0),
    }
