"""The collection ``{(x_i, Z_i)}``: padded arrays for the network, saved as ``.npz``.

A sample is one *view* of one model (:func:`scmformer.augment.random_views`):
node features ``(N, G)``, pair features ``(N, N, F)``, target ``Z`` ``(N, N)``
and a mask of real columns (``N = N_MAX = 12``, smaller models are padded).
Consecutive samples ``2k, 2k + 1`` are two views of the same model; ``group``
holds the model id – the stability term of the loss compares them.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional

import numpy as np

from . import augment, features, sources
from .sources import Case

__all__ = ["N_MAX", "FAMILIES", "Collection", "encode_case", "build", "special_cases"]

N_MAX = 12
FAMILIES = ("rlc", "euler", "random")
DEFAULT_MIX = {"rlc": 0.3, "euler": 0.3, "random": 0.4}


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

    def __len__(self) -> int:
        return len(self.Z)

    def subset(self, idx) -> "Collection":
        idx = np.asarray(idx)
        return Collection(self.node[idx], self.pair[idx], self.Z[idx], self.mask[idx], self.group[idx],
                          self.family[idx], [self.variables[k] for k in idx], [self.names[k] for k in idx])

    def save(self, path) -> None:
        path = Path(path)
        np.savez_compressed(path, node=self.node, pair=self.pair, Z=self.Z, mask=self.mask,
                            group=self.group, family=self.family)
        path.with_suffix(".json").write_text(json.dumps(dict(variables=self.variables, names=self.names),
                                                        ensure_ascii=False))

    @classmethod
    def load(cls, path) -> "Collection":
        path = Path(path)
        d = np.load(path.with_suffix(".npz"))
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        return cls(d["node"], d["pair"], d["Z"], d["mask"], d["group"], d["family"],
                   meta["variables"], meta["names"])

    def summary(self) -> Dict[str, Dict[str, float]]:
        out = {}
        for k, f in enumerate(FAMILIES):
            sel = self.family == k
            if sel.any():
                nv = self.mask[sel].sum(1)
                ne = self.Z[sel].sum((1, 2))
                out[f] = dict(samples=int(sel.sum()), models=int(len(np.unique(self.group[sel]))),
                              columns_mean=float(nv.mean()), edges_mean=float(ne.mean()),
                              density=float((ne / (nv * (nv - 1))).mean()))
        return out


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
}


def build(n_models: int, seed: int = 0, mix: Optional[Mapping[str, float]] = None, n_views: int = 2,
          verbose: bool = False) -> Collection:
    """``n_models`` simulated models × ``n_views`` views each."""
    mix = dict(mix or DEFAULT_MIX)
    fams = list(mix)
    p = np.array([mix[f] for f in fams], float)
    p /= p.sum()
    rng = np.random.default_rng(seed)
    rows = {k: [] for k in ("node", "pair", "Z", "mask", "group", "family")}
    variables, names = [], []
    for g in range(n_models):
        fam = str(rng.choice(fams, p=p))
        case = GENERATORS[fam](rng)
        for v in augment.random_views(case, rng, n_views=n_views):
            node, pair, Z, mask = encode_case(v)
            for k, a in zip(("node", "pair", "Z", "mask"), (node, pair, Z, mask)):
                rows[k].append(a)
            rows["group"].append(g)
            rows["family"].append(FAMILIES.index(fam))
            variables.append(list(v.variables))
            names.append(v.name)
        if verbose and (g + 1) % 200 == 0:
            print(f"  {g + 1}/{n_models} models")
    return Collection(*(np.stack(rows[k]) for k in ("node", "pair", "Z", "mask")),
                      np.array(rows["group"]), np.array(rows["family"]), variables, names)


def special_cases(seed: int = 2026, n: int = 1000) -> Dict[str, Case]:
    """The cases shown in the notebook (all interventions available; views are cut later).

    * ``rlc_lab3`` – the circuit of lab 3: ``R = 10 Ом, L = 1 мГн, C = 1 мкФ``, noise 2 %, ``δ = 10``;
    * ``anu3`` – ANU case 3, γ = 1.4, our solver;
    * ``the_well`` – The Well frames (Clawpack, γ = 1.4), measured pressure.
    """
    rng = np.random.default_rng(seed)
    return {
        "rlc_lab3": sources.rlc_case(rng, n=n, R=10.0, L=1e-3, C=1e-6, noise=0.02, size=10.0, name="rlc_lab3"),
        "anu3": sources.euler_case(rng, n=n, anu=3, gamma=1.4, noise=0.02, size=6.0, grid=48, name="anu3"),
        "the_well": sources.well_case(rng, n=n, noise=0.02, size=6.0),
    }
