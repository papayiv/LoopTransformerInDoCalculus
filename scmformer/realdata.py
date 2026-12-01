"""A real observational data set without a known graph: used-car listings (CarDekho).

``data/cardekho.csv`` – 8128 listings of used cars in India: ``name, year,
selling_price, km_driven, fuel, seller_type, transmission, owner,
mileage(km/ltr/kg), engine, max_power, seats``.

Preparation (:func:`load_cardekho`)
-----------------------------------
* ``name`` is dropped (≈ 2000 distinct models – an identifier, not a variable);
* ``max_power`` is parsed to a number (bhp), rows with missing technical data
  (≈ 2.7 %) and the 5 "Test Drive Car" rows are removed;
* the categorical columns are **one-hot encoded with a reference level**: the
  most frequent level of each category is dropped (``fuel = Diesel``,
  ``seller = Individual``, ``transmission = Manual``, ``owner = First``).
  Keeping all levels would add an exact linear constraint
  (dummies of one category sum to 1) – a deterministic dependence that is not
  causal and that breaks partial correlations;
* nothing else: no logarithms, no outlier filtering – the features of
  :mod:`scmformer.features` standardise the columns and include the
  ``log|x|`` statistics themselves.

There are **no interventions** – the case contains only the observational
regime, so the network has to rely on the observational features
(correlations, partial correlations, higher moments).

:data:`DOMAIN_PRIOR` lists dependencies one would expect from common sense
about cars.  It is *not* a ground truth – it is a reference to discuss the
forecast against (:func:`compare_with_prior`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from rlcfreq.structure import OBS

from .sources import Case

__all__ = ["load_cardekho", "cardekho_case", "DOMAIN_PRIOR", "SHORT", "compare_with_prior", "draw_real_graph",
           "edge_kind", "prior_scores"]

NUMERIC = ["year", "selling_price", "km_driven", "mileage", "engine", "max_power", "seats"]
REFERENCE = {"fuel": "Diesel", "seller_type": "Individual", "transmission": "Manual", "owner": "First Owner"}
SHORT = {"fuel_Petrol": "petrol", "fuel_CNG": "cng", "fuel_LPG": "lpg",
         "seller_type_Dealer": "dealer", "seller_type_Trustmark Dealer": "trustmark",
         "transmission_Automatic": "automatic",
         "owner_Second Owner": "owner2", "owner_Third Owner": "owner3", "owner_Fourth & Above Owner": "owner4+",
         "selling_price": "price", "km_driven": "km", "max_power": "power"}

# (cause, effect, why) – common-sense expectations, not a ground truth
DOMAIN_PRIOR: List[Tuple[str, str, str]] = [
    ("year", "price", "newer cars cost more"),
    ("year", "km", "older cars have been driven more"),
    ("year", "owner2", "older cars changed hands more often"),
    ("year", "owner3", "older cars changed hands more often"),
    ("year", "owner4+", "older cars changed hands more often"),
    ("km", "price", "mileage on the odometer lowers the price"),
    ("engine", "power", "bigger engine – more power"),
    ("engine", "mileage", "bigger engine – higher consumption"),
    ("power", "price", "powerful cars are expensive"),
    ("automatic", "price", "automatic gearbox is a premium option"),
    ("petrol", "mileage", "diesel engines are more economical"),
    ("petrol", "engine", "diesel engines are larger"),
    ("seats", "engine", "large (7-seat) cars need larger engines"),
    ("dealer", "price", "dealers sell newer, dearer cars"),
    ("trustmark", "price", "certified cars cost more"),
    ("owner2", "price", "every previous owner lowers the price"),
    ("cng", "mileage", "CNG mileage is measured in km/kg"),
]


def load_cardekho(path, reference: Dict[str, str] = REFERENCE, short: bool = True) -> Tuple[pd.DataFrame, Dict]:
    """``(numeric frame, info)`` – see the module docstring; ``info`` records what was removed."""
    raw = pd.read_csv(Path(path))
    df = raw.drop(columns=["name"]).rename(columns={"mileage(km/ltr/kg)": "mileage"})
    df["max_power"] = pd.to_numeric(df["max_power"].astype(str).str.extract(r"([0-9.]+)")[0], errors="coerce")
    n0 = len(df)
    df = df[df.owner != "Test Drive Car"]
    n_test = n0 - len(df)
    df = df.dropna()
    n_na = n0 - n_test - len(df)
    parts = [df[NUMERIC].astype(float)]
    for col, ref in reference.items():
        d = pd.get_dummies(df[col], prefix=col).astype(float)
        parts.append(d.drop(columns=[f"{col}_{ref}"]))
    out = pd.concat(parts, axis=1).reset_index(drop=True)
    if short:
        out = out.rename(columns=SHORT)
    info = dict(rows_raw=n0, rows=len(out), removed_test_drive=n_test, removed_missing=n_na,
                columns=list(out.columns), reference=dict(reference))
    return out, info


def cardekho_case(df: pd.DataFrame, name: str = "cardekho") -> Case:
    """Observational-only case with an unknown graph (``edges`` empty)."""
    return Case(name, "real", [str(c) for c in df.columns], set(), {OBS: df.reset_index(drop=True)})


def compare_with_prior(edges: set, gamma: np.ndarray, variables: Sequence[str],
                       prior: Sequence[Tuple[str, str, str]] = DOMAIN_PRIOR) -> pd.DataFrame:
    """For every expected dependency: is it in the forecast, in which direction, Γ both ways."""
    k = {v: i for i, v in enumerate(variables)}
    rows = []
    for a, b, why in prior:
        if a not in k or b not in k:
            continue
        g_ab, g_ba = float(gamma[k[b], k[a]]), float(gamma[k[a], k[b]])
        status = "→ as expected" if (a, b) in edges else ("← reversed" if (b, a) in edges else "missing")
        rows.append({"cause": a, "effect": b, "Γ(cause→effect)": round(g_ab, 3), "Γ(effect→cause)": round(g_ba, 3),
                     "forecast": status, "why expected": why})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# drawing: columns grouped by meaning (age & usage – technical – market), edges coloured vs. the prior
POS = {"owner2": (-1.6, 1.6), "owner3": (-1.6, 0.0), "owner4+": (-1.6, -1.6),
       "year": (0.0, 0.0), "km": (0.9, -2.0),
       "seats": (1.2, 3.4), "petrol": (0.6, 1.9), "lpg": (2.6, 4.0), "cng": (4.2, 4.0),
       "engine": (2.6, 2.4), "mileage": (2.4, 0.7), "power": (4.2, 2.1),
       "automatic": (5.8, 3.2), "price": (5.8, 0.4), "dealer": (5.6, -1.9), "trustmark": (3.6, -1.9)}
GROUP = {**{v: "age" for v in ("year", "km", "owner2", "owner3", "owner4+")},
         **{v: "tech" for v in ("seats", "petrol", "lpg", "cng", "engine", "mileage", "power")},
         **{v: "market" for v in ("automatic", "price", "dealer", "trustmark")}}
GROUP_COLOR = {"age": "#cfe3fa", "tech": "#d9f2e6", "market": "#fde3cf"}
EDGE_STYLE = {"as expected": "#008a17", "reversed": "#f47230", "not in the prior": "#257de0"}


def edge_kind(edge, prior=DOMAIN_PRIOR) -> str:
    pairs = {(a, b) for a, b, _ in prior}
    if edge in pairs:
        return "as expected"
    if edge[::-1] in pairs:
        return "reversed"
    return "not in the prior"


def draw_real_graph(ax, edges: set, variables: Sequence[str], gamma: np.ndarray = None, title: str = "",
                    prior=DOMAIN_PRIOR, show_missing: bool = True):
    """DAG of the CarDekho columns; colour – relation to :data:`DOMAIN_PRIOR`, width – Γ of the edge."""
    import networkx as nx
    from matplotlib.lines import Line2D

    k = {v: i for i, v in enumerate(variables)}
    pos = {v: POS.get(v, (np.cos(i), np.sin(i))) for i, v in enumerate(variables)}
    G = nx.DiGraph()
    G.add_nodes_from(variables)
    if show_missing:
        miss = [(a, b) for a, b, _ in prior if a in k and b in k and (a, b) not in edges and (b, a) not in edges]
        nx.draw_networkx_edges(G, pos, edgelist=miss, ax=ax, edge_color="#b5b5b5", style="dotted", width=1.0,
                               arrows=True, arrowsize=8, node_size=900, connectionstyle="arc3,rad=0.08")
    for kind, col in EDGE_STYLE.items():
        el = [e for e in edges if edge_kind(e, prior) == kind]
        if not el:
            continue
        w = [0.8 + 2.4 * (float(gamma[k[c], k[p]]) if gamma is not None else 0.5) for p, c in el]
        nx.draw_networkx_edges(G, pos, edgelist=el, ax=ax, edge_color=col, width=w, arrows=True, arrowsize=13,
                               node_size=900, connectionstyle="arc3,rad=0.08")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=900, edgecolors="#555", linewidths=0.7,
                           node_color=[GROUP_COLOR.get(GROUP.get(v), "#eee") for v in variables])
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=7.5)
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()
    ax.set_xlim(-2.3, 6.6)
    ax.set_ylim(-2.7, 4.7)
    handles = [Line2D([], [], color=c, lw=2, label={"as expected": "совпадает с ожиданием",
                                                    "reversed": "ожидаемая связь, обратное направление",
                                                    "not in the prior": "нет в списке ожиданий"}[k])
               for k, c in EDGE_STYLE.items()]
    if show_missing:
        handles.append(Line2D([], [], color="#b5b5b5", ls=":", lw=1.5, label="ожидалась, но не найдена"))
    return handles


def prior_scores(edges: set, prior=DOMAIN_PRIOR) -> Dict[str, float]:
    """How many expected dependencies are found (any direction / right direction) and the share of
    found edges that are expected (in any direction)."""
    pairs = {(a, b) for a, b, _ in prior}
    und = {frozenset(p) for p in pairs}
    found_any = sum(1 for p in pairs if p in edges or p[::-1] in edges)
    found_dir = sum(1 for p in pairs if p in edges)
    expected_share = np.mean([frozenset(e) in und for e in edges]) if edges else 0.0
    return {"ожидаемых связей": len(pairs), "найдено (любое направление)": found_any,
            "найдено (то же направление)": found_dir, "рёбер в прогнозе": len(edges),
            "доля рёбер из списка ожиданий": round(float(expected_share), 3)}
