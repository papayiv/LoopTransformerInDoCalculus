"""Figures of lab 4.  Graphs are drawn by :func:`rlcfreq.structure.draw_column_graph` of lab 3."""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from rlcfreq.structure import RLC_LABELS, RLC_POS, draw_column_graph

from .sources import EULER_ROOTS

__all__ = ["layout", "draw_sequence", "draw_gamma", "draw_history", "draw_approximation", "EULER_POS",
           "EULER_LABELS"]

EULER_POS = {"rho": (0.0, 0.0), "mx": (0.0, 1.5), "my": (0.0, -1.5), "E": (0.0, -3.0),
             "u": (1.2, 1.5), "v": (1.2, -1.5), "K": (2.4, 0.0), "p": (3.6, -1.5),
             "FxE": (4.8, 1.0), "FyE": (4.8, -2.5)}
EULER_LABELS = {"rho": r"$\rho$", "mx": "$m_x$", "my": "$m_y$", "E": "$E$", "u": "$u$", "v": "$v$",
                "K": "$K$", "p": "$p$", "FxE": "$F^E_x$", "FyE": "$F^E_y$"}
BLUE, GREY = "#2a78d6", "#a8a7a2"


def layout(variables: Sequence[str], family: str):
    """Positions, labels and roots for :func:`draw_column_graph`."""
    if family == "rlc" and set(variables) <= set(RLC_POS):
        return {v: RLC_POS[v] for v in variables}, RLC_LABELS, ("v", "q", "i")
    if family == "euler" and set(variables) <= set(EULER_POS):
        return {v: EULER_POS[v] for v in variables}, EULER_LABELS, EULER_ROOTS
    n = len(variables)
    ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    return ({v: (1.6 * np.cos(a), 1.6 * np.sin(a)) for v, a in zip(variables, ang)},
            {v: v for v in variables}, ())


def _draw_skeleton(ax, pairs, pos, labels, roots, variables, title):
    import networkx as nx

    G = nx.Graph()
    G.add_nodes_from(variables)
    G.add_edges_from(pairs)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=GREY, width=0.9)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=420, edgecolors="#555", linewidths=0.6,
                           node_color=["#4C9AFF" if v in roots else "#8ED18E" for v in variables])
    nx.draw_networkx_labels(G, pos, labels={v: labels.get(v, v) for v in variables}, ax=ax, font_size=8)
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()
    xs = [q[0] for q in pos.values()]
    ys = [q[1] for q in pos.values()]
    ax.set_xlim(min(xs) - 0.35, max(xs) + 0.35)
    ax.set_ylim(min(ys) - 0.45, max(ys) + 0.45)


def draw_sequence(fc, axes=None, title: str = "", show_mask: bool = True):
    """Row 1: attention masks ``A_0..A_{K−1}`` (skeleton the loop sees); row 2: ``Z_k = ILP(Γ_k)``
    coloured against the truth (green – correct, red – extra, orange – reversed, grey – missing)."""
    import matplotlib.pyplot as plt

    c = fc.case
    pos, labels, roots = layout(c.variables, c.family)
    K = len(fc.graphs)
    rows = 2 if show_mask else 1
    if axes is None:
        fig, axes = plt.subplots(rows, K, figsize=(3.4 * K, 3.0 * rows), squeeze=False)
    else:
        fig = axes.flat[0].figure
    axes = np.atleast_2d(axes)
    kw = dict(variables=c.variables, pos=pos, labels=labels, roots=roots, node_size=420, font_size=8)
    for k in range(K):
        if show_mask:
            A = fc.masks[k]
            n = len(c.variables)
            skel = [(c.variables[i], c.variables[j]) for i in range(n) for j in range(i + 1, n) if A[i, j]]
            _draw_skeleton(axes[0, k], skel, pos, labels, roots, c.variables,
                           f"маска $A_{{{k}}}$: {len(skel)} пар")
        m = fc.metrics[k]
        draw_column_graph(axes[rows - 1, k], fc.graphs[k], c.edges,
                          title=f"$Z_{{{k + 1}}}$ = ILP($\\Gamma_{{{k + 1}}}$): SHD {m['shd']}, F1 {m['f1']:.2f}",
                          **kw)
    from matplotlib.lines import Line2D
    from rlcfreq.structure import EDGE_COLORS
    handles = [Line2D([], [], color=EDGE_COLORS[k], lw=2, ls="-" if k != "пропущено" else "--", label=f"ребро {k}")
               for k in EDGE_COLORS]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    if title:
        fig.suptitle(title, fontsize=11)
    return fig


def draw_gamma(ax, G: np.ndarray, variables: Sequence[str], truth: Optional[set] = None,
               labels: Optional[Mapping] = None, title: str = r"$\Gamma_{ij}$: вероятность ребра $X_j\to X_i$"):
    labels = labels or {}
    n = len(variables)
    im = ax.imshow(G, vmin=0, vmax=1, cmap="Blues")
    if truth is not None:
        from matplotlib.patches import Rectangle
        k = {v: m for m, v in enumerate(variables)}
        for p, c in truth:
            ax.add_patch(Rectangle((k[p] - 0.5, k[c] - 0.5), 1, 1, fill=False, ec="#e34948", lw=1.4))
    for i in range(n):
        for j in range(n):
            if i != j and G[i, j] >= 0.05:
                txt = f"{G[i, j]:.2f}"
                ax.text(j, i, "1" if txt == "1.00" else txt[1:], ha="center", va="center",
                        fontsize=6.5, color="white" if G[i, j] > 0.6 else "#222")
    names = [labels.get(v, v) for v in variables]
    ax.set_xticks(range(n), names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n), names, fontsize=8)
    ax.set_xlabel("родитель $X_j$")
    ax.set_ylabel("потомок $X_i$")
    ax.set_title(title, fontsize=10)
    ax.grid(False)
    return im


def draw_history(history: List[Dict], axes=None):
    """Loss terms (train / validation) and validation F1 per loop over epochs."""
    import matplotlib.pyplot as plt

    H = pd.DataFrame(history)
    if axes is None:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    terms = [("total", "полная"), ("accuracy", "точность (BCE)"), ("stability", "устойчивость")]
    ax = axes[0]
    for key, color in (("train_total", BLUE), ("val_total", "#eb6834")):
        if key in H:
            ax.plot(H["epoch"], H[key], color=color, lw=1.6, label=key.split("_")[0])
    ax.set_title("функция потерь")
    ax.set_xlabel("эпоха")
    ax.legend(frameon=False)
    ax = axes[1]
    for key, lab in terms[1:] + [("complexity", "сложность (ср. Γ)")]:
        if f"val_{key}" in H:
            ax.plot(H["epoch"], H[f"val_{key}"], lw=1.4, label=lab)
    ax.set_yscale("log")
    ax.set_title("слагаемые на валидации")
    ax.set_xlabel("эпоха")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[2]
    f1 = [c for c in H.columns if c.startswith("val_f1_loop")]
    cmap = plt.get_cmap("Blues")
    for m, c in enumerate(f1):
        ax.plot(H["epoch"], H[c], color=cmap(0.35 + 0.65 * m / max(len(f1) - 1, 1)), lw=1.4,
                label=f"петля {c[-1]}")
    ax.set_title("F1 рёбер на валидации (порог 0.5)")
    ax.set_xlabel("эпоха")
    ax.legend(frameon=False, fontsize=8)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    return axes[0].figure


def draw_approximation(df: pd.DataFrame, pred: pd.DataFrame, columns: Sequence[str], labels: Mapping,
                       r2: Mapping[str, float], axes=None, max_points: int = 400):
    """Measured column vs the SCM approximation (chain of fitted equations from the inputs)."""
    import matplotlib.pyplot as plt

    if axes is None:
        fig, axes = plt.subplots(1, len(columns), figsize=(3.0 * len(columns), 3.0), squeeze=False)
        axes = axes[0]
    idx = np.arange(min(len(df), max_points))
    for ax, c in zip(axes, columns):
        x, y = df[c].to_numpy()[idx], pred[c].to_numpy()[idx]
        ax.scatter(x, y, s=5, color=BLUE, alpha=0.5, lw=0)
        lo, hi = np.min([x.min(), y.min()]), np.max([x.max(), y.max()])
        ax.plot([lo, hi], [lo, hi], color="#555", lw=0.8)
        ax.set_title(f"{labels.get(c, c)}: $R^2$ = {r2[c]:.3f}", fontsize=10)
        ax.set_xlabel("данные")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("модель $f_G(\\hat w, x)$")
    return axes[0].figure
