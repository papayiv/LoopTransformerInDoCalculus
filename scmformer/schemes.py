"""Architecture schemes for the notebook and the slides (matplotlib, no extra tools).

* :func:`perceiver_scheme` – raw cells → tokens → latent array → pair queries → Γ_k, × K;
* :func:`loop_scheme` – the first-version loop transformer for comparison;
* :func:`comparison_scheme` – what each model gets as input and how its cost scales;
* :func:`families_figure` – one example graph of every family of the collection.
"""
from __future__ import annotations

from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

__all__ = ["PALETTE", "perceiver_scheme", "loop_scheme", "comparison_scheme", "families_figure"]

# validated categorical palette (light mode), fixed order
PALETTE = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600",
               magenta="#ee7fac", green="#008a17", violet="#6a4ce2", red="#ec4647",
               ink="#191919", ink2="#666666", grid="#d9d9d9", panel="#f5f5f5")


def _box(ax, x, y, w, h, text, color, fs=9.5, fill_alpha=0.13, weight="normal", ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec=color, alpha=fill_alpha, lw=0))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="none", ec=color, lw=1.4))
    ax.text(x + (w / 2 if ha == "center" else 0.08), y + h / 2, text, ha=ha, va="center",
            fontsize=fs, color=PALETTE["ink"], weight=weight)


def _arrow(ax, p, q, color=None, rad=0.0, lw=1.4, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, lw=lw,
                                 color=color or PALETTE["ink2"], connectionstyle=f"arc3,rad={rad}"))


def _cells(ax, x0, y0, rows=7, cols=5, w=0.22, h=0.17):
    """Grid of data cells, rows coloured by regime: obs / do(X_2) / do(X_4)."""
    reg = ["obs"] * 3 + ["do2"] * 2 + ["do4"] * 2
    col = {"obs": PALETTE["grid"], "do2": PALETTE["orange"], "do4": PALETTE["violet"]}
    rng = np.random.default_rng(3)
    for r in range(rows):
        for c in range(cols):
            tgt = (reg[r] == "do2" and c == 1) or (reg[r] == "do4" and c == 3)
            ax.add_patch(Rectangle((x0 + c * w, y0 + (rows - 1 - r) * h), w * 0.92, h * 0.88,
                                   fc=col[reg[r]], alpha=0.85 if tgt else 0.3, ec="white", lw=0.6))
            ax.text(x0 + c * w + w * 0.46, y0 + (rows - 1 - r) * h + h * 0.44, f"{rng.normal():.1f}",
                    ha="center", va="center", fontsize=5.2, color=PALETTE["ink"])
    for c in range(cols):
        ax.text(x0 + c * w + w * 0.46, y0 + rows * h + 0.05, f"$X_{c + 1}$", ha="center", fontsize=8)
    ax.text(x0 - 0.06, y0 + (rows - 1.5) * h, "obs", ha="right", va="center", fontsize=7, color=PALETTE["ink2"])
    ax.text(x0 - 0.06, y0 + 2.5 * h, "do($X_2$)", ha="right", va="center", fontsize=7, color=PALETTE["orange"])
    ax.text(x0 - 0.06, y0 + 0.5 * h, "do($X_4$)", ha="right", va="center", fontsize=7, color=PALETTE["violet"])


def _mini_graph(ax, cx, cy, r, A, color, labels=None, node_size=0.06):
    n = len(A)
    ang = np.pi / 2 + np.arange(n) * 2 * np.pi / n
    P = np.c_[cx + r * np.cos(ang), cy + r * np.sin(ang)]
    for i in range(n):
        for j in range(n):
            if A[i, j] > 0.02:
                _arrow(ax, P[j], P[i], color=color, lw=0.4 + 1.6 * float(A[i, j]))
    for k, (x, y) in enumerate(P):
        ax.add_patch(plt.Circle((x, y), node_size, fc="white", ec=PALETTE["ink"], lw=0.9, zorder=5))
        if labels:
            ax.text(x, y, labels[k], ha="center", va="center", fontsize=6, zorder=6)


def perceiver_scheme(ax: Optional[plt.Axes] = None, K: int = 4):
    """The Perceiver for causal structure (scmformer.perceiver)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(15, 6.2))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    P = PALETTE
    # input
    ax.text(0.95, 5.85, "1  raw sample", fontsize=11, weight="bold")
    _cells(ax, 0.55, 3.55)
    ax.text(1.1, 3.25, "any number of columns,\nrows and regimes", ha="center", fontsize=8, color=P["ink2"])
    # tokens
    ax.text(2.7, 5.85, "2  cell tokens", fontsize=11, weight="bold")
    _box(ax, 2.65, 4.45, 2.15, 1.0, "token$_{tj}$ = MLP(x, asinh x,\nregime flags) + W·id$_j$", P["blue"], fs=8.5)
    _box(ax, 2.65, 3.15, 2.15, 1.0, "row attention:\ncells of one row\nsee each other", P["blue"], fs=8.5)
    ax.text(3.72, 2.75, "id$_j$ – random vector, new\nevery pass (no column order)", ha="center",
            fontsize=7.5, color=P["ink2"])
    _arrow(ax, (1.95, 4.55), (2.6, 4.9))
    _arrow(ax, (3.72, 4.42), (3.72, 4.18))
    # latents loop
    ax.add_patch(FancyBboxPatch((5.3, 1.25), 6.0, 4.35, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=P["panel"], ec=P["ink2"], lw=1.0, ls="--"))
    ax.text(5.45, 5.3, f"3  iterate k = 1 … K   (shared weights)", fontsize=11, weight="bold")
    # latent array drawing
    for i in range(8):
        ax.add_patch(Rectangle((8.35 + (i % 4) * 0.2, 3.2 + (i // 4) * 0.2), 0.17, 0.17, fc=P["aqua"],
                               alpha=0.6, ec="white"))
    ax.text(8.75, 3.0, "latent array\n$z \\in \\mathbb{R}^{L\\times d}$", ha="center", va="top", fontsize=8.5)
    _box(ax, 5.55, 3.9, 2.4, 1.0, "cross-attention\nlatents ← all cells\nO(L·T·N)", P["aqua"], fs=8.5)
    _box(ax, 5.55, 2.35, 2.4, 1.0, "latent\nself-attention", P["aqua"], fs=8.5)
    _box(ax, 9.4, 3.9, 1.7, 1.0, "pair queries\nq$_{ij}$ = MLP(c$_i$, c$_j$)\n+ w·Γ$_{k-1}$", P["violet"], fs=8)
    _box(ax, 9.4, 2.35, 1.7, 1.0, "cross-attention\nq$_{ij}$ ← latents", P["violet"], fs=8.5)
    _arrow(ax, (4.82, 3.65), (5.5, 4.3))
    _arrow(ax, (6.75, 3.87), (6.75, 3.39))
    _arrow(ax, (7.97, 2.85), (8.3, 3.25))
    _arrow(ax, (9.25, 3.45), (9.4, 2.9))
    _arrow(ax, (10.25, 3.87), (10.25, 3.39))
    _arrow(ax, (8.75, 3.65), (7.98, 4.4), rad=0.3)
    ax.text(8.15, 4.95, "next k", fontsize=7.5, color=P["ink2"])
    _box(ax, 9.4, 1.45, 1.7, 0.6, "Γ$_k$ = σ(head)", P["violet"], fs=8.5)
    _arrow(ax, (10.25, 2.32), (10.25, 2.08))
    _arrow(ax, (11.12, 1.75), (11.12, 4.4), rad=0.55, color=P["violet"])
    ax.text(11.5, 2.75, "Γ$_{k}$", fontsize=8.5, color=P["violet"])
    # outputs
    ax.text(11.8, 5.85, "4  sequence of graphs", fontsize=11, weight="bold")
    rng = np.random.default_rng(5)
    truth = np.zeros((5, 5))
    for i, j in [(1, 0), (2, 0), (3, 1), (3, 2), (4, 3)]:
        truth[i, j] = 1
    for k in range(3):
        noise = rng.uniform(0, 1, (5, 5)) * (0.55 - 0.18 * k)
        np.fill_diagonal(noise, 0)
        A = np.clip(truth * (0.45 + 0.27 * k) + noise * (noise > 0.3), 0, 1)
        _mini_graph(ax, 12.35 + (k % 2) * 1.7 + (0.85 if k == 2 else 0), 4.6 - (k // 2) * 1.9, 0.55, A, P["violet"])
        ax.text(12.35 + (k % 2) * 1.7 + (0.85 if k == 2 else 0), 3.85 - (k // 2) * 1.9,
                ["Γ$_1$", "Γ$_2$", f"Γ$_K$"][k], ha="center", fontsize=9)
    _box(ax, 11.85, 0.45, 2.9, 0.75, "Lab 3 ILP → DAG Z$_k$ → fit f$_G$(ŵ, x)", P["green"], fs=8.5)
    _arrow(ax, (13.2, 1.9), (13.2, 1.24))
    _arrow(ax, (11.35, 4.9), (11.85, 4.6))
    ax.text(0.4, 0.55, "No hand-made features, no padding of the architecture: a sample is a set of cells.\n"
            "The latent bottleneck compresses the long axis (rows × regimes), every iteration is decoded.",
            fontsize=9, color=P["ink2"], va="center")
    return ax


def loop_scheme(ax: Optional[plt.Axes] = None):
    """First-version loop transformer (scmformer.model)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(15, 4.2))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    P = PALETTE
    _cells(ax, 0.55, 1.6)
    _box(ax, 2.5, 2.45, 2.6, 1.15, "node features (10)\nskew, kurt, R², do-flags …", P["orange"], fs=8.5)
    _box(ax, 2.5, 1.05, 2.6, 1.15, "pair features (13)\ncorr, pcorr, Jeffreys J$_{ij}$,\neffect …", P["orange"], fs=8.5)
    _arrow(ax, (1.95, 2.6), (2.45, 3.0))
    _arrow(ax, (1.95, 2.2), (2.45, 1.6))
    ax.add_patch(FancyBboxPatch((5.6, 0.75), 5.6, 3.1, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=P["panel"], ec=P["ink2"], lw=1.0, ls="--"))
    ax.text(5.75, 3.55, "iterate k = 1 … K  (one block, shared weights)", fontsize=10, weight="bold")
    _box(ax, 5.85, 1.75, 2.4, 1.3, "transformer block\ntokens = columns\nbias = W·e$_{ij}$", P["blue"], fs=8.5)
    _box(ax, 8.6, 1.75, 2.3, 1.3, "edge head → Γ$_k$\nprune pairs with\nmax(Γ, Γᵀ) < τ", P["blue"], fs=8.5)
    _arrow(ax, (5.15, 3.0), (5.8, 2.6))
    _arrow(ax, (5.15, 1.6), (5.8, 2.2))
    _arrow(ax, (8.27, 2.4), (8.55, 2.4))
    _arrow(ax, (9.75, 1.72), (7.05, 1.72), rad=-0.4)
    ax.text(8.4, 0.95, "mask A$_k$ (shrinks)", ha="center", fontsize=8, color=P["ink2"])
    _box(ax, 11.7, 1.75, 2.9, 1.3, "Γ$_1$ … Γ$_K$ → ILP → Z$_k$", P["green"], fs=9)
    _arrow(ax, (10.95, 2.4), (11.65, 2.4))
    ax.text(0.4, 0.3, "Input = 23 hand-designed statistics per column / pair (incl. the Lab 2 criterion); "
            "the raw data are never seen by the network.", fontsize=9, color=P["ink2"])
    return ax


def comparison_scheme(ax: Optional[plt.Axes] = None):
    """Table-like comparison of the two architectures."""
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 3.3))
    ax.axis("off")
    rows = [("input", "23 hand-made statistics", "raw standardised cells"),
            ("tokens", "N columns", "T rows × N columns (≈ 1 000)"),
            ("dimension", "any N (padding only for batching)", "any N, any T, any regimes"),
            ("column order", "no positions (equivariant)", "random ids, new each pass"),
            ("cost / iteration", "O(N²·d)", "O(L·T·N·d) + O(L²·d)"),
            ("sequence of graphs", "pruned attention masks", "decoded latent after each iteration")]
    tab = ax.table(cellText=[r[1:] for r in rows], rowLabels=[r[0] for r in rows],
                   colLabels=["loop transformer (v1)", "Perceiver (v2)"], loc="center", cellLoc="left")
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.5)
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor(PALETTE["grid"])
        if r == 0:
            cell.set_text_props(weight="bold")
    return ax


def families_figure(examples: Dict[str, "object"], ncols: int = 5):
    """One example graph per family: ``examples = {family: Case}``."""
    import networkx as nx

    fams = list(examples)
    nrows = int(np.ceil(len(fams) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 3.3 * nrows))
    for ax, f in zip(np.ravel(axes), fams):
        case = examples[f]
        G = nx.DiGraph()
        G.add_nodes_from(case.variables)
        G.add_edges_from(case.edges)
        try:
            gen = list(nx.topological_generations(G))
            pos = {}
            for y, layer in enumerate(gen):
                for x, v in enumerate(sorted(layer)):
                    pos[v] = ((x - (len(layer) - 1) / 2) * 1.0, -y)
        except nx.NetworkXUnfeasible:
            pos = nx.circular_layout(G)
        roots = set(case.roots)
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color=PALETTE["ink2"], arrowsize=9, width=0.9,
                               node_size=520)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=520, linewidths=1.0, edgecolors=PALETTE["ink"],
                               node_color=[PALETTE["aqua"] if v in roots else "white" for v in G])
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=6.5)
        ax.set_title(f"{f}\n{len(case.variables)} columns, {len(case.edges)} edges", fontsize=9)
        ax.axis("off")
    for ax in np.ravel(axes)[len(fams):]:
        ax.axis("off")
    fig.text(0.5, 0.005, "filled – roots (state variables); white – terms of the equation", ha="center",
             fontsize=9, color=PALETTE["ink2"])
    fig.tight_layout()
    return fig
