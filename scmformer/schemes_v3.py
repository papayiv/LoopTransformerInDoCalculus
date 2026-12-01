"""Detailed schemes of version 3: every function / layer with its formula and tensor shapes.

Notation of shapes: ``B`` – batch, ``N`` – columns (padded: 12, or 20 for wide data),
``L = 64`` – latents, ``d = 64`` – width, ``H = 4`` heads of ``d_h = 16``, ``K = 4`` iterations,
``T`` – rows of a regime.  Pair tensors are indexed ``[i, j]`` = candidate edge ``j → i``.

* :func:`pipeline_scheme` – data → features → network → ILP → fitted SCM (functions of the package);
* :func:`feature_perceiver_scheme` – the Feature Perceiver layer by layer;
* :func:`attention_scheme` – inside one ``Attention`` block (used 4 times in the model);
* :func:`loop_detailed_scheme` – the loop transformer layer by layer (baseline);
* :func:`loss_scheme` – the training objective and where every term comes from.

The exact shapes are checked against a real forward pass by
:func:`scmformer.feature_perceiver.shape_trace` (table in the notebook).
"""
from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .schemes import PALETTE as P

__all__ = ["pipeline_scheme", "feature_perceiver_scheme", "attention_scheme", "loop_detailed_scheme",
           "loss_scheme"]

MONO = dict(family="DejaVu Sans Mono")


def _layer(ax, x, y, w, h, title, body="", shape="", color=P["blue"], frozen=False, fs=8.2):
    """Box: bold title (module / function), body (formula), shape line (input → output)."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=color, ec="none", alpha=0.10))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc="none",
                                ec=color, lw=1.3, ls=(0, (4, 2)) if frozen else "-"))
    top = y + h - 0.13
    ax.text(x + 0.08, top, title + ("   ❄ frozen" if frozen else ""), fontsize=fs + 0.6, weight="bold",
            va="top", color=P["ink"])
    lines = 1
    if body:
        ax.text(x + 0.08, top - 0.27, body, fontsize=fs, va="top", color=P["ink"])
        lines += body.count("\n") + 1
    if shape:
        ax.text(x + 0.08, y + 0.1, shape, fontsize=fs - 0.4, va="bottom", color=color, **MONO)


def _arrow(ax, p, q, color=None, rad=0.0, lw=1.2, text=None, tpos=0.5, toff=(0.05, 0.05), ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=lw, ls=ls,
                                 color=color or P["ink2"], connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text(p[0] + (q[0] - p[0]) * tpos + toff[0], p[1] + (q[1] - p[1]) * tpos + toff[1], text,
                fontsize=7.2, color=color or P["ink2"], **MONO)


def _panel(ax, x, y, w, h, title, color=P["ink2"]):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=P["panel"], ec=color, lw=1.0, ls="--", zorder=0))
    ax.text(x + 0.12, y + h - 0.12, title, fontsize=10, weight="bold", va="top", color=color)


def _canvas(ax, w, h):
    if ax is None:
        _, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return ax


# ----------------------------------------------------------------------------------------------
def pipeline_scheme(ax: Optional[plt.Axes] = None):
    """Whole forecast: functions of the package with their inputs and outputs."""
    ax = _canvas(ax, 18, 7.2)
    y = 4.3
    w, h = 2.75, 2.3
    xs = [0.2, 3.25, 6.3, 9.35, 12.4, 15.45]
    _layer(ax, xs[0], y, w, h, "sample  x_B",
           "regimes: dict[str, DataFrame]\n  'obs'      T₀ × N\n  'do(X_j)'  T_j × N   (0…N)\nvariables: list[str], len N",
           "in: CSV / simulator", P["ink2"])
    _layer(ax, xs[1], y, w, h, "features.node_features",
           "per column i:\nskew, kurt, R², R²(log|x|),\ndo_self, desc_frac, anc_frac,\nfrac_do, n_vars, log n",
           "→ G : N × 10", P["blue"])
    _layer(ax, xs[2], y, w, h, "features.pair_features",
           "per ordered pair (i, j):\ncorr, pcorr, spearman, corr_log,\npcorr_log, corr(z_i,z_j²), corr(z_i²,z_j),\n"
           "J_ij, do_j, J_ji, do_i, [J_ij≥2], effect",
           "→ F : N × N × 13", P["blue"])
    _layer(ax, xs[3], y, w, h, "collection.encode_case",
           "pad to N_max (12 or width),\nmask of real columns,\ntarget Z (training only)",
           "→ node B×N×10, pair B×N×N×13\n  mask B×N (bool)", P["blue"])
    _layer(ax, xs[4], y, w, h, "FeaturePerceiver.predict",
           "K = 4 iterations,\nshared weights, frozen latents\n(scheme below)",
           "→ Γ : K × B × N × N ∈ (0,1)\n  masks A : (K+1) × B × N × N", P["violet"])
    _layer(ax, xs[5], y, w, h, "graphs.ilp_graph  (lab 3)",
           "cost(i, S) = Σ_{j∈S} [−logit Γ_ij + λ]\nGOBNILP ILP, acyclicity cuts,\n≤ max_parents per child",
           "Γ_k : N × N → Z_k : DAG\n(edge set {(parent, child)})", P["green"])
    for a, b in zip(xs[:-1], xs[1:]):
        _arrow(ax, (a + w, y + h / 2), (b, y + h / 2))
    # second row
    y2 = 0.7
    _layer(ax, 9.35, y2, 2.75, 2.5, "fitting.fit_sequence",
           "for every Z_k and child i:\nsparse regression of x_i on a\npolynomial library of Pa(i),\nterms kept if ΔR² ≥ 0.003",
           "Z_1…Z_K, obs → f_G(ŵ_k, x)", P["orange"])
    _layer(ax, 12.4, y2, 2.75, 2.5, "graphs.metrics",
           "vs. the true graph (collection):\nSHD, precision, recall, F1,\nskeleton F1",
           "Z_k, Z_true → dict[str, float]", P["green"])
    _layer(ax, 15.45, y2, 2.35, 2.5, "realdata.compare_\nwith_prior",
           "\nno true graph (CarDekho):\ncompare with common-sense\ndependencies, Γ both ways",
           "Z, Γ → DataFrame", P["red"])
    _arrow(ax, (16.8, y), (13.8, y2 + 2.5), rad=0.0)
    _arrow(ax, (16.8, y), (10.7, y2 + 2.5), rad=0.0)
    _arrow(ax, (16.8, y), (16.6, y2 + 2.5), rad=0.0)
    _layer(ax, 0.2, y2, 8.6, 2.5, "training  (train.train,  collection of ≈ 13 400 samples)",
           "batches of 32 models × 2 views (same columns, different do-sets and rows)\n"
           "loss = Σ_k w_k [BCE(Γ_k, Z) + λ_s·mean Γ_k + λ_u·mean(Γ_kᵃ − Γ_kᵇ)²] + λ_d·h(Γ_K)\n"
           "AdamW on the trainable parameters only (frozen latents excluded), OneCycle LR,\n"
           "batches of 12-column and 20-column pools are mixed but never padded together",
           "node, pair, mask, Z, group → scalar loss", P["ink2"])
    _arrow(ax, (7.6, y2 + 2.52), (12.9, y - 0.02), rad=0.0, text="trained weights", tpos=0.45, toff=(-0.4, 0.12))
    return ax


# ----------------------------------------------------------------------------------------------
def feature_perceiver_scheme(ax: Optional[plt.Axes] = None):
    """The Feature Perceiver (scmformer.feature_perceiver) layer by layer, with shapes."""
    ax = _canvas(ax, 19, 12.4)
    # ---------- inputs
    _panel(ax, 0.1, 6.5, 3.3, 5.75, "inputs")
    _layer(ax, 0.25, 9.6, 3.0, 2.15, "node  g",
           "10 features of every column\n(skew … log n)", "B × N × 10", P["ink2"])
    _layer(ax, 0.25, 7.55, 3.0, 1.85, "pair  f",
           "13 features of every pair\nf[i, j] for edge j → i", "B × N × N × 13", P["ink2"])
    _layer(ax, 0.25, 6.65, 3.0, 0.75, "mask", "", "B × N   bool", P["ink2"], fs=7.8)
    # ---------- embeddings
    _panel(ax, 3.6, 4.9, 4.6, 7.35, "embeddings  (computed once)")
    _layer(ax, 3.75, 10.25, 4.3, 1.5, "node_in  MLP",
           "Linear(10→64) → GELU → Linear(64→64)", "B×N×10 → h : B×N×64", P["blue"])
    _layer(ax, 3.75, 8.35, 4.3, 1.7, "pair_in  MLP",
           "cat(f_ij, f_ji): 13+13 = 26\nLinear(26→64) → GELU → Linear(64→64)", "B×N×N×26 → e : B×N×N×64",
           P["blue"])
    _layer(ax, 3.75, 6.6, 4.3, 1.55, "pair base",
           "b_ij = e_ij + U_c h_i + U_p h_j\nU_c, U_p : Linear(64→64, no bias)", "→ b : B×N×N×64", P["blue"])
    _layer(ax, 3.75, 5.05, 4.3, 1.35, "pair_q  MLP  (query content)",
           "Linear(192→64) → GELU → Linear(64→64)", "cat(h_i,h_j,e_ij) → q0 : B×N×N×64", P["violet"])
    _arrow(ax, (3.25, 10.7), (3.75, 11.0))
    _arrow(ax, (3.25, 8.5), (3.75, 9.2))
    _arrow(ax, (5.9, 10.25), (5.9, 10.05), lw=0.9)
    # ---------- loop: left column – tokens / queries / head, right column – attention blocks
    _panel(ax, 8.4, 0.2, 7.6, 12.05, "loop  k = 1 … K = 4   (one set of weights)", P["aqua"])
    L, R, wl, wr = 8.6, 12.3, 3.45, 3.55
    _layer(ax, L, 10.45, wl, 1.35, "start", "Γ_0 = 0,  A_0 = complete graph\nz = z₀ (latent0)", "", P["ink2"])
    _layer(ax, R, 10.45, wr, 1.35, "latent0", "learned array, from v2\nperceiver_pool_L64_K4.pt",
           "z₀ : L×d = 64×64 → B×64×64", P["aqua"], frozen=True)
    _layer(ax, L, 8.65, wl, 1.55, "node tokens  (k = 1)",
           "cat(null, h)   null – learned key", "B×(1+N)×64, kmask B×(1+N)", P["blue"])
    _layer(ax, R, 8.65, wr, 1.55, "read_node  Attention",
           "z ← z + CA(z | node tokens)\n+ FF(64→256→64)", "B×64×64 → B×64×64", P["aqua"])
    _layer(ax, L, 6.85, wl, 1.55, "pair tokens  (k ≥ 2)",
           "p_ij = b_ij + gamma_tok(Γ_ij, Γ_ji)\nonly pairs inside A_{k−1}",
           "B × (1+N²) × 64", P["blue"])
    _layer(ax, R, 6.85, wr, 1.55, "read_pair  Attention",
           "z ← z + CA(z | pair tokens)\n+ FF(64→256→64)", "B×64×64 → B×64×64", P["aqua"])
    _layer(ax, L, 5.05, wl, 1.55, "queries",
           "q_ij = q0_ij + prev(Γ_ij, Γ_ji)", "B × N² × 64", P["violet"])
    _layer(ax, R, 5.05, wr, 1.55, "process[0]  Attention",
           "z ← z + SA(z) + FF\nself-attention of latents", "B×64×64 → B×64×64", P["aqua"], frozen=True)
    _layer(ax, L, 3.2, wl, 1.6, "head  MLP",
           "Linear(64→64) → GELU → Linear(64→1)\ndiag & padding → −9", "B×N²×64 → logit_k : B×N×N", P["violet"])
    _layer(ax, R, 3.2, wr, 1.6, "decode  Attention",
           "q ← q + CA(q | z)  (Perceiver IO)\n+ FF(64→256→64)", "B×N²×64, B×64×64 → B×N²×64", P["violet"])
    _layer(ax, L, 0.45, 7.25, 2.45, "Γ_k = σ(logit_k)   and the skeleton mask",
           "A_k = A_{k−1} ∧ [max(Γ_k, Γ_kᵀ) ≥ τ = 0.1]\n"
           "Γ_k → next queries and pair tokens (detached); pairs outside A_k leave the pair tokens\n"
           "schedule 'node_then_pair' (default):  k = 1 reads node tokens,  k ≥ 2 reads pair tokens\n"
           "schedule 'both':  every k reads node tokens, then pair tokens\n"
           "small aux. MLPs: gamma_tok, prev = Lin(2→64) → GELU → Lin(64→64)",
           "Γ_k : B×N×N,   A_k : B×N×N bool", P["violet"])
    # vertical flow of z on the right
    for y0, y1 in [(10.45, 10.22), (8.65, 8.42), (6.85, 6.62)]:
        _arrow(ax, (R + wr / 2, y0), (R + wr / 2, y1))
    _arrow(ax, (R + wr / 2, 5.05), (R + wr / 2, 4.82), text="z", toff=(0.1, -0.05))
    # tokens → attention (horizontal)
    _arrow(ax, (L + wl, 9.4), (R, 9.4), text="k=1", tpos=0.25, toff=(0, 0.07))
    _arrow(ax, (L + wl, 7.6), (R, 7.6), text="k≥2", tpos=0.25, toff=(0, 0.07))
    _arrow(ax, (L + wl, 5.5), (R, 4.3), text="q", tpos=0.35, toff=(0.05, 0.05))
    _arrow(ax, (R, 3.75), (L + wl, 3.75))
    _arrow(ax, (L + 1.7, 3.2), (L + 1.7, 2.92))
    # feedback
    _arrow(ax, (R + wr, 5.6), (R + wr, 9.2), rad=0.1, color=P["aqua"])
    ax.text(R + wr - 0.05, 7.4, "z → k+1", rotation=90, fontsize=7.2, color=P["aqua"], ha="right", **MONO)
    _arrow(ax, (L, 1.3), (L, 7.0), rad=-0.13, color=P["violet"], ls="--")
    _arrow(ax, (L, 1.5), (L, 5.3), rad=-0.13, color=P["violet"], ls="--")
    ax.text(L + 0.06, 2.95, "Γ_k → k+1", fontsize=7.2, color=P["violet"], **MONO)
    # embeddings → loop
    _arrow(ax, (8.05, 10.6), (L, 9.6), text="h", tpos=0.45, toff=(0, 0.1))
    _arrow(ax, (8.05, 7.3), (L, 7.3), text="b", tpos=0.4, toff=(0, 0.07))
    _arrow(ax, (8.05, 5.6), (L, 5.6), text="q0", tpos=0.35, toff=(0, 0.07))
    # ---------- outputs
    _panel(ax, 16.2, 3.0, 2.7, 9.25, "outputs")
    _layer(ax, 16.35, 6.4, 2.4, 2.5, "Γ_1 … Γ_K", "edge probabilities,\none graph per\niteration",
           "K × B × N × N", P["violet"])
    _layer(ax, 16.35, 3.3, 2.4, 2.8, "A_0 … A_K", "skeleton masks\n(what the latents\nmay still read)",
           "(K+1) × B × N × N", P["violet"])
    _layer(ax, 16.35, 9.2, 2.4, 2.55, "parameters", "trainable  198 785\nfrozen      54 208\n(latent0 4 096 +\n"
           "process 50 112)", "", P["ink2"])
    _arrow(ax, (15.85, 1.7), (17.55, 3.2), rad=0.2, color=P["violet"])
    ax.text(16.35, 2.55, "Γ_k, A_k of every k", fontsize=7.5, color=P["violet"])
    # legend / notation
    ax.text(0.15, 4.4, "Notation\nB – batch, N – columns (12; 20 for wide data)\nL = 64 latents, d = 64, H = 4 heads × 16\n"
            "CA – cross-attention, SA – self-attention\nFF – LN → Linear(64→256) → GELU → Linear(256→64)\n"
            "dashed box ❄ – weights loaded from the v2\nPerceiver and not trained\n\n"
            "No positional embedding: a column is\nidentified by its own features h_i,\na pair by e_ij – "
            "the model is exactly\npermutation-equivariant.",
            fontsize=8.3, va="top", color=P["ink"])
    return ax


# ----------------------------------------------------------------------------------------------
def attention_scheme(ax: Optional[plt.Axes] = None):
    """``perceiver.Attention``: pre-LN (cross-)attention + feed-forward, with shapes."""
    ax = _canvas(ax, 18, 3.4)
    y, h = 1.0, 1.65
    boxes = [
        ("queries x", "latents z or pair queries q", "B × Lq × 64", P["ink2"]),
        ("Q = W_q LN_q(x)", "Linear(64→64), split heads", "B × 4 × Lq × 16", P["aqua"]),
        ("K, V = W_kv LN_k(y)", "Linear(64→128) → 2 × …\ny – keys (tokens / latents)", "B × 4 × Lk × 16 (each)",
         P["aqua"]),
        ("softmax(QKᵀ/√16)", "key mask: −∞ where kmask\nis False (padding, pruned)", "B × 4 × Lq × Lk", P["aqua"]),
        ("x + W_o (A V)", "merge heads,\nLinear(64→64), residual", "B × Lq × 64", P["aqua"]),
        ("x + FF(x)", "LN → Linear(64→256)\n→ GELU → Linear(256→64)", "B × Lq × 64", P["aqua"]),
    ]
    w = 2.7
    for k, (t, b, s, c) in enumerate(boxes):
        x = 0.2 + k * 2.95
        _layer(ax, x, y, w, h, t, b, s, c)
        if k:
            _arrow(ax, (x - 0.25, y + h / 2), (x, y + h / 2))
    ax.text(0.2, 0.55, "Used as: read_node (Lq = L = 64, Lk = 1+N),  read_pair (Lq = 64, Lk = 1+N²),  "
            "process (self-attention, y = x, Lk = 64),  decode (Lq = N², Lk = 64).   50 112 parameters each.",
            fontsize=9, color=P["ink"])
    ax.text(0.2, 3.15, "Attention block (scmformer.perceiver.Attention)", fontsize=11, weight="bold")
    return ax


# ----------------------------------------------------------------------------------------------
def loop_detailed_scheme(ax: Optional[plt.Axes] = None):
    """The loop transformer (scmformer.model.LoopTransformer) layer by layer."""
    ax = _canvas(ax, 18, 4.6)
    y, h, w = 2.1, 1.85, 2.75
    row = [
        ("node_in  MLP", "Linear(10→64)→GELU\n→Linear(64→64)", "B×N×10 → h0 : B×N×64", P["blue"]),
        ("pair_in  MLP", "cat(f_ij, f_ji) = 26\nLinear(26→64)→GELU\n→Linear(64→64)", "B×N×N×26 → e : B×N×N×64",
         P["blue"]),
        ("bias  Linear(64→4)", "one attention bias\nper head and pair", "e → B×4×N×N", P["blue"]),
        ("Block  (shared, × K)", "h ← h + MHA(LN(h + h0); bias,\n    mask A_{k−1})\nh ← h + FF(LN(h))",
         "B×N×64 → B×N×64", P["aqua"]),
        ("edge  MLP", "cat(h_i, h_j, h_i∘h_j, e_ij)\nLinear(256→64)→GELU\n→Linear(64→1)",
         "B×N×N×256 → logit_k : B×N×N", P["violet"]),
        ("Γ_k, A_k", "Γ_k = σ(logit_k)\nA_k = A_{k−1} ∧\n[max(Γ_k,Γ_kᵀ) ≥ 0.1]", "B×N×N", P["violet"]),
    ]
    for k, (t, b, s, c) in enumerate(row):
        x = 0.2 + k * 2.95
        _layer(ax, x, y, w, h, t, b, s, c)
        if k:
            _arrow(ax, (x - 0.25, y + h / 2), (x, y + h / 2))
    _arrow(ax, (16.1, y), (9.6, y), rad=-0.12, color=P["aqua"], text="A_k (attention mask) → next k", tpos=0.5,
           toff=(-1.2, -0.62))
    ax.text(0.2, 4.35, "Loop transformer (baseline, v1/v2): tokens = columns, pairs enter only as an attention bias",
            fontsize=11, weight="bold")
    ax.text(0.2, 1.0, "Same inputs as the Feature Perceiver (10 + 13 features).  The difference: here the N column tokens "
            "attend to each other (cost N²·d per layer)\nand pair information enters only through a scalar bias per head; "
            "in the Feature Perceiver pairs are full tokens read by a fixed-size\nlatent array (cost L·N²·d), and "
            "every pair has its own decoded query.   77 637 trainable parameters.",
            fontsize=9, color=P["ink"], va="top")
    return ax


# ----------------------------------------------------------------------------------------------
def loss_scheme(ax: Optional[plt.Axes] = None):
    """Training objective (scmformer.train.loss_terms) with shapes."""
    ax = _canvas(ax, 18, 3.0)
    y, h, w = 0.2, 2.0, 3.3
    items = [
        ("BCE(Γ_k, Z)", "binary cross-entropy over real\noff-diagonal pairs,\npos_weight = 4 (sparse graphs)",
         "B×N×N → scalar", P["blue"]),
        ("complexity  λ_s = 0.05", "mean Γ_k over real pairs\n(expected number of edges)", "B×N×N → scalar",
         P["orange"]),
        ("stability  λ_u = 0.5", "mean (Γ_kᵃ − Γ_kᵇ)² over the two\nviews of one model: the graph\nmust not depend "
         "on do-set", "pairs of views → scalar", P["aqua"]),
        ("acyclicity  λ_d = 0.01", "h(Γ_K) = tr exp(Γ_K∘Γ_K) − N\n(NOTEARS), last iteration only", "B×N×N → scalar",
         P["violet"]),
        ("total", "Σ_k w_k [BCE + λ_s·compl + λ_u·stab]\n+ λ_d·h,   w_k = k / Σk\n(later iterations weigh more)",
         "→ backward on trainable\n   parameters", P["ink2"]),
    ]
    for k, (t, b, s, c) in enumerate(items):
        x = 0.2 + k * 3.55
        _layer(ax, x, y, w, h, t, b, s, c)
        if 0 < k < 4:
            ax.text(x - 0.13, y + h / 2, "+", fontsize=16, ha="center", va="center")
    ax.text(14.27, y + h / 2, "=", fontsize=16, ha="center", va="center")
    ax.text(0.2, 2.75, "Training objective (scmformer.train.loss_terms) – the same for every model", fontsize=11,
            weight="bold")
    return ax
