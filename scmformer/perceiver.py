"""Perceiver for causal structure: raw cells → latent array → graph, iteratively.

Follows Jaegle et al. 2021, "Perceiver: General Perception with Iterative
Attention" (ICML), with the output side of Perceiver IO (Jaegle et al. 2022):

    cells x[t, j]  (row t of some regime, column j)
        token_tj = MLP(x, asinh x, regime flags) + W · id_j          id_j – random column identity
        token_tj ← RowAttention(tokens of row t)                      cells of one row see each other
    latents z ∈ R^{L×d} (learned)
    for k = 1..K   (weights shared across iterations, as the repeated blocks of the Perceiver)
        z ← z + CrossAttention(z → all cells)                         cost O(L · T · N), not O((TN)²)
        z ← LatentSelfAttention(z)
        q_ij = MLP(c_i ⊕ c_j ⊕ c_i∘c_j) + w · logit_{k−1}(i, j)       one query per ordered pair
        Γ_k(i, j) = σ(Head(CrossAttention(q_ij → z)))                 Perceiver IO decoder

Why this fits the task
----------------------
* **No input format.** A sample of any number of columns, rows and regimes is
  just a set of cell tokens: no padding of the architecture, no hand-made
  statistics.  The column identity ``id_j`` is a random Gaussian vector drawn
  anew for every forward pass, so the model cannot memorise column positions
  and stays permutation-equivariant in distribution (at test time several
  draws can be averaged).
* **The bottleneck is on the long axis.** A sample has ≤ 12 columns but
  hundreds of rows in up to 13 regimes; the latent array compresses the rows.
* **Sequence of graphs.** Every iteration refines the latents and is decoded,
  so ``Γ_1, …, Γ_K`` is the sequence required by the assignment.

``hybrid=True`` adds the hand-made node/pair features of
:mod:`scmformer.features` to the column and pair queries (an ablation: how
much the raw-data model loses without the lab-2 criterion).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as Fn
from torch import nn

from .model import PRUNED_LOGIT

__all__ = ["PerceiverConfig", "PerceiverSCM", "row_index"]


@dataclass
class PerceiverConfig:
    d: int = 64
    d_cell: int = 32            # width of the cell tokens (the input side is the expensive one)
    heads: int = 4
    latents: int = 64           # L – size of the latent array
    loops: int = 4              # K – iterations (cross-attend + latent block + decode)
    latent_layers: int = 1      # self-attention blocks per iteration
    r_obs: int = 32             # observational rows used per sample (≤ collection.R_OBS)
    r_do: int = 6               # rows per do-regime (≤ collection.R_DO)
    id_dim: int = 32
    hybrid: bool = False
    pair_pool: bool = False     # learned do-vs-obs mean embedding of every pair (trainable analogue of the lab-2 criterion)
    node_dim: int = 10
    pair_dim: int = 13
    tau: float = 0.1            # skeleton threshold for the visualised masks
    dropout: float = 0.0
    kind: str = "perceiver"


def row_index(r_obs: int, r_do: int, n_max: int = 12, store_obs: int = 64, store_do: int = 24) -> np.ndarray:
    """Rows of the stored cells used by the model: the first ``r_obs`` observational
    rows and the first ``r_do`` rows of every do-block."""
    idx = list(range(min(r_obs, store_obs)))
    for b in range(n_max):
        s = store_obs + b * store_do
        idx += list(range(s, s + min(r_do, store_do)))
    return np.asarray(idx)


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class Attention(nn.Module):
    """Pre-LN (cross-)attention + feed-forward; ``kmask (B, Lk)`` – True where a key may be used."""

    def __init__(self, d: int, heads: int, dropout: float = 0.0, ff: bool = True, dk: Optional[int] = None):
        super().__init__()
        dk = dk or d                      # width of the keys/values input (cells are narrower)
        self.h, self.dh = heads, d // heads
        self.lq, self.lk = nn.LayerNorm(d), nn.LayerNorm(dk)
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(dk, 2 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)) if ff else None
        self.drop = dropout

    def keys(self, y):
        """Keys and values of ``y`` – computed once when the same inputs are attended repeatedly."""
        B, Lk, _ = y.shape
        return tuple(self.kv(self.lk(y)).view(B, Lk, 2, self.h, self.dh).permute(2, 0, 3, 1, 4))

    def forward(self, x, y=None, kmask=None, return_att: bool = False, kv=None):
        B, Lq, d = x.shape
        q = self.q(self.lq(x)).view(B, Lq, self.h, self.dh).transpose(1, 2)
        k, v = kv if kv is not None else self.keys(x if y is None else y)
        m = None if kmask is None else kmask[:, None, None, :]
        if return_att:
            lg = q @ k.transpose(-1, -2) / self.dh ** 0.5
            if m is not None:
                lg = lg.masked_fill(~m, float("-inf"))
            att = torch.softmax(lg, -1)
            out = att @ v
        else:
            att = None
            out = Fn.scaled_dot_product_attention(q, k, v, attn_mask=m,
                                                  dropout_p=self.drop if self.training else 0.0)
        x = x + self.o(out.transpose(1, 2).reshape(B, Lq, d))
        if self.ff is not None:
            x = x + self.ff(x)
        return (x, att) if return_att else x


class PerceiverSCM(nn.Module):
    def __init__(self, cfg: PerceiverConfig = PerceiverConfig()):
        super().__init__()
        self.cfg = cfg
        d, dc = cfg.d, cfg.d_cell
        self.cell_in = _mlp(5, dc, dc)
        self.id_cell = nn.Linear(cfg.id_dim, dc, bias=False)
        self.id_in = nn.Linear(cfg.id_dim, d, bias=False)
        self.row = Attention(dc, max(1, cfg.heads // 2), cfg.dropout, ff=False)
        self.pool = nn.Linear(dc, d)
        self.latent0 = nn.Parameter(torch.randn(cfg.latents, d) * 0.02)
        self.encode = Attention(d, cfg.heads, cfg.dropout, dk=dc)                # latents ← cells
        self.process = nn.ModuleList([Attention(d, cfg.heads, cfg.dropout) for _ in range(cfg.latent_layers)])
        self.col_q = _mlp(2 * d, d, d)
        self.pair_q = _mlp(3 * d, d, d)
        self.prev = nn.Linear(1, d)
        self.decode = Attention(d, cfg.heads, cfg.dropout)                       # pair queries ← latents
        self.head = _mlp(d, d, 1)
        if cfg.hybrid:
            self.node_in = _mlp(cfg.node_dim, d, d)
            self.pair_in = _mlp(2 * cfg.pair_dim, d, d)
        if cfg.pair_pool:
            self.pool_in = _mlp(2 * dc + 2, d, d)
        self._rows = torch.as_tensor(row_index(cfg.r_obs, cfg.r_do))
        self._last_att: Optional[List[torch.Tensor]] = None

    def config(self) -> Dict:
        return asdict(self.cfg)

    # ------------------------------------------------------------------
    def column_ids(self, B: int, N: int, device, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        ids = torch.randn(B, N, self.cfg.id_dim, generator=generator, device=device)
        return ids / ids.norm(dim=-1, keepdim=True)

    def tokens(self, cells, regime, mask, ids):
        """Cell tokens ``(B, T, N, d)`` after the row attention and the validity mask ``(B, T, N)``."""
        B, T, N = cells.shape
        x = cells.float()
        j = torch.arange(N, device=x.device)
        is_obs = (regime == 0)[..., None].expand(B, T, N)
        is_tgt = regime[..., None] == (j + 1)
        is_do = (regime > 0)[..., None] & ~is_tgt
        feat = torch.stack([x, torch.asinh(x), is_obs.float(), is_tgt.float(), is_do.float()], -1)
        tok = self.cell_in(feat) + self.id_cell(ids)[:, None]
        valid = (regime >= 0)[..., None] & mask[:, None, :]
        rowmask = mask[:, None, :].expand(B, T, N).reshape(B * T, N)
        tok = self.row(tok.reshape(B * T, N, -1), kmask=rowmask).reshape(B, T, N, -1)
        return tok, valid

    def do_embedding(self, tok, regime, valid):
        """``D[b, i, j] = [μ_i(do X_j) − μ_i(obs), μ_j(do X_i) − μ_j(obs), has do(X_j), has do(X_i)]``,
        ``μ_i(r)`` – mean token of column ``i`` over the rows of regime ``r`` (learned features, no statistics)."""
        B, T, N, dc = tok.shape
        R = Fn.one_hot((regime + 1).clamp(min=0), N + 2)[..., 1:].float()      # (B, T, N+1): obs, do(X_1..N)
        R = R * (regime >= 0)[..., None]
        cnt = R.sum(1)                                                         # (B, N+1)
        mu = torch.einsum("btr,btnd->brnd", R, tok) / cnt.clamp(min=1.0)[..., None, None]
        has = (cnt[:, 1:] > 0).float()                                         # (B, N): do(X_j) present
        diff = (mu[:, 1:] - mu[:, :1]) * has[..., None, None]                  # (B, j, i, dc)
        dij = diff.permute(0, 2, 1, 3)                                         # (B, i, j, dc): effect of do(X_j) on i
        hj = has[:, None, :, None].expand(B, N, N, 1)
        hi = has[:, :, None, None].expand(B, N, N, 1)
        return torch.cat([dij, dij.transpose(1, 2), hj, hi], -1)

    def forward(self, cells, regime, mask, node=None, pair=None, loops: Optional[int] = None,
                generator: Optional[torch.Generator] = None, record: bool = False):
        """``cells (B, T, N)``, ``regime (B, T)``, ``mask (B, N)`` → ``(logits[K], masks[K+1])``."""
        K = loops or self.cfg.loops
        if cells.shape[1] == 64 + 12 * 24 and len(self._rows) < cells.shape[1]:
            cells, regime = cells[:, self._rows], regime[:, self._rows]
        B, T, N = cells.shape
        ids = self.column_ids(B, N, cells.device, generator)
        tok, valid = self.tokens(cells, regime, mask, ids)
        d = self.cfg.d
        flat, fmask = tok.reshape(B, T * N, -1), valid.reshape(B, T * N)
        w = valid.float()[..., None]
        pooled = self.pool((tok * w).sum(1) / w.sum(1).clamp(min=1.0))          # (B, N, d)
        c = self.col_q(torch.cat([self.id_in(ids), pooled], -1))
        if self.cfg.hybrid:
            c = c + self.node_in(node)
        ci = c[:, :, None, :].expand(B, N, N, d)                                 # child i
        cj = c[:, None, :, :].expand(B, N, N, d)                                 # parent j
        q0 = self.pair_q(torch.cat([ci, cj, ci * cj], -1))
        if self.cfg.hybrid:
            q0 = q0 + self.pair_in(torch.cat([pair, pair.transpose(1, 2)], -1))
        if self.cfg.pair_pool:
            q0 = q0 + self.pool_in(self.do_embedding(tok, regime, valid))
        eye = torch.eye(N, dtype=torch.bool, device=cells.device)[None]
        real = mask[:, :, None] & mask[:, None, :]
        candidate = real & ~eye
        z = self.latent0[None].expand(B, -1, -1)
        prev = torch.zeros(B, N, N, device=cells.device)
        logits, masks, atts = [], [real | eye], []
        allowed = real | eye
        kv = self.encode.keys(flat)                       # the cells do not change between iterations
        for _ in range(K):
            if record:
                z, att = self.encode(z, kmask=fmask, return_att=True, kv=kv)
                atts.append(att.detach())
            else:
                z = self.encode(z, kmask=fmask, kv=kv)
            for blk in self.process:
                z = blk(z)
            q = (q0 + self.prev(prev[..., None])).reshape(B, N * N, d)
            h = self.decode(q, z)
            lg = self.head(h).reshape(B, N, N)
            lg = torch.where(candidate, lg, torch.full_like(lg, PRUNED_LOGIT))
            logits.append(lg)
            prev = torch.tanh(lg.detach() / 4.0)
            with torch.no_grad():
                g = torch.sigmoid(lg)
                allowed = allowed & ((torch.maximum(g, g.transpose(1, 2)) >= self.cfg.tau) | eye)
            masks.append(allowed)
        self._last_att = atts if record else None
        return logits, masks

    def run(self, b: Dict[str, torch.Tensor], **kw):
        return self(b["cells"], b["regime"], b["mask"], b.get("node"), b.get("pair"), **kw)

    @torch.no_grad()
    def predict_batch(self, b: Dict[str, np.ndarray], loops: Optional[int] = None, draws: int = 1, seed: int = 0):
        """NumPy in, NumPy out: ``Γ (K, B, N, N)`` (averaged over ``draws`` column-id draws) and masks."""
        self.eval()
        t = _to_torch(b)
        gen = torch.Generator().manual_seed(seed)
        G = None
        for _ in range(draws):
            logits, masks = self.run(t, loops=loops, generator=gen)
            g = torch.stack([torch.sigmoid(l) for l in logits])
            G = g if G is None else G + g
        G = (G / draws).numpy()
        diag = np.eye(G.shape[-1], dtype=bool)
        G[..., diag] = 0.0
        return G, torch.stack(masks).numpy()


def _to_torch(b: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in b.items():
        if v is None:
            continue
        if k in ("mask",):
            out[k] = torch.as_tensor(np.asarray(v), dtype=torch.bool)
        elif k == "regime":
            out[k] = torch.as_tensor(np.asarray(v).astype(np.int64))
        else:
            out[k] = torch.as_tensor(np.asarray(v, dtype=np.float32))
    return out
