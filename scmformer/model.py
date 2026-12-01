"""Loop transformer ``f_ai : x_B ↦ (Γ_1, …, Γ_K)`` (PyTorch).

Tokens are the columns of the sample.  One transformer block with **shared
weights** is applied ``K`` times (a looped / weight-tied transformer – Dehghani
et al. 2019 "Universal Transformers"; Giannou et al. 2023 "Looped
transformers as programmable computers"), so the number of parameters does
not grow with the number of refinement steps.

    h_0 = MLP(node features)                  e_ij = MLP(pair features [i,j] ⊕ [j,i])
    for k = 1..K:
        h_k   = Block(h_{k−1} + h_0;  bias = W_b e,  allowed = A_{k−1})
        Γ_k   = σ(EdgeHead(h_i, h_j, e_ij))          (0 where the pair was pruned)
        A_k   = A_{k−1} ∧ [max(Γ_k, Γ_kᵀ) ≥ τ]        (weak pairs leave the attention mask)

``A_0`` is the complete graph over the real columns.  The masks only shrink,
so ``Γ_1, …, Γ_K`` is a sequence of graphs from the full one to the final
one – the visualisation required by the assignment.  The model is
permutation-equivariant: no positional encoding, all pair information enters
through ``e_ij``.  Padding columns attend only to themselves.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import torch
from torch import nn

__all__ = ["LoopConfig", "LoopTransformer"]

PRUNED_LOGIT = -9.0          # Γ ≈ 1e-4 for pairs removed from the mask


@dataclass
class LoopConfig:
    node_dim: int = 10
    pair_dim: int = 13
    d: int = 64
    heads: int = 4
    loops: int = 4
    tau: float = 0.1          # pruning threshold of the skeleton
    dropout: float = 0.0
    kind: str = "loop"


def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class Block(nn.Module):
    """Pre-LayerNorm transformer layer whose attention logits get a per-head pair bias."""

    def __init__(self, d: int, heads: int, dropout: float = 0.0):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, bias: torch.Tensor, allowed: torch.Tensor):
        """``x (B, N, d)``, ``bias (B, H, N, N)``, ``allowed (B, N, N)`` bool → ``(x, attention)``."""
        B, N, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        logits = q @ k.transpose(-1, -2) / math.sqrt(self.dh) + bias          # (B, H, N, N)
        logits = logits.masked_fill(~allowed[:, None], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        y = (self.drop(att) @ v).transpose(1, 2).reshape(B, N, d)
        x = x + self.out(y)
        x = x + self.drop(self.ff(self.ln2(x)))
        return x, att


class LoopTransformer(nn.Module):
    def __init__(self, cfg: LoopConfig = LoopConfig()):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.node_in = _mlp(cfg.node_dim, d, d)
        self.pair_in = _mlp(2 * cfg.pair_dim, d, d)
        self.bias = nn.Linear(d, cfg.heads)
        self.block = Block(d, cfg.heads, cfg.dropout)          # the one shared block
        self.ln = nn.LayerNorm(d)
        self.edge = _mlp(4 * d, d, 1)

    def config(self) -> Dict:
        return asdict(self.cfg)

    def edge_logits(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """``logits[b, i, j]`` of the edge ``j → i``."""
        B, N, d = h.shape
        h = self.ln(h)
        hi = h[:, :, None, :].expand(B, N, N, d)       # child
        hj = h[:, None, :, :].expand(B, N, N, d)       # parent
        return self.edge(torch.cat([hi, hj, hi * hj, e], dim=-1)).squeeze(-1)

    def forward(self, node: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor,
                loops: int | None = None) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """``node (B, N, G)``, ``pair (B, N, N, F)``, ``mask (B, N)`` bool.

        Returns ``logits`` – list of ``K`` tensors ``(B, N, N)`` (pruned pairs,
        the diagonal and padding get ``PRUNED_LOGIT``) and ``masks`` – list of
        ``K + 1`` attention masks ``A_0, …, A_K``.
        """
        K = loops or self.cfg.loops
        B, N = mask.shape
        eye = torch.eye(N, dtype=torch.bool, device=mask.device)[None]
        real = mask[:, :, None] & mask[:, None, :]
        allowed = real | eye                                   # A_0: complete graph (+ self)
        candidate = real & ~eye                                # pairs that may carry an edge
        e = self.pair_in(torch.cat([pair, pair.transpose(1, 2)], dim=-1))
        bias = self.bias(e).permute(0, 3, 1, 2)                # (B, H, N, N)
        h0 = self.node_in(node)
        h = h0
        out_logits, masks = [], [allowed]
        for _ in range(K):
            h, _ = self.block(h + h0, bias, allowed)
            lg = self.edge_logits(h, e)
            keep = candidate & allowed                         # still in the mask A_{k−1}
            lg = torch.where(keep, lg, torch.full_like(lg, PRUNED_LOGIT))
            out_logits.append(lg)
            with torch.no_grad():
                g = torch.sigmoid(lg)
                skel = torch.maximum(g, g.transpose(1, 2)) >= self.cfg.tau
                allowed = allowed & (skel | eye)
            masks.append(allowed)
        return out_logits, masks

    def run(self, b: Dict[str, torch.Tensor], loops: int | None = None, **_):
        """Batch-dict interface shared with :class:`scmformer.perceiver.PerceiverSCM`."""
        return self(b["node"], b["pair"], b["mask"], loops)

    def predict_batch(self, b: Dict, loops: int | None = None, **_):
        return self.predict(b["node"], b["pair"], b["mask"], loops)

    @torch.no_grad()
    def predict(self, node, pair, mask, loops: int | None = None):
        """NumPy in, NumPy out: ``Γ (K, B, N, N)`` and masks ``(K + 1, B, N, N)``."""
        self.eval()
        t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt)
        logits, masks = self(t(node), t(pair), t(mask, torch.bool), loops)
        G = torch.stack([torch.sigmoid(l) for l in logits]).numpy()
        diag = torch.eye(G.shape[-1]).numpy().astype(bool)
        G[..., diag] = 0.0
        return G, torch.stack(masks).numpy()
