"""Feature Perceiver (version 3): the Perceiver latent array fed with the 10 + 13 features.

Version 2 fed the Perceiver with raw cells (≈ 1000 tokens per sample, random
column identities) – slow to train and weak (F1 0.46–0.57 vs 0.85 of the loop
transformer).  Here the inputs are the same compact statistics as in the loop
transformer, and the Perceiver only decides *how to combine* them:

    node tokens   h_i  = MLP_node(g_i)                              (B, N, 10)       → (B, N, d)
    pair embed.   e_ij = MLP_pair(f_ij ⊕ f_ji)                       (B, N, N, 26)    → (B, N, N, d)
    pair tokens   p_ij = e_ij + U_c h_i + U_p h_j + MLP_Γ(Γ_ij, Γ_ji)                   (B, N·N, d)
    latents       z_0  = frozen latent array of the v2 Perceiver     (L, d) = (64, 64)

    for k = 1..K  (one set of weights)
        k = 1 :  z ← CrossAttn(z ← node tokens)                     what the columns are
        k ≥ 2 :  z ← CrossAttn(z ← pair tokens with Γ_{k−1})        how they depend on each other
        z ← LatentSelfAttn(z)                                       frozen block of the v2 Perceiver
        q_ij = MLP_q(h_i ⊕ h_j ⊕ e_ij) + MLP_Γ'(Γ_{k−1})            one query per ordered pair
        Γ_k  = σ(Head(CrossAttn(q_ij ← z)))                         Perceiver IO decoder

(``schedule="both"`` reads node *and* pair tokens at every iteration.)

Why it fixes the problems of version 2
--------------------------------------
* **No positional embeddings needed.** A column is identified by its own
  statistics ``h_i`` and a pair by ``e_ij``; the model is exactly
  permutation-equivariant (latents see a *set* of tokens, every query carries
  its own ``(i, j)`` content) – no random ids, no averaging over draws.
* **Short input.** ``N + N²`` ≤ 156 tokens instead of ``T·N`` ≈ 1000 cells, so an
  epoch costs about as much as the loop transformer.
* **The latent array is reused.** ``latent0`` and the latent self-attention of
  the trained v2 Perceiver (``results/runs/perceiver_pool_L64_K4.pt``) are
  loaded and frozen (:func:`load_v2_latents`): the trainable part is only the
  input MLPs, the two cross-attentions and the decoder.
* **Pruned pairs leave the input.** As the attention mask of the loop
  transformer, a pair whose ``max(Γ_ij, Γ_ji) < τ`` is removed from the pair
  tokens of the next iteration – the latents read only the current skeleton.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from .model import PRUNED_LOGIT
from .perceiver import Attention, _to_torch

__all__ = ["FeatPerceiverConfig", "FeaturePerceiver", "load_v2_latents", "shape_trace"]


@dataclass
class FeatPerceiverConfig:
    node_dim: int = 10
    pair_dim: int = 13
    d: int = 64
    heads: int = 4
    latents: int = 64            # L – must equal the v2 array to reuse it
    loops: int = 4               # K
    latent_layers: int = 1
    schedule: str = "node_then_pair"     # or "both"
    freeze_latents: bool = True  # latent0 + latent self-attention are not trained
    tau: float = 0.1             # skeleton threshold: weaker pairs leave the pair tokens
    dropout: float = 0.0
    kind: str = "feat_perceiver"


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class FeaturePerceiver(nn.Module):
    def __init__(self, cfg: FeatPerceiverConfig = FeatPerceiverConfig()):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.node_in = _mlp(cfg.node_dim, d, d)                  # 10 → 64 → 64
        self.pair_in = _mlp(2 * cfg.pair_dim, d, d)              # 26 → 64 → 64
        self.child, self.parent = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.gamma_tok = _mlp(2, d, d)                           # (Γ_ij, Γ_ji) of the previous step → d
        self.null = nn.Parameter(torch.zeros(1, 1, d))           # always-present key (all pairs may be pruned)
        self.latent0 = nn.Parameter(torch.randn(cfg.latents, d) * 0.02)
        self.read_node = Attention(d, cfg.heads, cfg.dropout)     # latents ← node tokens
        self.read_pair = Attention(d, cfg.heads, cfg.dropout)     # latents ← pair tokens
        self.process = nn.ModuleList([Attention(d, cfg.heads, cfg.dropout) for _ in range(cfg.latent_layers)])
        self.pair_q = _mlp(3 * d, d, d)                          # (h_i, h_j, e_ij) → query
        self.prev = _mlp(2, d, d)
        self.decode = Attention(d, cfg.heads, cfg.dropout)        # pair queries ← latents
        self.head = _mlp(d, d, 1)
        self._last_att: Optional[List[torch.Tensor]] = None
        self.set_frozen(cfg.freeze_latents)

    def config(self) -> Dict:
        return asdict(self.cfg)

    def set_frozen(self, frozen: bool) -> None:
        self.latent0.requires_grad_(not frozen)
        for p in self.process.parameters():
            p.requires_grad_(not frozen)

    def n_params(self) -> Tuple[int, int]:
        """``(trainable, frozen)`` parameter counts."""
        tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        fr = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        return tr, fr

    # ------------------------------------------------------------------
    def forward(self, node, pair, mask, loops: Optional[int] = None, record: bool = False):
        """``node (B, N, G)``, ``pair (B, N, N, F)``, ``mask (B, N)`` → ``(logits[K], masks[K+1])``."""
        K = loops or self.cfg.loops
        B, N = mask.shape
        d = self.cfg.d
        eye = torch.eye(N, dtype=torch.bool, device=mask.device)[None]
        real = mask[:, :, None] & mask[:, None, :]
        candidate = real & ~eye
        h = self.node_in(node)                                               # (B, N, d)
        e = self.pair_in(torch.cat([pair, pair.transpose(1, 2)], -1))        # (B, N, N, d)
        hi = h[:, :, None, :].expand(B, N, N, d)
        hj = h[:, None, :, :].expand(B, N, N, d)
        pair_base = e + self.child(hi) + self.parent(hj)                     # (B, N, N, d)
        q0 = self.pair_q(torch.cat([hi, hj, e], -1))                         # (B, N, N, d)
        null = self.null.expand(B, 1, d)
        one = torch.ones(B, 1, dtype=torch.bool, device=mask.device)
        node_tok = torch.cat([null, h], 1)                                   # (B, 1 + N, d)
        node_kmask = torch.cat([one, mask], 1)
        node_kv = self.read_node.keys(node_tok)
        z = self.latent0[None].expand(B, -1, -1)
        G_prev = torch.zeros(B, N, N, device=mask.device)
        allowed = real | eye
        logits, masks, atts = [], [allowed], []
        for k in range(K):
            use_node = self.cfg.schedule == "both" or k == 0
            use_pair = self.cfg.schedule == "both" or k > 0
            if use_node:
                z, a = self.read_node(z, kmask=node_kmask, kv=node_kv, return_att=True) if record else \
                    (self.read_node(z, kmask=node_kmask, kv=node_kv), None)
                if record:
                    atts.append(("node", a.detach()))
            if use_pair:
                g2 = torch.stack([G_prev, G_prev.transpose(1, 2)], -1)          # (B, N, N, 2)
                tok = (pair_base + self.gamma_tok(g2)).reshape(B, N * N, d)
                keep = (candidate & allowed).reshape(B, N * N)                  # current skeleton only
                pair_tok = torch.cat([null, tok], 1)                            # (B, 1 + N², d)
                pair_kmask = torch.cat([one, keep], 1)
                if record:
                    z, a = self.read_pair(z, pair_tok, kmask=pair_kmask, return_att=True)
                    atts.append(("pair", a.detach()))
                else:
                    z = self.read_pair(z, pair_tok, kmask=pair_kmask)
            for blk in self.process:
                z = blk(z)
            g2 = torch.stack([G_prev, G_prev.transpose(1, 2)], -1)
            q = (q0 + self.prev(g2)).reshape(B, N * N, d)
            out = self.decode(q, z)                                          # (B, N², d)
            lg = self.head(out).reshape(B, N, N)
            lg = torch.where(candidate, lg, torch.full_like(lg, PRUNED_LOGIT))
            logits.append(lg)
            G_prev = torch.sigmoid(lg.detach())
            with torch.no_grad():
                allowed = allowed & ((torch.maximum(G_prev, G_prev.transpose(1, 2)) >= self.cfg.tau) | eye)
            masks.append(allowed)
        self._last_att = atts if record else None
        return logits, masks

    def run(self, b: Dict[str, torch.Tensor], loops: Optional[int] = None, **_):
        return self(b["node"], b["pair"], b["mask"], loops)

    @torch.no_grad()
    def predict_batch(self, b: Dict[str, np.ndarray], loops: Optional[int] = None, **_):
        """NumPy in, NumPy out: ``Γ (K, B, N, N)`` and masks ``(K + 1, B, N, N)``."""
        self.eval()
        t = _to_torch({k: b[k] for k in ("node", "pair", "mask")})
        logits, masks = self.run(t, loops=loops)
        G = torch.stack([torch.sigmoid(l) for l in logits]).numpy()
        diag = np.eye(G.shape[-1], dtype=bool)
        G[..., diag] = 0.0
        return G, torch.stack(masks).numpy()

    def predict(self, node, pair, mask, loops: Optional[int] = None):
        return self.predict_batch(dict(node=node, pair=pair, mask=mask), loops)


def load_v2_latents(model: FeaturePerceiver, path, freeze: bool = True) -> Dict[str, str]:
    """Copy ``latent0`` and the latent self-attention block(s) of a trained v2 Perceiver.

    Returns a dict ``parameter → source`` of what was copied.
    """
    ck = torch.load(Path(path), map_location="cpu", weights_only=False)
    src = ck["state"]
    if src["latent0"].shape != model.latent0.shape:
        raise ValueError(f"latent array {tuple(src['latent0'].shape)} ≠ {tuple(model.latent0.shape)}")
    copied = {}
    own = model.state_dict()
    for k, v in src.items():
        if k == "latent0" or k.startswith("process."):
            if k in own and own[k].shape == v.shape:
                own[k] = v.clone()
                copied[k] = Path(path).name
    model.load_state_dict(own)
    model.set_frozen(freeze)
    return copied


def shape_trace(model: nn.Module, batch: Dict[str, np.ndarray]) -> "pd.DataFrame":
    """Run one forward pass with hooks; every leaf module call → input/output shapes, #params.

    The table is the exact, machine-checked version of the architecture scheme.
    """
    import pandas as pd
    rows = []
    hooks = []

    def shp(x):
        if isinstance(x, torch.Tensor):
            return "×".join(str(s) for s in x.shape)
        if isinstance(x, (tuple, list)):
            return ", ".join(shp(a) for a in x if isinstance(a, (torch.Tensor, tuple, list)))
        return ""

    for name, mod in model.named_modules():
        if name == "" or len(list(mod.children())) and not isinstance(mod, (Attention,)):
            continue
        if isinstance(mod, nn.Sequential):
            continue

        def hook(m, inp, out, name=name):
            own = sum(p.numel() for p in m.parameters())
            frozen = all(not p.requires_grad for p in m.parameters()) if own else False
            rows.append(dict(module=name, type=type(m).__name__, input=shp(inp), output=shp(out),
                             params=own, frozen=frozen))
        if isinstance(mod, Attention) or not len(list(mod.children())):
            hooks.append(mod.register_forward_hook(hook))
    try:
        t = _to_torch({k: batch[k] for k in ("node", "pair", "mask")})
        with torch.no_grad():
            model.eval()
            model.run(t)
    finally:
        for hk in hooks:
            hk.remove()
    df = pd.DataFrame(rows)
    # Attention internals are summarised by the Attention row itself
    att_names = {r["module"] for r in rows if r["type"] == "Attention"}
    df = df[~df.module.map(lambda m: any(m.startswith(a + ".") for a in att_names))]
    return df.reset_index(drop=True)
