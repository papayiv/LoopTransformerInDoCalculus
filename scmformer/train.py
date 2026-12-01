"""Training of the loop transformer on the whole collection (PyTorch, CPU is enough).

Objective (sum over loops ``k = 1..K`` with weights ``w_k ∝ k``)::

    L = Σ_k w_k [ BCE(Γ_k, Z)                      accuracy
                 + λ_s · mean Γ_k                    complexity (expected number of edges)
                 + λ_u · mean (Γ_k^a − Γ_k^b)² ]     stability under interventions
        + λ_d · h(Γ_K)                               acyclicity of the final graph

* ``BCE`` – binary cross-entropy over the real off-diagonal pairs, positive
  class up-weighted by ``pos_weight`` (graphs are sparse);
* ``Γ^a, Γ^b`` – the two views of one model in the batch: the same columns
  but different interventions ``do(X_j)`` and rows; the forecast of the
  structure must not depend on which interventions were made;
* ``h(Γ) = tr exp(Γ ∘ Γ) − n`` (NOTEARS, Zheng et al. 2018) is zero iff the
  weighted graph has no cycles; the exact DAG is still produced by the ILP.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as Fn

from .collection import Collection
from .model import LoopConfig, LoopTransformer
from .perceiver import PerceiverConfig, PerceiverSCM
from .feature_perceiver import FeatPerceiverConfig, FeaturePerceiver

__all__ = ["TrainConfig", "loss_terms", "train", "save", "load", "batches", "multi_batches", "make_model", "tensors"]


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_models: int = 32          # models per batch (× 2 views)
    lr: float = 2e-3
    weight_decay: float = 1e-4
    pos_weight: float = 4.0
    lam_sparse: float = 0.05
    lam_stab: float = 0.5
    lam_dag: float = 0.01
    seed: int = 0
    threads: int = 0                # torch.set_num_threads; 0 – keep the default


def tensors(col: Collection, idx: np.ndarray) -> Dict[str, torch.Tensor]:
    """Batch dict: ``node, pair, Z, mask`` and, if stored, the raw ``cells, regime``."""
    b = dict(node=torch.as_tensor(col.node[idx]), pair=torch.as_tensor(col.pair[idx]),
             Z=torch.as_tensor(col.Z[idx]), mask=torch.as_tensor(col.mask[idx]))
    if col.cells is not None:
        b["cells"] = torch.as_tensor(col.cells[idx].astype(np.float32))
        b["regime"] = torch.as_tensor(col.regime[idx].astype(np.int64))
    return b


def make_model(cfg):
    """Model from its config (``LoopConfig`` or ``PerceiverConfig`` or a dict with ``kind``)."""
    if isinstance(cfg, dict):
        cfg = {"perceiver": PerceiverConfig, "feat_perceiver": FeatPerceiverConfig}.get(cfg.get("kind"), LoopConfig)(**cfg)
    if isinstance(cfg, FeatPerceiverConfig):
        return FeaturePerceiver(cfg)
    return PerceiverSCM(cfg) if isinstance(cfg, PerceiverConfig) else LoopTransformer(cfg)


def batches(col: Collection, batch_models: int, rng: np.random.Generator, shuffle: bool = True):
    """Index batches that keep the views of one model together (consecutive in the batch)."""
    groups = np.unique(col.group)
    if shuffle:
        groups = rng.permutation(groups)
    by_group: Dict[int, np.ndarray] = {}
    for k, g in enumerate(col.group):
        by_group.setdefault(int(g), []).append(k)
    for s in range(0, len(groups), batch_models):
        yield np.concatenate([np.asarray(by_group[int(g)]) for g in groups[s:s + batch_models]])


def multi_batches(cols, batch_models: int, rng: np.random.Generator, shuffle: bool = True):
    """Batches over several collections of different widths (12 and 20 columns): every batch comes
    from one collection, so nothing is padded beyond its own width; the order of batches is mixed."""
    if not isinstance(cols, (list, tuple)):
        cols = [cols]
    jobs = [(c, idx) for c in cols for idx in batches(c, batch_models, rng, shuffle)]
    order = rng.permutation(len(jobs)) if shuffle else np.arange(len(jobs))
    for k in order:
        yield jobs[k]


def _acyclicity(G: torch.Tensor) -> torch.Tensor:
    n = G.shape[-1]
    return (torch.linalg.matrix_exp(G * G).diagonal(dim1=-2, dim2=-1).sum(-1) - n).mean()


def loss_terms(logits: List[torch.Tensor], Z: torch.Tensor, mask: torch.Tensor, group: torch.Tensor,
               cfg: TrainConfig) -> Dict[str, torch.Tensor]:
    B, N = mask.shape
    eye = torch.eye(N, dtype=torch.bool)[None]
    valid = (mask[:, :, None] & mask[:, None, :] & ~eye).float()
    nv = valid.sum().clamp(min=1.0)
    # views of the same model: pairs (a, b) of batch positions with equal group
    a, b = torch.nonzero(group[:, None] == group[None, :], as_tuple=True)
    a, b = a[a < b], b[a < b]
    K = len(logits)
    w = torch.arange(1, K + 1, dtype=torch.float32)
    w = w / w.sum()
    acc = comp = stab = torch.zeros(())
    pw = torch.tensor(cfg.pos_weight)
    for k, lg in enumerate(logits):
        bce = Fn.binary_cross_entropy_with_logits(lg, Z, pos_weight=pw, reduction="none")
        G = torch.sigmoid(lg)
        acc = acc + w[k] * (bce * valid).sum() / nv
        comp = comp + w[k] * (G * valid).sum() / nv
        if len(a):
            vab = valid[a] * valid[b]
            stab = stab + w[k] * (((G[a] - G[b]) ** 2) * vab).sum() / vab.sum().clamp(min=1.0)
    G_last = torch.sigmoid(logits[-1]) * valid
    dag = _acyclicity(G_last)
    total = acc + cfg.lam_sparse * comp + cfg.lam_stab * stab + cfg.lam_dag * dag
    return dict(total=total, accuracy=acc, complexity=comp, stability=stab, acyclicity=dag)


@torch.no_grad()
def evaluate(model, col: Collection, cfg: TrainConfig) -> Dict[str, float]:
    """Mean loss terms and per-loop F1 (threshold 0.5) on a collection."""
    model.eval()
    sums: Dict[str, float] = {}
    tp = np.zeros(model.cfg.loops)
    fp = np.zeros(model.cfg.loops)
    fn = np.zeros(model.cfg.loops)
    nb = 0
    for c, idx in multi_batches(col, 64, np.random.default_rng(0), shuffle=False):
        b = tensors(c, idx)
        Z = b["Z"]
        logits, _ = model.run(b)
        terms = loss_terms(logits, Z, b["mask"], torch.as_tensor(c.group[idx]), cfg)
        for k, v in terms.items():
            sums[k] = sums.get(k, 0.0) + float(v.detach())
        nb += 1
        for k, lg in enumerate(logits):
            P = (lg > 0).float()
            tp[k] += float((P * Z).sum())
            fp[k] += float((P * (1 - Z)).sum())
            fn[k] += float(((1 - P) * Z).sum())
    out = {k: v / nb for k, v in sums.items()}
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    for k in range(len(f1)):
        out[f"f1_loop{k + 1}"] = float(f1[k])
    return out


def train(train_col: Collection, val_col: Optional[Collection] = None,
          model_cfg=LoopConfig(), cfg: TrainConfig = TrainConfig(),
          verbose: bool = True, init=None):
    """Returns ``(model, history)``; ``history`` – list of per-epoch dicts.

    ``train_col`` – a collection or a list of collections (different widths are batched separately);
    ``init`` – an already built model (e.g. with frozen weights loaded) instead of ``make_model(model_cfg)``."""
    torch.manual_seed(cfg.seed)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    rng = np.random.default_rng(cfg.seed)
    first = train_col[0] if isinstance(train_col, (list, tuple)) else train_col
    model_cfg = replace(model_cfg, node_dim=first.node.shape[-1], pair_dim=first.pair.shape[-1])
    model = make_model(model_cfg) if init is None else init
    params = [p for p in model.parameters() if p.requires_grad]          # frozen weights stay as loaded
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    n_batches = sum(1 for _ in multi_batches(train_col, cfg.batch_models, np.random.default_rng(0), False))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * n_batches)
    history = []
    t0 = time.time()
    for ep in range(cfg.epochs):
        model.train()
        sums: Dict[str, float] = {}
        nb = 0
        for c, idx in multi_batches(train_col, cfg.batch_models, rng):
            b = tensors(c, idx)
            logits, _ = model.run(b)
            terms = loss_terms(logits, b["Z"], b["mask"], torch.as_tensor(c.group[idx]), cfg)
            opt.zero_grad()
            terms["total"].backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            for k, v in terms.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach())
            nb += 1
        rec = {"epoch": ep + 1, "time_s": time.time() - t0, **{f"train_{k}": v / nb for k, v in sums.items()}}
        if val_col is not None:
            rec.update({f"val_{k}": v for k, v in evaluate(model, val_col, cfg).items()})
        history.append(rec)
        if verbose:
            msg = f"epoch {ep + 1:3d}  train {rec['train_total']:.4f}"
            if val_col is not None:
                msg += f"  val {rec['val_total']:.4f}  F1(last loop) {rec[f'val_f1_loop{model_cfg.loops}']:.3f}"
            print(msg + f"  [{rec['time_s']:.0f} s]")
    return model, history


def save(model, history: List[Dict], path, train_cfg: Optional[TrainConfig] = None) -> None:
    torch.save(dict(state=model.state_dict(), model_cfg=model.config(),
                    train_cfg=asdict(train_cfg) if train_cfg else None, history=history), Path(path))


def load(path):
    ck = torch.load(Path(path), map_location="cpu", weights_only=False)
    model = make_model(ck["model_cfg"])
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck.get("history", [])
