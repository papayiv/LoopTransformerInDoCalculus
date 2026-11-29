"""Tests of the loop transformer and the loss (skipped when PyTorch is not installed)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scmformer import collection  # noqa: E402
from scmformer.model import LoopConfig, LoopTransformer  # noqa: E402
from scmformer.train import TrainConfig, evaluate, loss_terms, train  # noqa: E402


@pytest.fixture(scope="module")
def col():
    return collection.build(12, seed=7)


def _t(col, idx):
    return (torch.as_tensor(col.node[idx]), torch.as_tensor(col.pair[idx]),
            torch.as_tensor(col.Z[idx]), torch.as_tensor(col.mask[idx]))


def test_shapes_masks_and_gradients(col):
    m = LoopTransformer(LoopConfig(loops=3))
    node, pair, Z, mask = _t(col, np.arange(8))
    logits, masks = m(node, pair, mask)
    assert len(logits) == 3 and len(masks) == 4
    assert logits[0].shape == Z.shape
    for a, b in zip(masks, masks[1:]):
        assert not bool((b & ~a).any())                       # masks only shrink
    for lg in logits:
        assert torch.isfinite(lg).all()
    terms = loss_terms(logits, Z, mask, torch.as_tensor(col.group[:8]), TrainConfig())
    terms["total"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)


def test_permutation_equivariance(col):
    torch.manual_seed(0)
    m = LoopTransformer(LoopConfig(loops=2)).eval()
    node, pair, Z, mask = _t(col, [0])
    n = int(mask.sum())
    perm = torch.cat([torch.randperm(n), torch.arange(n, mask.shape[1])])
    lg, _ = m(node, pair, mask)
    lg2, _ = m(node[:, perm], pair[:, perm][:, :, perm], mask[:, perm])
    assert torch.allclose(lg[-1][:, perm][:, :, perm], lg2[-1], atol=1e-4)


def test_padding_does_not_change_prediction(col):
    m = LoopTransformer(LoopConfig(loops=2)).eval()
    k = int(np.argmin(col.mask.sum(1)))
    node, pair, Z, mask = _t(col, [k])
    noisy = node.clone()
    noisy[:, ~mask[0]] = 5.0                                # garbage in padded tokens
    a, _ = m(node, pair, mask)
    b, _ = m(noisy, pair, mask)
    n = int(mask.sum())
    assert torch.allclose(a[-1][0, :n, :n], b[-1][0, :n, :n], atol=1e-5)


def test_short_training_lowers_loss(col):
    model, hist = train(col, col, LoopConfig(loops=2, d=32), TrainConfig(epochs=8, batch_models=4), verbose=False)
    assert hist[-1]["train_total"] < hist[0]["train_total"]
    G, M = model.predict(col.node[:2], col.pair[:2], col.mask[:2])
    assert G.shape == (2, 2, collection.N_MAX, collection.N_MAX) and np.all((G >= 0) & (G <= 1))
    assert "f1_loop2" in evaluate(model, col, TrainConfig())
