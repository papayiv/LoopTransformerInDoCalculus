"""Tests of the third version: Feature Perceiver, frozen latents, wide pools, CarDekho preparation."""
from pathlib import Path

import numpy as np
import pytest
import torch

from scmformer import collection
from scmformer.feature_perceiver import FeatPerceiverConfig, FeaturePerceiver, load_v2_latents, shape_trace
from scmformer.perceiver import PerceiverConfig, PerceiverSCM
from scmformer.train import TrainConfig, multi_batches, save, train, load

ROOT = Path(__file__).resolve().parents[1]


def _batch(B=3, N=6, seed=0):
    rng = np.random.default_rng(seed)
    b = dict(node=rng.normal(size=(B, N, 10)).astype("f4"), pair=rng.normal(size=(B, N, N, 13)).astype("f4"),
             mask=np.ones((B, N), bool))
    b["mask"][0, 4:] = False
    return b


@pytest.fixture(scope="module")
def tiny():
    return collection.build(6, seed=5, mix={"random": 1.0}, raw=False)


def test_shapes_and_padding():
    m = FeaturePerceiver()
    G, M = m.predict_batch(_batch())
    assert G.shape == (4, 3, 6, 6) and M.shape == (5, 3, 6, 6)
    assert np.isfinite(G).all()
    assert (G[:, 0, 4:, :] < 1e-3).all() and (G[:, 0, :, 4:] < 1e-3).all()      # padding gets no edges
    assert (G[:, :, range(6), range(6)] == 0).all()


@pytest.mark.parametrize("schedule", ["node_then_pair", "both"])
def test_permutation_equivariance(schedule):
    """No positional embedding: permuting the columns permutes Γ exactly."""
    torch.manual_seed(0)
    m = FeaturePerceiver(FeatPerceiverConfig(schedule=schedule))
    b = _batch()
    b["mask"][:] = True
    p = np.random.default_rng(1).permutation(6)
    b2 = dict(node=b["node"][:, p], pair=b["pair"][:, p][:, :, p], mask=b["mask"])
    G1, _ = m.predict_batch(b)
    G2, _ = m.predict_batch(b2)
    assert np.abs(G1[:, :, p][:, :, :, p] - G2).max() < 1e-5


def test_masks_shrink():
    m = FeaturePerceiver()
    _, M = m.predict_batch(_batch())
    for k in range(1, M.shape[0]):
        assert not (M[k] & ~M[k - 1]).any()


def test_load_v2_latents_and_frozen_training(tmp_path, tiny):
    """latent0 + latent self-attention are copied from a v2 Perceiver and do not move in training."""
    v2 = PerceiverSCM(PerceiverConfig(pair_pool=True))
    save(v2, [], tmp_path / "v2.pt")
    m = FeaturePerceiver()
    copied = load_v2_latents(m, tmp_path / "v2.pt")
    assert "latent0" in copied and any(k.startswith("process.") for k in copied)
    assert torch.equal(m.latent0, v2.latent0)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    m, hist = train(tiny, None, m.cfg, TrainConfig(epochs=1, batch_models=3), verbose=False, init=m)
    after = m.state_dict()
    assert torch.equal(before["latent0"], after["latent0"])
    assert all(torch.equal(before[k], after[k]) for k in before if k.startswith("process."))
    assert not torch.equal(before["node_in.0.weight"], after["node_in.0.weight"])
    tr, fr = m.n_params()
    assert fr == m.latent0.numel() + sum(p.numel() for p in m.process.parameters())


def test_save_load_roundtrip(tmp_path, tiny):
    m, h = train(tiny, None, FeatPerceiverConfig(loops=2), TrainConfig(epochs=1, batch_models=3), verbose=False)
    save(m, h, tmp_path / "fp.pt")
    m2, _ = load(tmp_path / "fp.pt")
    b = dict(node=tiny.node[:2], pair=tiny.pair[:2], mask=tiny.mask[:2])
    assert np.allclose(m.predict_batch(b)[0], m2.predict_batch(b)[0], atol=1e-6)


def test_shape_trace(tiny):
    df = shape_trace(FeaturePerceiver(), dict(node=tiny.node[:2], pair=tiny.pair[:2], mask=tiny.mask[:2]))
    row = df[df.module == "node_in.0"].iloc[0]
    assert row.input == "2×12×10" and row.output == "2×12×64"
    assert df[df.module == "process.0"].frozen.all()


def test_pad_and_multi_batches(tiny):
    wide = tiny.pad(20)
    assert wide.node.shape[1] == 20 and wide.pair.shape[1:3] == (20, 20)
    assert (wide.mask.sum(1) == tiny.mask.sum(1)).all() and wide.Z.sum() == tiny.Z.sum()
    seen = [(c.mask.shape[1], len(idx)) for c, idx in multi_batches([tiny, wide], 2, np.random.default_rng(0))]
    assert {w for w, _ in seen} == {12, 20}
    assert sum(n for _, n in seen) == 2 * len(tiny)


def test_random_big_family():
    col = collection.build(3, seed=1, mix={"random_big": 1.0}, raw=False, n_max=20)
    assert col.mask.shape[1] == 20
    assert (col.mask.sum(1) >= 11).all()          # 13–20 columns minus ≤ 2 dropped
    assert (col.family == collection.ALL_FAMILIES.index("random_big")).all()


@pytest.mark.skipif(not (ROOT / "data" / "cardekho.csv").exists(), reason="cardekho.csv not present")
def test_cardekho_preparation():
    from scmformer.realdata import cardekho_case, load_cardekho
    df, info = load_cardekho(ROOT / "data" / "cardekho.csv")
    assert info["rows"] == len(df) > 7000
    assert np.isfinite(df.to_numpy()).all()
    for col in ("petrol", "cng", "lpg", "dealer", "trustmark", "automatic", "owner2", "owner3", "owner4+"):
        assert set(np.unique(df[col])) <= {0.0, 1.0}
    assert "fuel_Diesel" not in df.columns                   # reference levels are dropped
    case = cardekho_case(df)
    assert len(case.regimes) == 1 and case.edges == set()


def test_lazy_ilp_matches_full_ilp():
    """Lazy cluster cuts give the same optimum as the lab-3 ILP with all 2^N clusters."""
    from scmformer import graphs
    rng = np.random.default_rng(0)
    old = graphs.LAZY_FROM
    try:
        for _ in range(15):
            n = int(rng.integers(4, 9))
            G = rng.uniform(0, 1, (n, n)) ** 2
            np.fill_diagonal(G, 0)
            v = [f"x{i}" for i in range(n)]
            graphs.LAZY_FROM = 99
            full = graphs.ilp_graph(G, v)[0]
            graphs.LAZY_FROM = 2
            lazy = graphs.ilp_graph(G, v)[0]
            assert abs(full.cost - lazy.cost) < 1e-6
    finally:
        graphs.LAZY_FROM = old
