"""Tests of the second version: team families, raw cells, the Perceiver."""
import numpy as np
import pytest
import torch

from scmformer import collection, formula, team_sources as ts
from scmformer.formula import FormulaSCM, Node, check_parents
from scmformer.perceiver import PerceiverConfig, PerceiverSCM, row_index
from scmformer.train import TrainConfig, loss_terms, tensors, train


def _capture(gen, rng, k=5):
    out, orig = [], formula.formula_case

    def spy(scm, sampler, rng_, n, fam, name, **kw):
        out.append((scm, sampler))
        return orig(scm, sampler, rng_, n, fam, name, **kw)
    ts.formula_case = spy
    try:
        for _ in range(k):
            gen(rng)
    finally:
        ts.formula_case = orig
    return out


@pytest.mark.parametrize("family", ts.TEAM_FAMILIES)
def test_team_family_ground_truth(family):
    """Every formula uses only its declared parents; ≤ 12 columns; no constant columns."""
    rng = np.random.default_rng(3)
    for scm, sampler in _capture(ts.TEAM_GENERATORS[family], rng):
        roots, _ = sampler(200)
        assert check_parents(scm, roots) == []
        assert len(scm.variables) <= collection.N_MAX
        df = scm.evaluate(roots)
        assert np.isfinite(df.to_numpy()).all()
        assert (df.std() > 0).all()


def test_shift_reaches_only_descendants():
    scm = FormulaSCM([Node("a"), Node("b"), Node("c", ("a",), lambda v: 2 * v["a"]),
                      Node("d", ("c", "b"), lambda v: v["c"] * v["b"])])
    r = dict(a=np.arange(5.0), b=np.ones(5))
    base, do = scm.evaluate(r), scm.evaluate(r, do={"c": 1.0})
    assert np.allclose(do["a"], base["a"]) and np.allclose(do["b"], base["b"])
    assert np.allclose(do["d"], base["d"] + 1.0)


def test_measured_node_keeps_measurement_and_formula_change():
    scm = FormulaSCM([Node("x"), Node("y", ("x",), lambda v: 3 * v["x"])])
    r, meas = dict(x=np.zeros(4)), dict(y=np.full(4, 7.0))
    assert np.allclose(scm.evaluate(r, measured=meas)["y"], 7.0)
    assert np.allclose(scm.evaluate(r, do={"x": 1.0}, measured=meas)["y"], 10.0)


def test_cylinder_wake_obeys_navier_stokes():
    if not ts.default_cylinder_path().exists():
        pytest.skip("cylinder wake data not present")
    d = ts.load_cylinder_wake()
    pred = -(d["u"] * d["u_x"] + d["v"] * d["u_y"]) - d["p_x"] + 0.01 * (d["u_xx"] + d["u_yy"])
    assert 1 - np.var(d["u_t"] - pred) / np.var(d["u_t"]) > 0.99


def test_raw_cells_layout():
    rng = np.random.default_rng(0)
    case = ts.yeoh_case(rng, n=300)
    cells, regime = collection.raw_cells(case, rng=rng)
    assert cells.shape == (collection.T_MAX, collection.N_MAX)
    assert (regime[:collection.R_OBS] == 0).all()
    n = len(case.variables)
    assert set(np.unique(regime[regime > 0])) == set(range(1, n + 1))
    assert np.allclose(cells[:, n:], 0)
    obs = cells[regime == 0, :n].astype(float)
    assert np.abs(obs.mean(0)).max() < 0.5


@pytest.fixture(scope="module")
def small_col():
    return collection.build(6, seed=4, mix=collection.EXTENDED_MIX)


def test_perceiver_shapes_and_padding(small_col):
    m = PerceiverSCM(PerceiverConfig(d=32, d_cell=16, latents=8, loops=3))
    b = tensors(small_col, np.arange(len(small_col)))
    logits, masks = m.run(b)
    assert len(logits) == 3 and len(masks) == 4
    assert logits[0].shape == (len(small_col), 12, 12)
    pad = ~(b["mask"][:, :, None] & b["mask"][:, None, :])
    assert (logits[-1][pad] < -8).all()
    loss = loss_terms(logits, b["Z"], b["mask"], torch.as_tensor(small_col.group), TrainConfig())["total"]
    loss.backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)


def test_perceiver_permutation_equivariance(small_col):
    torch.manual_seed(0)
    m = PerceiverSCM(PerceiverConfig(d=32, d_cell=16, latents=8, loops=2)).eval()
    b = {k: v[:1] for k, v in tensors(small_col, np.arange(len(small_col))).items()}
    n = int(b["mask"].sum())
    perm = np.r_[np.random.default_rng(1).permutation(n), np.arange(n, 12)]
    inv = np.argsort(perm)
    b2 = dict(b, cells=b["cells"][:, :, perm], mask=b["mask"][:, perm])
    r = b["regime"].clone()
    sel = r > 0
    r[sel] = torch.as_tensor(inv)[b["regime"][sel] - 1] + 1
    b2["regime"] = r
    ids = m.column_ids(1, 12, "cpu")
    m.column_ids = lambda *a, **k: ids
    G1 = m.run(b)[0][-1][0].detach().numpy()
    m.column_ids = lambda *a, **k: ids[:, perm]
    G2 = m.run(b2)[0][-1][0].detach().numpy()
    assert np.abs(G2 - G1[np.ix_(perm, perm)]).max() < 1e-4


def test_perceiver_any_number_of_columns():
    """The same weights run on 20 columns (more than N_MAX) and on another row budget."""
    rng = np.random.default_rng(2)
    from scmformer import sources
    case = sources.random_case(rng, n_vars=17)
    cells, regime = collection.raw_cells(case, n_max=20, r_obs=32, r_do=6, rng=rng)
    m = PerceiverSCM(PerceiverConfig(d=32, d_cell=16, latents=8, loops=2))
    G, M = m.predict_batch(dict(cells=cells[None], regime=regime[None], mask=np.r_[[True] * 17, [False] * 3][None]))
    assert G.shape == (2, 1, 20, 20) and np.isfinite(G).all()


def test_row_index():
    idx = row_index(32, 6)
    assert len(idx) == 32 + 12 * 6 and idx[32] == 64 and idx[38] == 88


def test_short_training_both_models(small_col):
    from scmformer.model import LoopConfig
    for cfg in (LoopConfig(d=32, loops=2), PerceiverConfig(d=32, d_cell=16, latents=8, loops=2)):
        model, hist = train(small_col, small_col, cfg, TrainConfig(epochs=2, batch_models=4), verbose=False)
        assert len(hist) == 2 and np.isfinite(hist[-1]["train_total"])


def test_collection_concat_where(small_col):
    c = collection.Collection.concat([small_col, small_col])
    assert len(c) == 2 * len(small_col) and len(np.unique(c.group)) == 2 * len(np.unique(small_col.group))
    fam = collection.FAMILIES[small_col.family[0]]
    assert (c.where([fam]).family == small_col.family[0]).all()
