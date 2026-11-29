"""Tests that do not need PyTorch: sources, augmentation, features, ILP, fitting, pipeline."""
import numpy as np
import pytest

from rlcfreq.structure import OBS, regime_name
from scmformer import augment, collection, features, fitting, graphs, pipeline, sources


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(0)


@pytest.fixture(scope="module")
def special():
    return collection.special_cases(n=600)


def _is_dag(edges, variables):
    parents = {v: {p for p, c in edges if c == v} for v in variables}
    done = set()
    while len(done) < len(variables):
        ready = [v for v in variables if v not in done and parents[v] <= done]
        if not ready:
            return False
        done |= set(ready)
    return True


# ---------------------------------------------------------------- sources
def test_rlc_case_is_lab3_scm(rng):
    c = sources.rlc_case(rng, n=200)
    assert c.variables == ["v", "q", "i", "dq/dt", "v_C", "v_R", "v_L", "di/dt"]
    assert len(c.edges) == 7 and _is_dag(c.edges, c.variables)
    assert set(c.regimes) == {OBS} | {regime_name(v) for v in c.variables}


def test_euler_case_equations_hold_without_noise(rng):
    c = sources.euler_case(rng, n=300, noise=0.0, gamma=1.4)
    d = c.regimes[OBS]
    assert np.allclose(d.u, d.mx / d.rho)
    assert np.allclose(d.K, 0.5 * d.rho * (d.u ** 2 + d.v ** 2))
    assert np.allclose(d.p, 0.4 * (d.E - d.K))
    assert np.allclose(d.FxE, (d.E + d.p) * d.u)


def test_euler_intervention_reaches_descendants_only(rng):
    U = np.abs(rng.normal(1, 0.2, (50, 5)))
    base = sources.euler_nodes(U, 1.4)
    shifted = sources.euler_nodes(U, 1.4, do={"u": 0.3})
    changed = {c for c in base if not np.allclose(base[c], shifted[c])}
    assert changed == {"u", "K", "p", "FxE", "FyE"}


def test_well_case_uses_measured_pressure(special):
    d = special["the_well"].regimes[OBS]
    resid = d.p - 0.4 * (d.E - d.K)
    assert np.std(resid) < 0.1 * np.std(d.p)


def test_random_case_is_dag_and_unit_scale(rng):
    for _ in range(5):
        c = sources.random_case(rng, n=500)
        assert _is_dag(c.edges, c.variables)
        sd = c.regimes[OBS].std()
        assert ((sd > 0.5) & (sd < 2.0)).all()


# ---------------------------------------------------------------- augmentation
def test_latent_projection():
    E = {("a", "h"), ("h", "b"), ("h", "c"), ("c", "d")}
    assert augment.latent_projection(E, ["h"]) == {("a", "b"), ("a", "c"), ("c", "d")}
    assert augment.latent_projection(E, ["h", "c"]) == {("a", "b"), ("a", "d")}
    assert augment.latent_projection(E, ["c", "h"]) == {("a", "b"), ("a", "d")}


def test_drop_columns_rlc(rng):
    c = sources.rlc_case(rng, n=100)
    d = augment.drop_columns(c, ["v_L"])
    assert ("v", "di/dt") in d.edges and ("v_R", "di/dt") in d.edges and ("v_C", "di/dt") in d.edges
    assert regime_name("v_L") not in d.regimes and "v_L" not in d.regimes[OBS]


def test_views_share_columns(rng):
    c = sources.random_case(rng, n=300)
    a, b = augment.random_views(c, rng)
    assert a.variables == b.variables and a.edges == b.edges


# ---------------------------------------------------------------- features
def test_features_are_permutation_equivariant(special):
    c = augment.view(special["rlc_lab3"], ["v", "i", "v_L"])
    G, F = features.encode(c.regimes, c.variables)
    perm = np.random.default_rng(1).permutation(len(c.variables))
    order = [c.variables[k] for k in perm]
    G2, F2 = features.encode(c.regimes, order)
    assert np.allclose(G[perm], G2, atol=1e-5)
    assert np.allclose(F[np.ix_(perm, perm)], F2, atol=1e-5)


def test_jeffreys_matches_lab2_scale():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 20000), rng.normal(2, 1, 20000)
    assert features.jeffreys_gauss(a, b) == pytest.approx(2.0, rel=0.05)     # Δ = 2σ ⇒ J = 2


def test_criterion_sees_descendants_only(special):
    c = special["rlc_lab3"]
    J = features.criterion_matrix(c.regimes, c.variables)
    k = {v: n for n, v in enumerate(c.variables)}
    assert J[k["di/dt"], k["v_C"]] >= 2 and J[k["q"], k["v_C"]] < 2


def test_collection_roundtrip(tmp_path):
    col = collection.build(6, seed=5)
    col.save(tmp_path / "c.npz")
    col2 = collection.Collection.load(tmp_path / "c.npz")
    assert np.array_equal(col.Z, col2.Z) and col.variables == col2.variables
    assert np.all(np.bincount(col.group) == 2)


# ---------------------------------------------------------------- graphs, fitting, pipeline
def test_ilp_from_gamma_recovers_dag_and_breaks_cycles():
    v = ["a", "b", "c"]
    G = np.array([[0, 0.1, 0.9], [0.9, 0, 0.1], [0.1, 0.8, 0]])        # a→b→c→a with Γ > 0.5
    est = graphs.ilp_graph(G, v)[0].edges()
    assert _is_dag(est, v) and len(est) == 2
    Z = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    assert graphs.ilp_graph(0.05 + 0.9 * Z, v)[0].edges() == {("a", "b"), ("b", "c")}


def test_metrics():
    m = graphs.metrics({("a", "b"), ("c", "b")}, {("a", "b"), ("b", "c")})
    assert m["shd"] == 1 and m["precision"] == 0.5 and m["skeleton_f1"] == 1.0


def test_fit_true_graph_recovers_rlc_parameters(special):
    c = special["rlc_lab3"]
    eqs = fitting.fit_graph(c.edges, c.regimes[OBS], c.variables)
    par = fitting.physical_parameters(eqs, "rlc")
    assert par["R"] == pytest.approx(10, rel=0.02)
    assert par["L"] == pytest.approx(1e-3, rel=0.02)
    assert par["C"] == pytest.approx(1e-6, rel=0.02)


def test_fit_true_graph_recovers_gamma_on_the_well(special):
    c = special["the_well"]
    eqs = fitting.fit_graph(c.edges, c.regimes[OBS], c.variables)
    assert set(eqs["u"].terms) == {"1", "mx/rho"}
    assert fitting.physical_parameters(eqs, "euler")["gamma_from_E"] == pytest.approx(1.4, abs=0.03)


def test_fit_sequence_keeps_unchanged_equations(special):
    c = special["rlc_lab3"]
    E1 = set(c.edges)
    E2 = E1 - {("v", "v_L")}
    fits = fitting.fit_sequence([E1, E2, E2], c.regimes[OBS], c.variables)
    assert fits[1]["v_R"].kept and not fits[1]["v_L"].kept and fits[2]["v_L"].kept
    T = fitting.parameter_table(fits)
    assert np.isnan(T.loc["v_L ← v", 1]) and T.loc["v_R ← i"].nunique() == 1


def test_pipeline_with_oracle_predictor(special):
    class Oracle:
        def predict(self, node, pair, mask):
            G = np.stack([np.where(z > 0, 0.95, 0.03) for z in self.Z])
            return np.stack([G, G]), np.stack([mask[:, :, None] & mask[:, None, :]] * 3)

    c = augment.view(special["rlc_lab3"], [])
    o = Oracle()
    _, _, Z, _ = collection.encode_case(c)
    o.Z = Z[None]
    fc = pipeline.forecast(o, c)
    assert fc.final == c.edges and fc.metrics[-1]["shd"] == 0
    assert all(e.kept for e in fc.fits[1].values())
