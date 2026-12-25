"""Synthetic tests for the shared metrics (evaluate) and for the collision bootstrap, simplicity-based selection and
selection across model families."""
import numpy as np, pytest
from sklearn.metrics import average_precision_score, f1_score
from src.evaluation.metrics import evaluate, f1_optimal_threshold, quantile_bins, calibration_intercept_slope
from src.evaluation import bootstrap as bt


def test_perfect_calibration():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.02, 0.6, 200_000)
    y = (rng.random(len(p)) < p).astype(int)
    m = evaluate(y, p)
    assert abs(m["cal_intercept"]) < 0.03 and abs(m["cal_slope"] - 1) < 0.03 and m["ece"] < 0.01 and m["n_bins"] == 10


def test_miscalibration_detected():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.02, 0.6, 100_000)
    y = (rng.random(len(p)) < p).astype(int)
    m = evaluate(y, p * 0.5)                       # systematic under-prediction
    assert m["cal_intercept"] > 0.4 and m["mean_pred"] < m["obs_rate"]


def test_ties_same_bin_and_fewer_bins():
    p = np.repeat([0.1, 0.2, 0.7], [500, 300, 200])
    y = np.r_[np.zeros(450), np.ones(50), np.zeros(240), np.ones(60), np.zeros(60), np.ones(140)]
    b, _ = quantile_bins(p)
    assert all(len(set(b[p == v])) == 1 for v in np.unique(p))          # identical probabilities share a bin
    m = evaluate(y, p)
    assert m["n_bins"] == 3 and sum(m["reliability"]["n"]) == 1000


def test_clipping_counted_but_not_used_for_brier():
    y = np.array([0, 1, 0, 1, 1, 0])
    p = np.array([0.0, 1.0, 0.2, 0.7, 0.6, 0.3])
    m = evaluate(y, p)
    assert m["n_clipped"] == 2 and m["brier"] == pytest.approx(np.mean((p - y) ** 2))


def test_murphy_matches_brier_when_constant_within_bins():
    rng = np.random.default_rng(3)
    p = np.repeat(np.linspace(0.05, 0.5, 10), 2000)
    y = (rng.random(len(p)) < p).astype(int)
    m = evaluate(y, p)
    assert m["murphy_approx_brier"] == pytest.approx(m["brier"], abs=1e-9)


def test_threshold_and_f1_optimal():
    rng = np.random.default_rng(4)
    p = rng.random(3000)
    y = (rng.random(3000) < p).astype(int)
    t = f1_optimal_threshold(y, p)
    brute = max(np.unique(p), key=lambda s: f1_score(y, (p >= s).astype(int)))
    assert f1_score(y, (p >= t).astype(int)) == pytest.approx(f1_score(y, (p >= brute).astype(int)))
    m = evaluate(y, p, threshold=t)
    assert m["tp"] + m["fp"] + m["fn"] + m["tn"] == 3000


def test_dummy_prior_ap_equals_pos_rate():
    y = np.r_[np.ones(200), np.zeros(800)]
    p = np.full(1000, 0.2)
    assert evaluate(y, p)["ap"] == pytest.approx(0.2)


@pytest.fixture(scope="module")
def clus():
    rng = np.random.default_rng(5)
    cid = np.repeat(np.arange(400), rng.integers(1, 4, 400))
    y = (rng.random(len(cid)) < 0.25).astype(int)
    return cid, y


def test_bootstrap_reproducible_and_saved(tmp_path, clus):
    cid, _ = clus
    a = bt.make_cluster_bootstrap(cid, B=50)
    b = bt.make_cluster_bootstrap(cid, B=50)
    assert np.array_equal(a["counts"], b["counts"])
    bt.save_bootstrap(a, tmp_path / "boot.npz")
    c = bt.load_bootstrap(tmp_path / "boot.npz", cid, production=False)
    assert np.array_equal(a["counts"], c["counts"])
    r = bt.load_bootstrap(tmp_path / "boot.npz", cid[::-1], production=False)       # independent of row order
    assert np.array_equal(bt.row_weights(r, 0), bt.row_weights(c, 0)[::-1])
    with pytest.raises(ValueError):
        bt.load_bootstrap(tmp_path / "boot.npz", cid[cid != cid[0]], production=False)   # a collision is missing
    with pytest.raises(ValueError):
        bt.load_bootstrap(tmp_path / "boot.npz", cid)                                   # production mode requires B = 1000


def test_weights_equal_explicit_cluster_resample(clus):
    cid, y = clus
    rng = np.random.default_rng(6)
    p = rng.random(len(cid))
    bs = bt.make_cluster_bootstrap(cid, B=3)
    w = bt.row_weights(bs, 0)
    rows = np.concatenate([np.repeat(np.where(cid.astype(str) == c)[0][None, :], k, 0).ravel()
                           for c, k in zip(bs["clusters"], bs["counts"][0]) if k and np.any(cid.astype(str) == c)])
    assert bt.ap_w(y, p, w) == pytest.approx(average_precision_score(y[rows], p[rows]))


def test_simplicity_rule_prefers_simple_when_ci_includes_zero(clus):
    cid, y = clus
    rng = np.random.default_rng(7)
    base = rng.random(len(cid))
    # Two independent noisy candidates of similar strength cannot be told apart; the weak one is clearly worse.
    preds = {"simple": rng.random(len(cid)) + 0.50 * y, "complex": base + 0.52 * y, "bad": rng.random(len(cid)) + 0.05 * y}
    cands = [{"id": "simple", "simplicity_rank": 1, "order": 1}, {"id": "complex", "simplicity_rank": 2, "order": 2},
             {"id": "bad", "simplicity_rank": 0, "order": 3}]
    r = bt.select_by_simplicity(y, preds, cands, bt.make_cluster_bootstrap(cid, B=200))
    tab = {t["id"]: t for t in r["table"]}
    assert tab["simple"]["in_S"] and r["selected"] == "simple"
    assert not [t for t in r["table"] if t["id"] == "bad"][0]["in_S"]


def test_simplicity_rule_picks_best_when_simple_clearly_worse(clus):
    cid, y = clus
    rng = np.random.default_rng(8)
    preds = {"simple": rng.random(len(cid)) + 0.05 * y, "complex": rng.random(len(cid)) + 0.8 * y}
    cands = [{"id": "simple", "simplicity_rank": 1, "order": 1}, {"id": "complex", "simplicity_rank": 2, "order": 2}]
    assert bt.select_by_simplicity(y, preds, cands, bt.make_cluster_bootstrap(cid, B=200))["selected"] == "complex"


# --- Selection across model families: indistinguishable families give the simplest one; Dummy is not a candidate
def test_selection_across_model_families():
    rng = np.random.default_rng(3)
    n = 6000
    y = (rng.random(n) < .2).astype(int)
    cid = np.arange(n) // 2
    base = y + rng.normal(0, 1.2, n)
    w = {f: 1 / (1 + np.exp(-(base + rng.normal(0, .05, n)))) for f in ("hgb", "rf", "dt", "lr")}
    bs = bt.make_cluster_bootstrap(cid, B=200)
    r = bt.select_across_model_families(y, w, bs)
    assert r["selected"] == "lr"                                              # indistinguishable: the simplest family (LR)
    w["hgb"] = 1 / (1 + np.exp(-(3 * y + rng.normal(0, .8, n))))
    r = bt.select_across_model_families(y, w, bs)
    assert r["selected"] == "hgb" and r["best_ap"] == "hgb"                 # clear difference: HGB
    with pytest.raises(ValueError):
        bt.select_across_model_families(y, {**w, "dummy": np.full(n, .2)}, bs)          # Dummy is not a candidate
