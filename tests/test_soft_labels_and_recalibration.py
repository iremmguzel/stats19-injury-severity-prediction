"""Synthetic unit tests for soft targets, two-row expansion and recalibration (no real data is read).
Run: python -m pytest -q tests/test_soft_labels_and_recalibration.py"""
import json
import os

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
from src.labels.soft_target import make_targets  # noqa: E402
from src.labels.sample_weights import expand_two_row, fit_soft  # noqa: E402
from src.calibration.recalibration import (apply_recalibration, fit_for_arm, fit_intercept_only,  # noqa: E402
                                           fit_platt, save_params)
from src.config import EPS, forbidden_columns  # noqa: E402
from src.evaluation.metrics import calibration_intercept_slope  # noqa: E402
from src.models import hgb as hgb_adapter  # noqa: E402
from src.data.preprocessing import build_preprocessor  # noqa: E402


# ---------------- soft-label targets ----------------
def test_fatal_with_zero_probability_gives_one():
    t = make_targets([1], [0.0])
    assert t.y_soft[0] == 1.0 and t.y_raw[0] == 1 and not t.soft_invalid[0]


def test_soft_values_copied_exactly():
    t = make_targets([2, 2, 3, 3, 3], [1.0, 0.83, 0.0, 0.37, 1.0])
    assert t.y_soft.tolist() == [1.0, 0.83, 0.0, 0.37, 1.0]
    assert t.y_raw.tolist() == [1, 1, 0, 0, 0]


def test_invalid_flagged_rows_kept():
    t = make_targets([3, 2, 3], [np.nan, -0.1, 1.2])
    assert len(t) == 3 and t.soft_invalid.all() and t.y_soft.isna().all()


def test_fatal_with_missing_probability_is_valid():
    t = make_targets([1], [np.nan])
    assert t.y_soft[0] == 1.0 and not t.soft_invalid[0]


def test_unknown_severity_code_raises():
    with pytest.raises(ValueError):
        make_targets([4], [0.5])
    with pytest.raises(ValueError):
        make_targets([-1], [0.5])


# ---------------- two-row expansion ----------------
def _soft_data(n=500, seed=1):
    rng = np.random.default_rng(seed)
    s = rng.choice([0.0, 1.0, 0.5], n, p=[.5, .3, .2])
    s[s == 0.5] = rng.uniform(0.01, 0.99, (s == 0.5).sum())
    rid = np.array([f"r{i}" for i in range(n)])
    cid = np.array([f"c{i // 3}" for i in range(n)])
    return rid, cid, s


def test_two_row_weights_sum_to_one():
    rid, cid, s = _soft_data()
    e = expand_two_row(rid, cid, s)
    per = e.groupby("row_id").sample_weight.sum()
    assert np.max(np.abs(per - 1)) <= 1e-12
    assert abs(e.sample_weight.sum() - len(s)) <= 1e-9
    assert abs((e.sample_weight * e.y_train).sum() - s.sum()) <= 1e-9


def test_no_zero_weights_and_row_count():
    rid, cid, s = _soft_data()
    e = expand_two_row(rid, cid, s)
    assert (e.sample_weight > 0).all()
    hard = np.isin(s, [0, 1])
    assert len(e) == len(s) + int((~hard).sum())
    single = e[e.src_pos.isin(np.where(hard)[0])]
    assert (single.sample_weight == 1).all() and single.groupby("src_pos").size().eq(1).all()


def test_all_hard_labels_is_identity():
    rid, cid, _ = _soft_data()
    s = np.random.default_rng(3).integers(0, 2, len(rid)).astype(float)
    e = expand_two_row(rid, cid, s)
    assert len(e) == len(s) and (e.src_pos.to_numpy() == np.arange(len(s))).all()
    assert (e.sample_weight == 1).all() and (e.y_train.to_numpy() == s).all()


def test_expanded_pairs_share_group():
    rid, cid, s = _soft_data()
    e = expand_two_row(rid, cid, s)
    g = e.groupby("src_pos")
    assert g.row_id.nunique().eq(1).all() and g.collision_index.nunique().eq(1).all()
    pairs = e[e.src_pos.duplicated(keep=False)]
    assert (pairs.groupby("src_pos").y_train.apply(list) == pd.Series([[1, 0]] * pairs.src_pos.nunique(),
            index=pairs.src_pos.unique())).all()   # adjacent rows, y = 1 first


@pytest.mark.parametrize("bad", ["dup", "nan", "range", "len"])
def test_precondition_violations(bad):
    rid, cid, s = _soft_data(20)
    if bad == "dup":
        rid = rid.copy()
        rid[1] = rid[0]
    if bad == "nan":
        s = s.copy()
        s[0] = np.nan
    if bad == "range":
        s = s.copy()
        s[0] = 1.5
    if bad == "len":
        cid = cid[:-1]
    with pytest.raises(ValueError):
        expand_two_row(rid, cid, s)


def test_preprocessing_fit_on_original_rows():
    """Fitting the scaler on the original rows and then indexing differs from fitting on the expanded rows."""
    rng = np.random.default_rng(4)
    n = 300
    X = rng.normal(size=(n, 1))
    X[:60] += 5                                       # expanded records lie in a different region of feature space
    s = np.zeros(n)
    s[:60] = 0.4
    s[60:] = rng.integers(0, 2, n - 60)
    e = expand_two_row(np.arange(n).astype(str), np.arange(n).astype(str), s)
    right = StandardScaler().fit(X)
    X_exp = right.transform(X)[e.src_pos]
    wrong = StandardScaler().fit(X[e.src_pos])
    assert np.allclose(X_exp, (X[e.src_pos] - X.mean(0)) / X.std(0))
    assert not np.allclose(right.mean_, wrong.mean_)   # fitting on expanded rows would change the scaler


# ---------------- model level ----------------
def test_lr_two_row_equals_soft_cross_entropy():
    rng = np.random.default_rng(5)
    n = 2000
    X = rng.normal(size=(n, 3))
    s = expit(X @ np.array([1.0, -0.5, 0.3]) - 0.8)
    s[: n // 4] = np.round(s[: n // 4])               # mix of hard and soft targets
    e = expand_two_row(np.arange(n).astype(str), np.arange(n).astype(str), s)
    lr = LogisticRegression(C=np.inf, solver="newton-cholesky", max_iter=1000, tol=1e-12)
    lr.fit(X[e.src_pos], e.y_train, sample_weight=e.sample_weight)
    Xb = np.column_stack([np.ones(n), X])

    def nll(b):
        z = Xb @ b
        return np.sum(np.logaddexp(0, z) - s * z)

    def grad(b):
        return Xb.T @ (expit(Xb @ b) - s)
    ref = minimize(nll, np.zeros(4), jac=grad, method="BFGS", options={"gtol": 1e-10}).x
    got = np.r_[lr.intercept_, lr.coef_.ravel()]
    assert np.max(np.abs(got - ref)) <= 1e-5


def _hgb_data(n=3000, seed=6):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    p = expit(X[:, 0] - 0.7 * X[:, 1] + 0.5 * X[:, 2] * X[:, 3] - 1.0)
    return X, p, rng


def test_hgb_hard_identity_and_zero_weight_effect():
    X, p, rng = _hgb_data()
    y = (rng.uniform(size=len(p)) < p).astype(float)
    Xte = rng.normal(size=(1000, 4))
    params = {"learning_rate": 0.1, "max_leaf_nodes": 15, "max_iter": 50}
    m_hard = hgb_adapter.build_model(params).fit(X, y)
    e = expand_two_row(np.arange(len(y)).astype(str), np.arange(len(y)).astype(str), y)
    m_expanded = hgb_adapter.build_model(params).fit(X[e.src_pos], e.y_train, sample_weight=e.sample_weight)
    assert np.max(np.abs(m_hard.predict_proba(Xte)[:, 1] - m_expanded.predict_proba(Xte)[:, 1])) == 0
    # Keeping zero-weight rows (every record as two rows, one with w = 0) changes HGB predictions;
    # this is why the expansion never creates them.
    X0 = np.repeat(X, 2, axis=0)
    y0 = np.tile([1.0, 0.0], len(y))
    w0 = np.where(y0 == np.repeat(y, 2), 1.0, 0.0)
    m_zero_rows = hgb_adapter.build_model(params).fit(X0, y0, sample_weight=w0)
    assert np.max(np.abs(m_hard.predict_proba(Xte)[:, 1] - m_zero_rows.predict_proba(Xte)[:, 1])) > 0


def test_fit_soft_integration_with_runner_preprocessing():
    """fit_soft with the runner's preprocessing factory and the HGB adapter: preprocessing is fitted on the
    original rows, and a model with class_weight is rejected."""
    rng = np.random.default_rng(7)
    n = 400
    df = pd.DataFrame({"a": rng.choice([1, 2, 3, np.nan], n), "b": rng.choice([5, 6], n), "x": rng.normal(size=n)})
    s = rng.choice([0.0, 1.0, 0.3, 0.8], n)
    pre = build_preprocessor("ordinal", "S0", categorical=["a", "b"], numeric=["x"])
    model = hgb_adapter.build_model({"max_iter": 20})
    pre, model, e = fit_soft(pre, model, df, s, np.arange(n).astype(str), np.arange(n).astype(str))
    ref = build_preprocessor("ordinal", "S0", categorical=["a", "b"], numeric=["x"]).fit(df)
    assert np.allclose(pre.transform(df), ref.transform(df))     # fitted on the original rows
    assert len(e) == n + int(np.isin(s, [0.3, 0.8]).sum())
    with pytest.raises(ValueError):
        fit_soft(pre, hgb_adapter.build_model({}, sampling="class_weight"), df, s,
                 np.arange(n).astype(str), np.arange(n).astype(str))


def test_expansion_columns_blocked_by_runner_forbidden_list():
    """Expansion helper columns and label columns are on the runner's forbidden-feature list."""
    assert set(forbidden_columns(["sample_weight", "y_soft", "y_raw", "pair_id"])) == {"sample_weight", "y_soft", "y_raw", "pair_id"}


# ---------------- recalibration ----------------
def _miscal(n=60000, a0=-0.4, b0=0.7, seed=8):
    rng = np.random.default_rng(seed)
    lp = rng.normal(-1.2, 1.3, n)
    p = expit(lp)
    y = (rng.uniform(size=n) < expit(a0 + b0 * lp)).astype(float)
    return p, y


def test_platt_recovers_and_matches_reference():
    p, y = _miscal()
    par = fit_platt(p, y)
    assert abs(par["a"] - (-0.4)) <= 0.05 and abs(par["b"] - 0.7) <= 0.05
    lp = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
    nll = lambda b: np.sum(np.logaddexp(0, b[0] + b[1] * lp) - y * (b[0] + b[1] * lp))  # noqa: E731
    ref = minimize(nll, [0, 1], method="BFGS", options={"gtol": 1e-8}).x
    assert abs(par["a"] - ref[0]) <= 1e-4 and abs(par["b"] - ref[1]) <= 1e-4
    # Same estimator as the calibration intercept and slope reported by evaluate()
    c = calibration_intercept_slope(y, p)
    assert abs(par["a"] - c["cal_slope_intercept"]) <= 1e-6 and abs(par["b"] - c["cal_slope"]) <= 1e-6


def test_intercept_only_matches_mean_and_metric():
    p, y = _miscal()
    par = fit_intercept_only(p, y)
    assert par["b"] == 1.0
    assert abs(apply_recalibration(par, p).mean() - y.mean()) <= 1e-8
    assert abs(par["a"] - calibration_intercept_slope(y, p)["cal_intercept"]) <= 1e-6   # same as evaluate()


def test_clipping_counts_and_finite():
    p, y = _miscal(5000)
    p = p.copy()
    p[:3] = 0.0
    p[3:5] = 1.0
    par = fit_platt(p, y)
    assert par["n_clipped"] == 5 and np.isfinite([par["a"], par["b"]]).all()
    assert np.isfinite(apply_recalibration(par, p)).all()


def test_recalibration_preserves_ap_and_roc_auc_on_unclipped_data():
    p, y = _miscal(20000)
    for par in (fit_platt(p, y), fit_intercept_only(p, y)):
        assert par["b"] > 0
        q = apply_recalibration(par, p)
        assert abs(average_precision_score(y, q) - average_precision_score(y, p)) <= 1e-12
        assert abs(roc_auc_score(y, q) - roc_auc_score(y, p)) <= 1e-12


def _preds(split="val", cohort="concordant_ibrs", n=4000):
    p, y = _miscal(n)
    return pd.DataFrame({"split": split, "cohort": cohort, "y_ref": y, "p_ksi": p})


@pytest.mark.parametrize("split,cohort", [("train", "concordant_ibrs"), ("seen_2025", "concordant_ibrs"),
                                          ("test_2026", "concordant_ibrs"), ("val", "discordant"),
                                          ("val", "concordant_non_ibrs")])
def test_calibration_rejects_other_populations(split, cohort, tmp_path):
    df = pd.concat([_preds(), _preds(split, cohort, 10)])
    with pytest.raises(ValueError):
        fit_for_arm(df, "platt", "x" * 64, "HARD")
    assert not any(tmp_path.iterdir())


def test_same_rule_both_arms_deterministic(tmp_path):
    df = _preds()
    h = fit_for_arm(df, "platt", "a" * 64, "HARD")
    s = fit_for_arm(df, "platt", "a" * 64, "SOFT")
    h2 = fit_for_arm(df, "platt", "a" * 64, "HARD")
    save_params(h, tmp_path / "h.json")
    save_params(h2, tmp_path / "h2.json")
    assert (tmp_path / "h.json").read_bytes() == (tmp_path / "h2.json").read_bytes()
    assert h["method"] == s["method"] and h["eps"] == s["eps"] == EPS
    assert (h["a"], h["b"]) == (s["a"], s["b"])
    json.loads((tmp_path / "h.json").read_text())
