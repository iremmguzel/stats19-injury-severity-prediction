"""Synthetic tests of the logistic regression adapter (no real data is read; this is not a model experiment).

Uses the synthetic hierarchical table from conftest.py.
"""
import glob
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from src.config import CATEGORICAL, FEATURES, NUMERIC
from src.models import FAMILIES, lr
from src.runner import run_experiment

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _factories():
    """Return the preprocessing factories under test: the production factory, which is also the runner default."""
    from src.data import preprocessing
    return {"preprocessing": preprocessing.build_preprocessor}


FACTORY_IDS = ["preprocessing"]


def test_candidates_match_preregistered_grid():
    assert [c["id"] for c in lr.CANDIDATES] == ["lr_C1e-5", "lr_C1e-4", "lr_C1e-3", "lr_baseline"]
    assert [c["params"]["C"] for c in lr.CANDIDATES] == [1e-5, 1e-4, 1e-3, 1.0]
    assert [c["simplicity_rank"] for c in lr.CANDIDATES] == [1, 2, 3, 4]      # smaller C = simpler
    for c in lr.CANDIDATES:
        assert c["params"]["solver"] == "newton-cholesky" and c["params"]["max_iter"] == 1000
        assert c["params"]["l1_ratio"] == 0.0
    assert lr.ENCODING_DEFAULT == "onehot_scaled" and FAMILIES["lr"] is lr


def test_build_model_l2_only_and_no_deprecation_warning():
    m = lr.build_model(lr.CANDIDATES[0]["params"])
    assert m.l1_ratio == 0.0 and m.class_weight is None and m.technical_fallback is None
    with pytest.raises(ValueError):
        lr.build_model({"C": 1.0, "l1_ratio": 0.5})
    with pytest.raises(ValueError):
        lr.build_model({"C": 1.0, "solver": "saga"})
    X = np.random.default_rng(0).normal(size=(300, 4))
    y = (X[:, 0] > 0).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                 # any FutureWarning, DeprecationWarning or ConvergenceWarning fails
        lr.build_model({"C": 1.0}).fit(X, y)
    assert lr.build_model({"C": 1.0}, sampling="class_weight").class_weight == "balanced"


@pytest.mark.parametrize("bad", [{"C": 10.0}, {"C": 1.0, "max_iter": 100}, {"C": 1.0, "tol": 1e-8},
                                 {"C": 1.0, "class_weight": "balanced"}, {"C": 1.0, "fit_intercept": False},
                                 {"C": 1.0, "solver": "lbfgs"}, {"C": 1.0, "solver": "lbfgs", "fallback_reason": "performance"},
                                 {"C": 1.0, "solver": "lbfgs", "fallback_reason": "non_convergence", "max_iter": 5000},
                                 {"C": 1.0, "fallback_reason": "memory_error"}])
def test_build_model_rejects_off_candidate_params(bad):
    """The C grid and the shared settings are fixed; lbfgs is accepted only with a technical reason and with
    every other setting unchanged."""
    with pytest.raises(ValueError):
        lr.build_model(bad)


def test_technical_fallback_recorded():
    m = lr.build_model({"C": 1e-3, "solver": "lbfgs", "fallback_reason": "non_convergence"})
    assert m.solver == "lbfgs" and m.C == 1e-3 and m.max_iter == 1000 and m.tol == 1e-4
    X = np.random.default_rng(1).normal(size=(400, 5))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    rec = lr.convergence_record(m.fit(X, y))
    assert rec["technical_fallback"] == {"solver": "lbfgs", "reason": "non_convergence"}
    assert rec["solver_requested"] == rec["solver_used"] == "lbfgs" and not rec["internal_fallback"]


def test_convergence_record_normal_fit():
    X = np.random.default_rng(2).normal(size=(500, 4))
    y = (X[:, 0] > 0).astype(int)
    rec = lr.convergence_record(lr.build_model({"C": 1.0}).fit(X, y))
    assert rec["warnings_recorded"] and rec["warnings"] == [] and rec["converged"]
    assert rec["solver_used"] == "newton-cholesky" and rec["fit_seconds"] is not None and rec["fit_seconds"] >= 0


def test_convergence_record_detects_nonconvergence():
    """The non-convergence warning is recorded, not only n_iter. max_iter=1 is used only in this test, by
    constructing the class directly (build_model would reject it)."""
    X = np.random.default_rng(3).normal(size=(500, 4))
    y = (X[:, 0] + 0.3 * X[:, 1] > 0).astype(int)
    m = lr.RecordedLogisticRegression(C=1.0, solver="newton-cholesky", max_iter=1, l1_ratio=0.0)
    with pytest.warns(ConvergenceWarning):            # the warning is still issued after being recorded
        m.fit(X, y)
    rec = lr.convergence_record(m)
    assert not rec["converged"] and rec["convergence_warnings"] >= 1 and not rec["internal_fallback"]


def test_convergence_record_detects_internal_lbfgs_fallback():
    """On a singular Hessian, scikit-learn's newton-cholesky switches to lbfgs internally and leaves the `solver`
    attribute unchanged; the record shows the switch. Duplicated columns, near separation and a very weak
    penalty trigger it; the class is constructed directly because build_model would reject C=1e12."""
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(2000, 3))
    Z = np.column_stack([Z, Z[:, 0], Z[:, 0]])
    y = (Z[:, 0] + rng.normal(size=2000) > 0).astype(int)
    Z = np.column_stack([Z, (2 * y - 1) * 50.0])
    m = lr.RecordedLogisticRegression(C=1e12, solver="newton-cholesky", max_iter=1000, l1_ratio=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(Z, y)
    rec = lr.convergence_record(m)
    assert m.solver == "newton-cholesky" and rec["internal_fallback"]
    assert rec["solver_used"].startswith("lbfgs")


def test_e1_configs_match_candidates():
    pattern = os.path.join(ROOT, "configs", "e1_model_comparison", "E1_lr_*.json")
    cfgs = [json.load(open(p)) for p in sorted(glob.glob(pattern))]
    assert {c["candidate_id"] for c in cfgs} == {c["id"] for c in lr.CANDIDATES}
    for c in cfgs:
        assert (c["family"], c["strategy"], c["target"], c["sampling"]) == ("lr", "S0", "y_raw", "natural")
        assert "owner" not in c                        # contributions are documented outside the configs
        assert "features" not in c                     # configs use the shared 35-feature list


@pytest.mark.parametrize("cand", [c["id"] for c in lr.CANDIDATES])
def test_end_to_end_all_candidates_record_convergence(tmp_path, table_csv, cand):
    m = run_experiment({"experiment_id": f"T_{cand}", "family": "lr", "candidate_id": cand}, table_csv, tmp_path)
    assert m["encoding"] == "onehot_scaled"
    assert m["candidate"]["params"]["solver"] == "newton-cholesky" and m["candidate"]["params"]["max_iter"] == 1000
    assert m["n_iter"] < 1000                            # converged
    pr = pd.read_csv(tmp_path / "preds" / f"T_{cand}.csv")
    assert pr.row_id.is_unique and pr.p_ksi.between(0, 1).all()
    rec = lr.convergence_record(joblib.load(m["model_path"])["model"])
    assert rec["converged"] and rec["n_iter"] == m["n_iter"]
    assert rec["warnings_recorded"] and rec["solver_used"] == "newton-cholesky" and not rec["internal_fallback"]


def test_pipeline_fitted_on_train_only(tmp_path, table_csv, table):
    m = run_experiment({"experiment_id": "T_fit", "family": "lr", "candidate_id": "lr_C1e-3"}, table_csv, tmp_path)
    pre = joblib.load(m["model_path"])["pre"]
    num = pre.named_transformers_["num"]
    tr = table[table.split == "train"][NUMERIC]
    imputed = tr.fillna(tr.median())
    assert np.allclose(num[-1].mean_, imputed.mean().to_numpy())      # StandardScaler fitted on training rows only
    allrows = table[NUMERIC].fillna(table[NUMERIC].median())
    assert not np.allclose(num[-1].mean_, allrows.mean().to_numpy())


def test_shrinkage_monotone_in_c(tmp_path, table_csv):
    norms = []
    for c in lr.CANDIDATES:
        m = run_experiment({"experiment_id": f"S_{c['id']}", "family": "lr", "candidate_id": c["id"]}, table_csv, tmp_path)
        norms.append(float(np.linalg.norm(joblib.load(m["model_path"])["model"].coef_)))
    assert all(a < b for a, b in zip(norms, norms[1:]))  # smaller C = stronger shrinkage (the simplicity order)


@pytest.mark.parametrize("fac", FACTORY_IDS)
def test_lbfgs_fallback_equivalent(table, fac):
    """Compare newton-cholesky with lbfgs on the synthetic training rows.

    For C = 1e-3 and C = 1, lbfgs with a stricter tolerance (tol 1e-8) must give coefficients and an intercept
    within 1e-3 of the newton-cholesky fit. With the production settings (tol 1e-4), the technical-fallback model
    must converge and its predicted probabilities on the training rows must stay within 0.005 (largest absolute
    difference) of the regular model for all four C values.
    """
    build_preprocessor = _factories()[fac]
    tr = table[table.split == "train"]
    X = build_preprocessor("onehot_scaled", "S0").fit_transform(tr[FEATURES])
    y = tr.y_raw.to_numpy()
    for C in (1e-3, 1.0):
        a = lr.build_model({"C": C}).fit(X, y)
        b = lr.RecordedLogisticRegression(C=C, solver="lbfgs", max_iter=1000, l1_ratio=0.0, tol=1e-8).fit(X, y)
        assert np.max(np.abs(a.coef_ - b.coef_)) < 1e-3 and abs(a.intercept_[0] - b.intercept_[0]) < 1e-3
    for C in lr.C_GRID:
        a = lr.build_model({"C": C}).fit(X, y)
        b = lr.build_model({"C": C, "solver": "lbfgs", "fallback_reason": "non_convergence"}).fit(X, y)
        assert lr.convergence_record(b)["converged"]
        assert np.max(np.abs(a.predict_proba(X)[:, 1] - b.predict_proba(X)[:, 1])) < 5e-3


@pytest.mark.parametrize("fac", FACTORY_IDS)
def test_unseen_category_ignored_by_onehot(table, fac):
    """A level not seen in training gives an all-zero one-hot block for that feature, leaves the other blocks
    unchanged and raises no error. Uses the production preprocessing factory (the runner default)."""
    build_preprocessor = _factories()[fac]
    tr = table[table.split == "train"]
    pre = build_preprocessor("onehot_scaled", "S0").fit(tr[FEATURES])
    va = table[table.split == "val"][FEATURES].head(5).copy()
    f = CATEGORICAL[0]
    va2 = va.copy()
    va2[f] = 999
    names = pre.get_feature_names_out()
    blk = np.array([n.startswith(f"cat__{f}_") for n in names])
    assert blk.sum() == tr[f].nunique()                    # drop=None: one column per training level
    A, B = pre.transform(va), pre.transform(va2)
    assert np.all(B[:, blk] == 0) and np.all(A[:, blk].sum(axis=1) == 1)
    assert np.array_equal(A[:, ~blk], B[:, ~blk])
    m = lr.build_model({"C": 1.0}).fit(pre.transform(tr[FEATURES]), tr.y_raw)
    assert np.isfinite(m.predict_proba(B)).all()


@pytest.mark.parametrize("cand", [c["id"] for c in lr.CANDIDATES])
def test_end_to_end_runner_with_preprocessing_factory(tmp_path, table_csv, table, cand):
    """Runner with the production preprocessing factory: all four candidates converge and the scaler is fitted
    on training rows only."""
    fac = _factories()["preprocessing"]
    m = run_experiment({"experiment_id": f"TB_{cand}", "family": "lr", "candidate_id": cand},
                       table_csv, tmp_path, preprocessor_factory=fac)
    assert m["encoding"] == "onehot_scaled"
    rec = lr.convergence_record(joblib.load(m["model_path"])["model"])
    assert rec["converged"] and rec["solver_used"] == "newton-cholesky" and not rec["internal_fallback"]
    pre = joblib.load(m["model_path"])["pre"]
    tr = table[table.split == "train"][NUMERIC]
    assert np.allclose(pre.named_transformers_["num"][-1].mean_, tr.fillna(tr.median()).mean().to_numpy())
