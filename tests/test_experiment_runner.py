"""Synthetic acceptance tests for the runner: calibration slope, reliability bins, bootstrap integrity, forbidden columns,
technical fallback, fit warnings, the soft-label training path, the training fingerprint, unseen-category handling of the
preprocessor, saving of every model and the XAI sample."""
import json, warnings
import numpy as np, pandas as pd, pytest
from src.config import FEATURES, forbidden_columns
from src.evaluation.metrics import evaluate, calibration_intercept_slope
from src.evaluation import bootstrap as bt
from src.runner import run_experiment, LockError, sha256_file
from src.data.preprocessing import build_preprocessor as B_pre


# --- Calibration slope is undefined for a constant prediction
def test_constant_prediction_slope_undefined():
    rng = np.random.default_rng(0)
    y = (rng.random(58_740) < 0.21).astype(int)
    p = np.full(len(y), 0.21)
    c = calibration_intercept_slope(y, p)
    assert np.isnan(c["cal_slope"]) and np.isnan(c["cal_slope_intercept"]) and c["cal_slope_defined"] is False
    assert np.isfinite(c["cal_intercept"])                                    # intercept with the slope fixed at 1
    assert calibration_intercept_slope(y, rng.uniform(.05, .5, len(y)))["cal_slope_defined"] is True


def test_dummy_run_reports_undefined_slope(tmp_path, table_csv):
    m = run_experiment({"experiment_id": "D", "family": "dummy", "candidate_id": "dummy_prior"}, table_csv, tmp_path)
    assert m["metrics"]["val"]["cal_slope_defined"] is False


# --- An empty reliability bin is NaN in that replicate; the number of valid replicates is reported
def test_empty_reliability_bin_is_nan():
    y = np.r_[np.zeros(90), np.ones(10)]
    p = np.r_[np.full(50, .05), np.full(50, .4)]
    cid = np.arange(100)                                                      # every row is its own collision
    bs = bt.make_cluster_bootstrap(cid, B=300)
    W = [w for w in bt.iter_weights(bs)]
    W[0] = np.r_[np.zeros(50), np.ones(50) * 2]                               # artificial replicate that empties the first bin
    m = evaluate(y, p, boot_weights=W)
    assert m["reliability"]["n_valid_boot"][0] == 299 and np.all(np.isfinite(m["reliability"]["obs_lo"]))


# --- Bootstrap file integrity checks
def test_bootstrap_integrity_checks(tmp_path):
    cid = np.repeat(np.arange(300), 2)
    bs = bt.make_cluster_bootstrap(cid, B=20)
    f = tmp_path / "b.npz"
    bt.save_bootstrap(bs, f)
    bt.load_bootstrap(f, cid, production=False)
    z = dict(np.load(f))
    z["counts"] = z["counts"][:, :-1]
    np.savez_compressed(f, **z)
    with pytest.raises(ValueError):
        bt.load_bootstrap(f, cid, production=False)                          # wrong shape
    bt.save_bootstrap(bs, f)
    z = dict(np.load(f))
    z["counts"][0, 0] += 1
    np.savez_compressed(f, **z)
    with pytest.raises(ValueError):
        bt.load_bootstrap(f, cid, production=False)                          # replicate total differs from k


def test_bootstrap_cell_files_script(tmp_path):
    from src.evaluation.make_bootstrap_cells import main
    m = pd.DataFrame({"cell": ["val_2024_ci"] * 6 + ["seen_2025_ci"] * 4, "collision_index": list("aabbcc") + list("ddee")})
    m.to_csv(tmp_path / "membership.csv", index=False)
    main(tmp_path / "membership.csv", tmp_path / "boot")
    man = pd.read_csv(tmp_path / "boot/bootstrap_cells_manifest.csv")
    assert set(man.cell) == {"val_2024_ci", "seen_2025_ci"} and set(man.B) == {1000} and set(man.collisions) == {3, 2}
    bt.load_bootstrap(tmp_path / "boot/boot_val_2024_ci.npz", m[m.cell == "val_2024_ci"].collision_index)   # production mode


# --- Soft-label validity flag and other identifier/label columns are forbidden features
def test_soft_validity_flag_is_forbidden_feature():
    assert forbidden_columns(["y_soft_valid"]) == ["y_soft_valid"]
    assert set(forbidden_columns(["ibrs_flag", "split", "soft_invalid"])) == {"ibrs_flag", "split", "soft_invalid"}
    assert forbidden_columns(FEATURES) == []


# --- Logistic regression technical fallback: LR only, written to the manifest, part of the config hash
def test_technical_fallback_lr_only_and_recorded(tmp_path, table_csv):
    cfg = {"experiment_id": "LRfb", "family": "lr", "candidate_id": "lr_C1e-3",
           "technical_fallback": {"solver": "lbfgs", "reason": "non_convergence"}}
    m = run_experiment(cfg, table_csv, tmp_path)
    assert m["params_used"]["solver"] == "lbfgs" and m["technical_fallback"]["reason"] == "non_convergence"
    assert m["convergence"]["technical_fallback"]["reason"] == "non_convergence" and "converged" in m["convergence"]
    # experiment_id differs as well, so this hash comparison alone does not isolate technical_fallback.
    m0 = run_experiment({**cfg, "experiment_id": "LR0", "technical_fallback": None}, table_csv, tmp_path)
    assert m0["config_hash"] != m["config_hash"] and m0["convergence"]["solver_requested"] == "newton-cholesky"
    with pytest.raises(ValueError):
        run_experiment({**cfg, "experiment_id": "X", "technical_fallback": {"solver": "lbfgs", "reason": "better_ap"}},
                       table_csv, tmp_path)                                  # a non-technical reason is rejected by lr.build_model
    with pytest.raises(ValueError):
        run_experiment({"experiment_id": "Y", "family": "hgb", "candidate_id": "hgb_baseline",
                        "technical_fallback": {"solver": "lbfgs", "reason": "memory_error"}}, table_csv, tmp_path)


# --- The runner writes the fit warnings of every run to the manifest (checked here with a decision tree)
def test_manifest_has_fit_warnings_list(tmp_path, table_csv):
    m = run_experiment({"experiment_id": "W", "family": "dt", "candidate_id": "dt_d8_l50"}, table_csv, tmp_path)
    assert isinstance(m["fit_warnings"], list)


# --- Soft-label (E4 SOFT) training path
def test_soft_label_training_path(tmp_path, table, table_csv):
    s = run_experiment({"experiment_id": "E4_SOFT", "family": "hgb", "candidate_id": "hgb_lr01_l15", "target": "y_soft"},
                       table_csv, tmp_path)
    h = run_experiment({"experiment_id": "E4_HARD", "family": "hgb", "candidate_id": "hgb_lr01_l15"}, table_csv, tmp_path)
    fs, fh = s["train_fingerprint"], h["train_fingerprint"]
    # (i) preprocessing is fitted on the original training rows: same rows, matrix and configuration as the HARD run
    for k in ("5_pre_fit_rows_sha256", "5_pre_fit_matrix_sha256", "4_preprocessor", "3_features", "6_model_params", "7_seeds"):
        assert fs[k] == fh[k], k
    ntr = int((table.split == "train").sum())
    nfrac = int(((table.split == "train") & table.y_soft.between(1e-12, 1 - 1e-12)).sum())
    assert fs["1_n_fit_rows"] == ntr + nfrac and fs["2_weight_scheme"] == "two_row_soft"
    # (ii) each row_id is predicted once
    pr = pd.read_csv(tmp_path / "preds/E4_SOFT.csv")
    assert pr.row_id.is_unique and len(pr) == len(table)
    # (iii) resampling and class_weight are rejected
    for smp in ("undersample", "class_weight"):
        with pytest.raises(ValueError):
            run_experiment({"experiment_id": "Z", "family": "hgb", "candidate_id": "hgb_baseline", "target": "y_soft",
                            "sampling": smp}, table_csv, tmp_path)


def test_soft_equals_hard_when_labels_binary(tmp_path, table):
    t = table.assign(y_soft=table.y_raw.astype(float))
    p = tmp_path / "binary_labels.csv"
    t.to_csv(p, index=False)
    run_experiment({"experiment_id": "S", "family": "hgb", "candidate_id": "hgb_lr01_l15", "target": "y_soft"}, p, tmp_path)
    run_experiment({"experiment_id": "H", "family": "hgb", "candidate_id": "hgb_lr01_l15"}, p, tmp_path)
    a = pd.read_csv(tmp_path / "preds/S.csv")
    b = pd.read_csv(tmp_path / "preds/H.csv")
    assert np.array_equal(a.p_ksi.to_numpy(), b.p_ksi.to_numpy())


def test_invalid_soft_rows_excluded(tmp_path, table):
    t = table.copy()
    bad = t[t.split == "train"].index[:7]
    t.loc[bad, "y_soft_valid"] = False
    t.loc[bad, "y_soft"] = np.nan
    p = tmp_path / "invalid_soft_rows.csv"
    t.to_csv(p, index=False)
    m = run_experiment({"experiment_id": "S2", "family": "hgb", "candidate_id": "hgb_baseline", "target": "y_soft"}, p, tmp_path)
    m_h = run_experiment({"experiment_id": "H2", "family": "hgb", "candidate_id": "hgb_baseline"}, p, tmp_path)
    # Dropping invalid rows changes the preprocessing rows, so this HARD run cannot be reused for the SOFT arm.
    assert m["train_fingerprint"]["5_pre_fit_rows_sha256"] != m_h["train_fingerprint"]["5_pre_fit_rows_sha256"]


# --- Training fingerprint and model hash
def test_train_fingerprint_and_model_hash(tmp_path, table_csv):
    a = run_experiment({"experiment_id": "F1", "family": "hgb", "candidate_id": "hgb_lr005_l15"}, table_csv, tmp_path / "a")
    b = run_experiment({"experiment_id": "F1", "family": "hgb", "candidate_id": "hgb_lr005_l15"}, table_csv, tmp_path / "b")
    assert a["train_fingerprint"]["fingerprint_sha256"] == b["train_fingerprint"]["fingerprint_sha256"]
    assert a["model_sha256"] == sha256_file(a["model_path"])
    assert {"1_fit_rows_sha256", "2_target", "2_weight_scheme", "3_features", "4_preprocessor", "5_pre_fit_matrix_sha256",
            "6_model_params", "7_seeds", "8_early_stopping", "8_sampling", "9_data_sha256", "9_versions"} <= set(a["train_fingerprint"])
    assert a["train_fingerprint"]["8_early_stopping"] is False and a["train_fingerprint"]["6_model_params"]["max_iter"] == 300
    c = run_experiment({"experiment_id": "F2", "family": "hgb", "candidate_id": "hgb_lr005_l15", "sampling": "undersample"},
                       table_csv, tmp_path / "a")
    assert c["train_fingerprint"]["1_fit_rows_sha256"] != a["train_fingerprint"]["1_fit_rows_sha256"]
    assert c["train_fingerprint"]["7_seeds"]["undersample"] == 42


# --- Unseen and missing categories in the shared preprocessor
@pytest.fixture(scope="module")
def tr_te(table):
    tr = table[table.split == "train"][FEATURES]
    te = tr.head(6).copy()
    te["vehicle_type"] = 777.0
    te.loc[te.index[:3], "casualty_type"] = np.nan
    return tr, te


def test_categorical_nan_gets_train_mode(tr_te):
    tr, te = tr_te
    pre = B_pre("ordinal", "S0").fit(tr)
    cats = pre.transformers_[0][2]
    k = cats.index("casualty_type")
    mode_code = pre.named_transformers_["cat"][1].statistics_[k]
    X = pre.transform(te)
    assert np.all(X[:3, k] == mode_code)
    enc = pre.named_transformers_["cat"][0]
    mode_val = enc.categories_[k][int(mode_code)]
    assert mode_val == tr.casualty_type.mode()[0]                             # mode from the training data (no refit)


def test_unseen_category_never_in_matrix(tr_te):
    tr, te = tr_te
    for enc in ("ordinal", "onehot", "onehot_scaled"):
        X = B_pre(enc, "S0").fit(tr).transform(te)
        assert not np.any(X == 777.0), enc


def test_s2_unseen_category_is_nan(tr_te):
    tr, te = tr_te
    pre = B_pre("ordinal", "S2").fit(tr)
    k = pre.transformers_[0][2].index("vehicle_type")
    assert np.isnan(pre.transform(te)[:, k]).all()


# --- Every model is saved (including the RF baseline)
def test_rf_baseline_model_saved_and_loadable(tmp_path, table_csv):
    m = run_experiment({"experiment_id": "RFb", "family": "rf", "candidate_id": "rf_baseline"}, table_csv, tmp_path)
    assert m["model_path"] and m["model_sha256"] == sha256_file(m["model_path"])
    import joblib
    fitted = joblib.load(m["model_path"])
    assert {"pre", "model"} <= set(fitted)


# --- The manifest binds the prediction file by its hash; fit rows equal preprocessing rows in a natural HARD run
def test_prediction_hash_and_fit_rows_fingerprint(tmp_path, table_csv):
    m = run_experiment({"experiment_id": "P1", "family": "hgb", "candidate_id": "hgb_baseline"}, table_csv, tmp_path)
    assert m["preds_sha256"] == sha256_file(tmp_path / "preds/P1.csv")
    f = m["train_fingerprint"]
    assert f["1_fit_rows_sha256"] == f["5_pre_fit_rows_sha256"]                                      # HARD, natural
    u = run_experiment({"experiment_id": "P2", "family": "hgb", "candidate_id": "hgb_baseline", "sampling": "undersample"},
                       table_csv, tmp_path)["train_fingerprint"]
    assert u["1_fit_rows_sha256"] != u["5_pre_fit_rows_sha256"]                                      # undersampling differs


# --- XAI sample: safe shuffling of an Arrow string array (pandas 3), no duplicates, independent of row order
def test_xai_sample_no_duplicates_order_free():
    from src.xai.permutation import sample_eval_rows
    df = pd.DataFrame({"collision_index": pd.array([f"k{i // 2}" for i in range(4000)], dtype="string"), "row_id": range(4000)})
    a = sample_eval_rows(df, n=500)
    b = sample_eval_rows(df.sample(frac=1, random_state=1), n=500)
    assert a.row_id.is_unique and set(a.row_id) == set(b.row_id) and 500 <= len(a) <= 502
