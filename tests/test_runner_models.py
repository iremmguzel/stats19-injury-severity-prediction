"""Synthetic tests for the runner, the model adapters, the final-test entry and the unseen-category policy."""
import json, os
import numpy as np, pandas as pd, pytest
from src.config import FEATURES, forbidden_columns
from src.models import FAMILIES, CROSS_FAMILY_SIMPLICITY
from src.runner import run_experiment, LockError, config_hash, RUNS_COLUMNS
from src.data.preprocessing import build_preprocessor


def test_candidate_lists_and_simplicity_order():
    assert [c["id"] for c in FAMILIES["hgb"].CANDIDATES] == ["hgb_lr005_l15", "hgb_lr01_l15", "hgb_baseline", "hgb_lr005_l31"]
    assert [c["id"] for c in FAMILIES["rf"].CANDIDATES] == ["rf_ord_l50", "rf_ord_l20", "rf_oh_l20", "rf_baseline"]
    for f in ("lr", "dt", "rf", "hgb"):
        c = FAMILIES[f].CANDIDATES
        assert len(c) == 4 and sorted(x["simplicity_rank"] for x in c) == [1, 2, 3, 4]   # baseline + 3 tuned candidates
    assert list(CROSS_FAMILY_SIMPLICITY) == ["lr", "dt", "rf", "hgb"]


def test_hgb_early_stopping_forced_off():
    assert FAMILIES["hgb"].build_model({}).early_stopping is False
    with pytest.raises(ValueError):
        FAMILIES["hgb"].build_model({"early_stopping": True})


def test_forbidden_list():
    assert forbidden_columns(FEATURES) == []
    assert set(forbidden_columns(["police_force", "casualty_adjusted_severity_serious", "junction_detail_historic", "cohort",
                                  "trunk_road_flag", "speed_limit"])) == {"police_force", "casualty_adjusted_severity_serious",
                                                                           "junction_detail_historic", "cohort"}


@pytest.mark.parametrize("family,cand", [("dummy", "dummy_prior"), ("lr", "lr_C1e-3"), ("dt", "dt_d8_l50"),
                                         ("rf", "rf_ord_l50"), ("rf", "rf_oh_l20"), ("hgb", "hgb_lr005_l15")])
def test_end_to_end_each_family(tmp_path, table_csv, family, cand):
    cfg = {"experiment_id": f"T_{cand}", "family": family, "candidate_id": cand}
    m = run_experiment(cfg, table_csv, tmp_path)
    pr = pd.read_csv(tmp_path / "preds" / f"T_{cand}.csv")
    assert list(pr.columns) == ["experiment_id", "row_id", "collision_index", "split", "cohort", "y_ref", "p_ksi"]
    assert pr.p_ksi.between(0, 1).all() and set(pr.split) <= {"train", "val", "seen_2025"}
    v = m["metrics"]["val"]
    assert v["n"] == len(pr[(pr.split == "val") & (pr.cohort == "concordant_ibrs")])
    if family == "dummy":
        assert v["ap"] == pytest.approx(v["pos_rate"])
    else:
        assert v["ap"] > v["pos_rate"] + 0.05            # learns the synthetic signal
    assert "overfit_gap" in m["metrics"] and os.path.exists(tmp_path / "runs.csv")


def test_reproducible(tmp_path, table_csv):
    cfg = {"experiment_id": "R1", "family": "rf", "candidate_id": "rf_ord_l20"}
    run_experiment(cfg, table_csv, tmp_path / "a")
    run_experiment(cfg, table_csv, tmp_path / "b")
    a = pd.read_csv(tmp_path / "a/preds/R1.csv")
    b = pd.read_csv(tmp_path / "b/preds/R1.csv")
    assert np.allclose(a.p_ksi, b.p_ksi, rtol=0, atol=1e-12)   # parallel RF summation order: differences of about 1e-16


def test_forbidden_feature_stops(tmp_path, table_csv):
    with pytest.raises(LockError):
        run_experiment({"experiment_id": "F", "family": "hgb", "candidate_id": "hgb_baseline", "features": FEATURES + ["cohort"]},
                       table_csv, tmp_path)


def test_2026_locked_in_dev(tmp_path, table):
    p = tmp_path / "table_2026.csv"
    table.to_csv(p, index=False)
    with pytest.raises(LockError):
        run_experiment({"experiment_id": "L", "family": "dummy", "candidate_id": "dummy_prior"}, p, tmp_path)
    t = table.copy()
    t.loc[t.index[:5], "split"] = "test_2026"
    q = tmp_path / "mixed_splits.csv"
    t.to_csv(q, index=False)
    with pytest.raises(LockError):
        run_experiment({"experiment_id": "L2", "family": "dummy", "candidate_id": "dummy_prior"}, q, tmp_path)


def test_final_test_config_hash_equals_the_development_hash(tmp_path, table_csv):
    """final_test adds only model_path and frozen_threshold, so its config hash is the development run's hash. The
    final-test gate itself is tested in tests/test_final_test_runs.py."""
    dev = run_experiment({"experiment_id": "E1_hgb", "family": "hgb", "candidate_id": "hgb_lr01_l15"}, table_csv, tmp_path)
    cfg = {"experiment_id": "E1_hgb", "family": "hgb", "candidate_id": "hgb_lr01_l15", "model_path": dev["model_path"],
           "frozen_threshold": dev["metrics"]["val"]["threshold"]}
    assert config_hash({"strategy": "S0", "target": "y_raw", "sampling": "natural", **cfg}) == dev["config_hash"]
    with pytest.raises(RuntimeError, match="release integrity record"):
        run_experiment(cfg, table_csv, tmp_path / "final", mode="final_test")


def test_undersample_and_class_weight(tmp_path, table_csv, table):
    m_under = run_experiment({"experiment_id": "U", "family": "hgb", "candidate_id": "hgb_baseline", "sampling": "undersample"},
                             table_csv, tmp_path)
    npos = int(table[table.split == "train"].y_raw.sum())
    assert m_under["n_train_fit"] == 2 * npos      # balanced training set
    m_weighted = run_experiment({"experiment_id": "W", "family": "hgb", "candidate_id": "hgb_baseline", "sampling": "class_weight"},
                                table_csv, tmp_path)
    assert m_weighted["metrics"]["val"]["mean_pred"] > m_under["metrics"]["val"]["pos_rate"] * 0.9


def test_zero_weight_rejected(tmp_path, table):
    t = table.assign(sample_weight=1.0)
    t.loc[t[t.split == "train"].index[0], "sample_weight"] = 0.0
    p = tmp_path / "w.csv"
    t.to_csv(p, index=False)
    with pytest.raises(ValueError):
        run_experiment({"experiment_id": "Z", "family": "hgb", "candidate_id": "hgb_baseline"}, p, tmp_path)


def test_unseen_category_policy(table):
    """Unseen categories: (a, b) under S0 an unseen code is treated as missing and gets the training mode, (c) it never
    reaches the matrix, (d) under S2 it stays NaN, (e) one-hot keeps every level (drop=None) and encodes it as all zeros."""
    tr = table[table.split == "train"]
    te = tr.head(5).copy()
    te["vehicle_type"] = 777                                                  # code not seen in training
    pre = build_preprocessor("ordinal", "S0").fit(tr[FEATURES])
    X = pre.transform(te[FEATURES])
    j = list(pre.feature_names_in_).index("vehicle_type")
    mode_code = pre.named_transformers_["cat"][1].statistics_[pre.transformers_[0][2].index("vehicle_type")]
    assert np.all(X[:, pre.transformers_[0][2].index("vehicle_type")] == mode_code)            # (a)(b): NaN -> training mode
    assert not np.any(X == 777)                                                                 # (c)
    pre2 = build_preprocessor("ordinal", "S2").fit(tr[FEATURES])
    assert np.isnan(pre2.transform(te[FEATURES])[:, pre.transformers_[0][2].index("vehicle_type")]).all()   # (d)
    pre3 = build_preprocessor("onehot", "S0").fit(tr[FEATURES])
    ohe = pre3.named_transformers_["cat"][1]
    assert ohe.drop is None                                                                     # (e) drop=None
    cats = pre3.transformers_[0][2]
    k = cats.index("vehicle_type")
    start = sum(len(c) for c in ohe.categories_[:k])
    width = len(ohe.categories_[k])
    assert np.all(pre3.transform(te[FEATURES])[:, start:start + width] == 0)                   # (e) all zeros
    assert j >= 0


# --- run table runs.csv ------------------------------------------------------------------------------------------------

DUMMY = {"experiment_id": "E1_dummy_prior", "family": "dummy", "candidate_id": "dummy_prior"}
LEGACY_HEADER = ["experiment_id", "mode", "owner", *RUNS_COLUMNS[2:]]   # versions before group 11 (with owner)


def _write_runs(path, header, row):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerow(row)
    return open(path, "rb").read()


@pytest.mark.parametrize("layout", ["legacy_29_with_owner", "reordered_28"])
@pytest.mark.parametrize("mode", ["dev", "final_test"])
def test_runs_table_with_another_header_stops_before_any_work(tmp_path, table_csv, monkeypatch, layout, mode):
    """A non-empty runs.csv with another header stops the run before the data is read, before any model, prediction or
    manifest and before the final-test access log; the file is left byte for byte unchanged."""
    import src.runner as runner
    header = LEGACY_HEADER if layout == "legacy_29_with_owner" else [RUNS_COLUMNS[2], RUNS_COLUMNS[0], RUNS_COLUMNS[1],
                                                                     *RUNS_COLUMNS[3:]]
    out = tmp_path / "out"
    out.mkdir()
    before = _write_runs(out / "runs.csv", header, ["x"] * len(header))

    def must_not_run(*a, **k):
        raise AssertionError("work started")
    monkeypatch.setattr(runner, "_read", must_not_run)
    monkeypatch.setattr(runner, "_final_test_gate", must_not_run)
    cfg = dict(DUMMY, model_path="m.joblib", frozen_threshold=0.5) if mode == "final_test" else DUMMY
    with pytest.raises(ValueError, match="different column layout .* new output folder"):
        run_experiment(cfg, table_csv, out, mode=mode, integrity_record=tmp_path / "b.json", run_root=tmp_path / "run")
    assert open(out / "runs.csv", "rb").read() == before
    assert sorted(os.listdir(out)) == ["runs.csv"]                      # no model, prediction, manifest or access log


def test_runs_table_appends_with_one_shared_header(tmp_path, table_csv):
    """New and zero-byte files get one header; consecutive runs give rows that read back correctly; the append step
    itself refuses a file with another header."""
    import csv
    from src.runner import _append_run
    out = tmp_path / "out"
    out.mkdir()
    (out / "runs.csv").write_bytes(b"")                                   # zero-byte file
    m1 = run_experiment(DUMMY, table_csv, out)
    m2 = run_experiment(dict(DUMMY, experiment_id="E1_dummy_prior_2"), table_csv, out)
    rows = list(csv.reader(open(out / "runs.csv", newline="", encoding="utf-8")))
    assert rows[0] == list(RUNS_COLUMNS) and len(RUNS_COLUMNS) == 28 and "owner" not in RUNS_COLUMNS
    assert len(rows) == 3 and all(len(r) == 28 for r in rows) and rows.count(rows[0]) == 1
    rc = pd.read_csv(out / "runs.csv", dtype=str)
    assert rc["experiment_id"].tolist() == ["E1_dummy_prior", "E1_dummy_prior_2"]
    assert rc["family"].tolist() == ["dummy"] * 2 and rc["candidate_id"].tolist() == ["dummy_prior"] * 2
    assert rc["config_hash"].tolist() == [m1["config_hash"], m2["config_hash"]]
    assert rc["data_sha256"].tolist() == [m1["data_sha256"][:16]] * 2
    assert rc["timestamp"].tolist() == [m1["timestamp"], m2["timestamp"]]
    bad = tmp_path / "bad"
    bad.mkdir()
    before = _write_runs(bad / "runs.csv", LEGACY_HEADER, ["x"] * 29)
    with pytest.raises(ValueError, match="different column layout"):
        _append_run(str(bad), m1)
    assert open(bad / "runs.csv", "rb").read() == before


@pytest.mark.parametrize("ending", ["none", "lf", "crlf", "cr"])
@pytest.mark.parametrize("n_rows", [0, 2])
def test_runs_table_append_after_a_last_line_without_line_ending(tmp_path, table_csv, ending, n_rows):
    """A valid 28-column file whose last line (header only, or two records) ends without a line ending, or with LF, CRLF
    or a lone CR: the new record starts on its own line, the old bytes are kept and no empty line appears."""
    import csv
    out = tmp_path / "out"
    out.mkdir()
    olds = [run_experiment(dict(DUMMY, experiment_id=f"E1_old_{i}"), table_csv, tmp_path / "src") for i in range(n_rows)]
    if olds:
        body = (tmp_path / "src" / "runs.csv").read_bytes()
    else:
        body = (",".join(RUNS_COLUMNS) + "\r\n").encode("utf-8")
    body = body.rstrip(b"\r\n") + {"none": b"", "lf": b"\n", "crlf": b"\r\n", "cr": b"\r"}[ending]
    (out / "runs.csv").write_bytes(body)
    m = run_experiment(DUMMY, table_csv, out)
    after = (out / "runs.csv").read_bytes()
    assert after.startswith(body)                                         # old bytes unchanged
    rows = list(csv.reader(open(out / "runs.csv", newline="", encoding="utf-8")))
    assert [len(r) for r in rows] == [28] * (2 + n_rows) and rows[0] == list(RUNS_COLUMNS)
    rec = [dict(zip(RUNS_COLUMNS, r)) for r in rows[1:]]
    assert [r["experiment_id"] for r in rec] == [o["experiment_id"] for o in olds] + ["E1_dummy_prior"]
    assert [r["config_hash"] for r in rec[:-1]] == [o["config_hash"] for o in olds]
    assert [r["timestamp"] for r in rec[:-1]] == [o["timestamp"] for o in olds]
    assert rec[-1]["config_hash"] == m["config_hash"] and rec[-1]["timestamp"] == m["timestamp"]
