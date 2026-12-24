"""Synthetic tests of the logistic regression run plan, technical fallback handling and run summary.

No real data is read: every run uses the synthetic table from conftest.py. The command-line tests run the
real-mode code path with a temporary plan whose data_sha256 is the hash of that synthetic table, inside a
temporary folder.
"""
import copy
import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest

from src.analysis import run_logistic_regression as A
from src.analysis import select_logistic_regression_candidate as M
from src.config import EVAL_COHORT
from src.evaluation import bootstrap as bt
from src.models import lr
from src.runner import run_experiment

PLAN = "configs/run_plans/logistic_regression_plan.json"


@pytest.fixture(scope="module")
def plan():
    return A.load_plan(PLAN)


@pytest.fixture
def data(tmp_path, table):
    p = tmp_path / "synthetic_table_dev.csv"
    table.to_csv(p, index=False)
    return str(p)


def go(plan, data, out, **k):
    return A.run_plan(plan, data_path=data, out_dir=str(out), synthetic=True, **k)


def test_plan_matches_preregistered_grid_and_candidates(plan):
    assert [c["candidate_id"] for c in plan["_cfgs"]] == ["lr_C1e-5", "lr_C1e-4", "lr_C1e-3", "lr_baseline"]
    assert all("owner" not in c and c["target"] == "y_raw" and c["sampling"] == "natural" for c in plan["_cfgs"])
    assert len(plan["data_sha256"]) == 64
    # The documented triggers, the runner-side reasons and the adapter's accepted reasons are the same set.
    assert set(plan["fallback_rule"]["triggers"]) == set(A.REASONS.values()) | {"non_convergence"} == set(lr.TECHNICAL_REASONS)


def test_plan_validation(tmp_path):
    p = json.load(open(PLAN, encoding="utf-8"))
    f = tmp_path / "p.json"
    f.write_text(json.dumps(dict(p, configs=list(reversed(p["configs"])))), encoding="utf-8")
    with pytest.raises(A.PlanError, match="simplicity order"):
        A.load_plan(str(f))
    f.write_text(json.dumps(dict(p, configs=p["configs"][:3])), encoding="utf-8")
    with pytest.raises(A.PlanError, match="4 LR configs"):
        A.load_plan(str(f))
    f.write_text(json.dumps({k: v for k, v in p.items() if k != "data_sha256"}), encoding="utf-8")
    with pytest.raises(A.PlanError, match="missing 'data_sha256'"):
        A.load_plan(str(f))
    cfgs = [json.load(open(c, encoding="utf-8")) for c in p["configs"]]
    preset = tmp_path / "preset.json"
    preset.write_text(json.dumps({**cfgs[0], "technical_fallback": {"solver": "lbfgs", "reason": "memory_error"}}),
                      encoding="utf-8")
    f.write_text(json.dumps(dict(p, configs=[str(preset)] + p["configs"][1:])), encoding="utf-8")
    with pytest.raises(A.PlanError, match="must not contain technical_fallback"):
        A.load_plan(str(f))
    other = tmp_path / "other_family.json"
    other.write_text(json.dumps({**cfgs[0], "family": "dt"}), encoding="utf-8")
    f.write_text(json.dumps(dict(p, configs=[str(other)] + p["configs"][1:])), encoding="utf-8")
    with pytest.raises(A.PlanError, match="4 LR configs"):
        A.load_plan(str(f))


def test_preconditions_refuse_wrong_data(plan, data, tmp_path):
    with pytest.raises(A.PlanError, match="hash"):                         # real mode: data is not the registered table
        A.run_plan(plan, data_path=data, out_dir=str(tmp_path / "o"))
    fake = copy.deepcopy(plan)
    fake["data_sha256"] = A.sha256_file(data)
    with pytest.raises(A.PlanError, match="synthetic mode cannot use"):    # synthetic mode refuses the registered table
        go(fake, data, tmp_path / "o")
    assert not os.path.exists(tmp_path / "o" / "manifests")
    assert A.check_run_preconditions(fake, data) == fake["data_sha256"]   # real mode passes only on an exact match


def test_happy_path_four_rows_no_fallback(plan, data, tmp_path):
    st = go(plan, data, tmp_path / "o")
    assert [s["status"] for s in st] == ["completed"] * 4
    df, warns, checks = A.write_summary(str(tmp_path / "o"))
    assert len(df) == 4 and df["reported"].all() and df["counts_as_candidate_fit"].all()
    assert checks["candidate_fits"] == 4 and checks["fallback_runs"] == 0 and checks["attention"] == []
    assert checks["synthetic"]
    assert set(df["solver_requested"]) == {"newton-cholesky"} and df["converged"].all()
    assert (df["C"].tolist() == lr.C_GRID) and df["n_iter"].gt(0).all() and df["fit_seconds"].notna().all()
    md = open(tmp_path / "o" / "lr_convergence_summary.md", encoding="utf-8").read()
    assert "SYNTHETIC" in md and "candidate fits (first attempts): 4" in md and "attempts: 4" in md
    rc = pd.read_csv(tmp_path / "o" / "runs.csv")
    assert len(rc) == 4 and rc["technical_fallback"].isna().all()
    assert "owner" not in rc.columns                                       # no contributor column in the run table
    with pytest.raises(A.PlanError, match="already exist"):                # no refit into an existing output folder
        go(plan, data, tmp_path / "o")


def test_nonconvergence_triggers_one_fallback_as_separate_row(plan, data, tmp_path, monkeypatch):
    orig = lr.convergence_record

    def fake(model):                                                      # the C = 1e-5 first attempt "did not converge"
        r = orig(model)
        if r["C"] == 1e-5 and r["solver_requested"] == "newton-cholesky":
            r = {**r, "converged": False, "convergence_warnings": 1}
        return r
    monkeypatch.setattr(lr, "convergence_record", fake)
    st = go(plan, data, tmp_path / "o")
    assert st[0]["status"] == "completed_with_fallback" and st[0]["reported"] == "E1_lr_C1e-5__fallback_lbfgs"
    assert [s["status"] for s in st[1:]] == ["completed"] * 3
    df, warns, checks = A.summarize(str(tmp_path / "o"))
    assert len(df) == 5 and checks["candidate_fits"] == 4 and checks["fallback_runs"] == 1 and checks["attention"] == []
    g = df[df.candidate_id == "lr_C1e-5"].set_index("role")
    assert g.loc["first_attempt", "fallback_reason"] == "non_convergence" and not g.loc["first_attempt", "reported"]
    assert g.loc["fallback_run", "technical_fallback"] == "non_convergence" and g.loc["fallback_run", "reported"]
    assert g.loc["fallback_run", "solver_requested"] == "lbfgs" and not g.loc["fallback_run", "counts_as_candidate_fit"]
    assert g.loc["fallback_run", "C"] == 1e-5                              # C and all other settings unchanged
    rc = pd.read_csv(tmp_path / "o" / "runs.csv")                           # separate row in the runner's run table
    assert len(rc) == 5 and (rc["technical_fallback"] == "non_convergence").sum() == 1


def test_internal_lbfgs_switch_alone_is_not_a_trigger(plan, data, tmp_path, monkeypatch):
    orig = lr.convergence_record
    monkeypatch.setattr(lr, "convergence_record", lambda m: {**orig(m), "internal_fallback": True})
    st = go(plan, data, tmp_path / "o")
    assert [s["status"] for s in st] == ["completed"] * 4 and all(s["fallback_reason"] is None for s in st)
    df, _, checks = A.summarize(str(tmp_path / "o"))
    assert df["internal_fallback"].all() and checks["fallback_runs"] == 0 and checks["attention"] == []


def test_memory_error_fallback_and_failed_first_attempt_logged(plan, data, tmp_path):
    calls = []

    def runner(cfg, data_path, out_dir):
        calls.append(cfg["experiment_id"])
        if cfg["candidate_id"] == "lr_baseline" and not cfg.get("technical_fallback"):
            raise MemoryError("Hessian does not fit in memory")
        return run_experiment(cfg, data_path, out_dir)
    st = go(plan, data, tmp_path / "o", runner=runner)
    assert st[3]["status"] == "completed_with_fallback" and st[3]["fallback_reason"] == "memory_error"
    df, _, checks = A.summarize(str(tmp_path / "o"))
    first = df[(df.candidate_id == "lr_baseline") & (df.role == "first_attempt")].iloc[0]
    assert first["status"] == "error" and "MemoryError" in first["error"] and first["counts_as_candidate_fit"]
    assert checks["candidate_fits"] == 4 and checks["fallback_runs"] == 1 and checks["attention"] == []
    assert checks["attempts"] == 5 and checks["failed_attempts"] == 1    # planned, actual and fallback counted apart


@pytest.mark.parametrize("error", [np.linalg.LinAlgError, FloatingPointError])
def test_numerical_errors_trigger_fallback(plan, data, tmp_path, error):
    def runner(cfg, data_path, out_dir):
        if cfg["candidate_id"] == "lr_C1e-4" and not cfg.get("technical_fallback"):
            raise error("synthetic numerical failure")
        return run_experiment(cfg, data_path, out_dir)
    st = go(plan, data, tmp_path / "o", runner=runner)
    assert st[1]["status"] == "completed_with_fallback" and st[1]["fallback_reason"] == "numerical_error"
    assert st[1]["reported"] == "E1_lr_C1e-4__fallback_lbfgs"
    df, _, checks = A.summarize(str(tmp_path / "o"))
    fb = df[(df.candidate_id == "lr_C1e-4") & (df.role == "fallback_run")].iloc[0]
    assert fb["technical_fallback"] == "numerical_error" and fb["reported"]
    assert checks["fallback_runs"] == 1 and checks["failed_attempts"] == 1 and checks["attention"] == []


def test_fallback_also_failing_stops_with_attention(plan, data, tmp_path, monkeypatch):
    orig = lr.convergence_record
    monkeypatch.setattr(lr, "convergence_record", lambda m: {**orig(m), "converged": False} if m.C == 1e-3 else orig(m))
    st = go(plan, data, tmp_path / "o")
    s = next(x for x in st if x["candidate_id"] == "lr_C1e-3")
    assert s["status"] == "attention" and s["reported"] is None and s["fallback_failure_reason"] == "non_convergence"
    _, _, checks = A.write_summary(str(tmp_path / "o"))
    assert any("lr_C1e-3" in d and "no reportable run" in d for d in checks["attention"])
    assert A.main(["summarize", str(tmp_path / "o")]) == 1               # attention -> non-zero exit code
    forbid_preds(monkeypatch)
    with pytest.raises(ValueError, match="lr_C1e-3: no reportable run"):  # selection stops before reading predictions
        M.load_val_preds(str(tmp_path / "o"))


def test_other_errors_are_not_fallback_triggers(plan, data, tmp_path):
    def runner(cfg, data_path, out_dir):
        raise ValueError("configuration error")
    with pytest.raises(ValueError, match="configuration error"):
        go(plan, data, tmp_path / "o", runner=runner)


def test_fit_warnings_table_and_orphan_manifest(plan, data, tmp_path, monkeypatch):
    import warnings
    orig_fit = lr.RecordedLogisticRegression.fit

    def noisy(self, X, y, sample_weight=None):
        if self.C == 1e-4:
            warnings.warn("synthetic test warning", UserWarning)
        return orig_fit(self, X, y, sample_weight=sample_weight)
    monkeypatch.setattr(lr.RecordedLogisticRegression, "fit", noisy)
    go(plan, data, tmp_path / "o")
    df, warns, checks = A.summarize(str(tmp_path / "o"))
    assert (warns.experiment_id == "E1_lr_C1e-4").any() and "UserWarning" in set(warns.category)
    assert df.set_index("experiment_id").loc["E1_lr_C1e-4", "n_fit_warnings"] >= 1
    run_experiment({"experiment_id": "E1_lr_manual", "family": "lr", "candidate_id": "lr_C1e-3"}, data, str(tmp_path / "o"))
    _, _, checks = A.summarize(str(tmp_path / "o"))
    assert checks["unlogged_manifests"] == ["E1_lr_manual"]
    assert any("not in the run log" in d for d in checks["attention"])


# --- integrity of run log and manifests (summary and selection) ------------------------------------------------------

def read_log(out):
    return [json.loads(line) for line in open(out / A.LOG_NAME, encoding="utf-8")]


def write_log(out, recs):
    (out / A.LOG_NAME).write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")


def copy_run(src, dst):
    """Copy an output folder and point every manifest's preds_path at the copy, never at the source folder.

    Selection reads only the copy's own preds/ folder; the rewrite keeps each copy self-contained.
    """
    shutil.copytree(src, dst)
    for f in os.listdir(dst / "manifests"):
        p = dst / "manifests" / f
        m = json.load(open(p, encoding="utf-8"))
        m["preds_path"] = str(dst / "preds" / f.replace(".json", ".csv"))
        p.write_text(json.dumps(m), encoding="utf-8")
    return dst


def edit_manifest(out, eid, fn):
    p = out / "manifests" / f"{eid}.json"
    m = json.load(open(p, encoding="utf-8"))
    fn(m)
    p.write_text(json.dumps(m), encoding="utf-8")


def forbid_preds(monkeypatch):
    def fail(*a, **k):
        raise AssertionError("predictions must not be read")
    monkeypatch.setattr(M.pd, "read_csv", fail)


def val_preds(path):
    d = pd.read_csv(path, dtype={"row_id": str})
    return d[(d.split == "val") & (d.cohort == EVAL_COHORT)].sort_values("row_id").p_ksi.to_numpy(float)


@pytest.fixture(scope="module")
def clean_run(tmp_path_factory, table):
    d = tmp_path_factory.mktemp("clean")
    data = d / "synthetic_table_dev.csv"
    table.to_csv(data, index=False)
    out = d / "o"
    A.run_plan(A.load_plan(PLAN), data_path=str(data), out_dir=str(out), synthetic=True)
    v = table[(table.split == "val") & (table.cohort == EVAL_COHORT)]
    boot = d / "boot_val.npz"
    bt.save_bootstrap(bt.make_cluster_bootstrap(v.collision_index.to_numpy(), B=50, seed=1), boot)
    return out, str(boot)


def reported(out):
    df, _, checks = A.summarize(str(out))
    return df.set_index("experiment_id")["reported"].to_dict(), " | ".join(checks["attention"])


def test_clean_copy_selects_as_the_source(clean_run, tmp_path):
    out, boot = clean_run
    o = copy_run(out, tmp_path / "o")
    rep, att = reported(o)
    assert all(rep.values()) and att == ""
    _, _, preds, src = M.load_val_preds(str(o))
    assert {c: x["experiment_id"] for c, x in src.items()} == {c["id"]: "E1_" + c["id"] for c in lr.CANDIDATES}
    for c, x in src.items():                                               # each candidate gets its own predictions
        np.testing.assert_array_equal(preds[c], val_preds(o / "preds" / f"{x['experiment_id']}.csv"))
    a, b = M.select(str(out), boot, production=False), M.select(str(o), boot, production=False)
    assert a["selected"] == b["selected"] and a["table"] == b["table"]


def test_swapped_candidate_ids_are_not_reported(clean_run, tmp_path, monkeypatch):
    out, boot = clean_run
    o = copy_run(out, tmp_path / "o")
    recs = read_log(o)
    x = next(r for r in recs if r["experiment_id"] == "E1_lr_C1e-5")
    y = next(r for r in recs if r["experiment_id"] == "E1_lr_baseline")
    x["candidate_id"], y["candidate_id"] = y["candidate_id"], x["candidate_id"]
    write_log(o, recs)
    rep, att = reported(o)
    assert "E1_lr_C1e-5: candidate differs" in att and "E1_lr_baseline: candidate differs" in att
    assert "lr_C1e-5: not reported" in att and "lr_baseline: not reported" in att
    assert rep == {"E1_lr_C1e-5": False, "E1_lr_C1e-4": True, "E1_lr_C1e-3": True, "E1_lr_baseline": False}
    forbid_preds(monkeypatch)
    with pytest.raises(ValueError, match="candidate differs"):
        M.select(str(o), boot, production=False)


def test_missing_manifest_of_completed_run(clean_run, tmp_path, monkeypatch):
    out, boot = clean_run
    o = copy_run(out, tmp_path / "o")
    os.remove(o / "manifests" / "E1_lr_baseline.json")
    rep, att = reported(o)
    assert "E1_lr_baseline: completed in the run log but there is no LR dev manifest" in att
    assert "lr_baseline: not reported" in att and not rep["E1_lr_baseline"]
    forbid_preds(monkeypatch)
    with pytest.raises(ValueError, match="no LR dev manifest"):            # a clear stop, not FileNotFoundError
        M.select(str(o), boot, production=False)


@pytest.mark.parametrize("where", ["run_log", "manifest_config", "manifest_hash"])
def test_config_hash_mismatch(clean_run, tmp_path, monkeypatch, where):
    out, boot = clean_run
    o = copy_run(out, tmp_path / "o")
    if where == "run_log":
        recs = read_log(o)
        next(r for r in recs if r["experiment_id"] == "E1_lr_C1e-4")["config_hash"] = "0" * 16
        write_log(o, recs)
    elif where == "manifest_config":                                      # config edited, stored hash left as it was
        edit_manifest(o, "E1_lr_C1e-4", lambda m: m["config"].update(sampling="undersample"))
    else:
        edit_manifest(o, "E1_lr_C1e-4", lambda m: m.update(config_hash="0" * 16))
    rep, att = reported(o)
    assert "E1_lr_C1e-4: config_hash differs" in att and "lr_C1e-4: not reported" in att and not rep["E1_lr_C1e-4"]
    forbid_preds(monkeypatch)
    with pytest.raises(ValueError, match="config_hash differs"):
        M.select(str(o), boot, production=False)


def test_duplicate_experiment_ids(clean_run, tmp_path):
    out, _ = clean_run
    o = copy_run(out, tmp_path / "o")
    recs = read_log(o)
    write_log(o, recs + [r for r in recs if r["experiment_id"] == "E1_lr_C1e-3"])
    rep, att = reported(o)
    assert att.count("E1_lr_C1e-3: appears 2 times in the run log") == 1
    df, _, _ = A.summarize(str(o))
    assert not df[df.candidate_id == "lr_C1e-3"]["reported"].any()
    o2 = copy_run(out, tmp_path / "o2")                                    # one manifest written over another's file name
    shutil.copy(o2 / "manifests" / "E1_lr_C1e-4.json", o2 / "manifests" / "E1_lr_C1e-3.json")
    rep, att = reported(o2)
    assert "E1_lr_C1e-3: experiment_id differs" in att and "E1_lr_C1e-3: candidate differs" in att
    assert not rep["E1_lr_C1e-3"] and not rep["E1_lr_C1e-4"]                # neither candidate takes the other's result
    assert rep["E1_lr_C1e-5"] and rep["E1_lr_baseline"]


def test_unlogged_manifest_blocks_selection(clean_run, tmp_path, monkeypatch):
    out, boot = clean_run
    o = copy_run(out, tmp_path / "o")
    shutil.copy(o / "manifests" / "E1_lr_C1e-3.json", o / "manifests" / "E1_lr_extra.json")
    _, _, checks = A.summarize(str(o))
    assert checks["unlogged_manifests"] == ["E1_lr_extra"] and any("not in the run log" in d for d in checks["attention"])
    forbid_preds(monkeypatch)
    with pytest.raises(ValueError, match="not in the run log"):
        M.select(str(o), boot, production=False)


def test_error_then_fallback_selects_fallback_predictions(plan, data, tmp_path, table):
    def runner(cfg, data_path, out_dir):
        if cfg["candidate_id"] == "lr_baseline" and not cfg.get("technical_fallback"):
            raise MemoryError("Hessian does not fit in memory")
        return run_experiment(cfg, data_path, out_dir)
    o = tmp_path / "o"
    go(plan, data, o, runner=runner)
    assert not os.path.exists(o / "manifests" / "E1_lr_baseline.json")    # the failed first attempt left no manifest
    rep, att = reported(o)
    assert att == "" and rep == {"E1_lr_C1e-5": True, "E1_lr_C1e-4": True, "E1_lr_C1e-3": True,
                                 "E1_lr_baseline": False, "E1_lr_baseline__fallback_lbfgs": True}
    _, _, preds, src = M.load_val_preds(str(o))
    assert src["lr_baseline"]["experiment_id"] == "E1_lr_baseline__fallback_lbfgs"
    np.testing.assert_array_equal(preds["lr_baseline"], val_preds(o / "preds" / "E1_lr_baseline__fallback_lbfgs.csv"))
    v = table[(table.split == "val") & (table.cohort == EVAL_COHORT)]
    boot = tmp_path / "boot_val.npz"
    bt.save_bootstrap(bt.make_cluster_bootstrap(v.collision_index.to_numpy(), B=50, seed=1), boot)
    assert M.select(str(o), str(boot), production=False)["sources"]["lr_baseline"]["role"] == "fallback_run"

    o2 = copy_run(o, tmp_path / "o2")                                      # a manifest for the failed attempt
    shutil.copy(o2 / "manifests" / "E1_lr_baseline__fallback_lbfgs.json", o2 / "manifests" / "E1_lr_baseline.json")
    rep, att = reported(o2)
    assert "E1_lr_baseline: a manifest exists although the attempt ended with an error" in att
    assert not rep["E1_lr_baseline__fallback_lbfgs"]

    o3 = copy_run(o, tmp_path / "o3")                                      # an unrecognised error reason
    recs = read_log(o3)
    next(r for r in recs if r["experiment_id"] == "E1_lr_baseline")["fallback_reason"] = "performance"
    write_log(o3, recs)
    rep, att = reported(o3)
    assert "E1_lr_baseline: attempt ended with an error but has no recognised technical reason ('performance')" in att
    assert "lr_baseline: the fallback run does not match" in att and not rep["E1_lr_baseline__fallback_lbfgs"]


def test_fallback_record_must_match_its_manifest(plan, data, tmp_path, monkeypatch):
    orig = lr.convergence_record

    def fake(model):
        r = orig(model)
        return {**r, "converged": False} if r["C"] == 1e-5 and r["solver_requested"] == "newton-cholesky" else r
    monkeypatch.setattr(lr, "convergence_record", fake)
    o = tmp_path / "o"
    go(plan, data, o)
    recs = read_log(o)
    next(r for r in recs if r["role"] == "fallback_run")["technical_fallback"]["reason"] = "memory_error"
    write_log(o, recs)
    rep, att = reported(o)
    assert "E1_lr_C1e-5__fallback_lbfgs: technical_fallback differs" in att
    assert "lr_C1e-5: not reported" in att and not rep["E1_lr_C1e-5__fallback_lbfgs"] and not rep["E1_lr_C1e-5"]


def real_mode_plan(tmp_path, data):
    """A temporary plan whose data_sha256 is the hash of the synthetic table (real-mode code path, test folder)."""
    p = json.load(open(PLAN, encoding="utf-8"))
    p.update(data=data, data_sha256=A.sha256_file(data), output_dir="out", configs=[os.path.abspath(c) for c in p["configs"]])
    f = tmp_path / "plan.json"
    f.write_text(json.dumps(p), encoding="utf-8")
    return str(f)


def test_cli_exit_codes_clean_run(data, tmp_path, monkeypatch):
    plan = real_mode_plan(tmp_path, data)
    monkeypatch.chdir(tmp_path)
    assert A.main(["run", plan]) == 0
    assert A.main(["summarize", "out"]) == 0


def test_cli_exit_codes_with_unlogged_manifest(data, tmp_path, monkeypatch):
    plan = real_mode_plan(tmp_path, data)
    monkeypatch.chdir(tmp_path)
    run_experiment({"experiment_id": "E1_lr_manual", "family": "lr", "candidate_id": "lr_C1e-3"}, data, "out")
    assert A.main(["run", plan]) == 1                                      # all four candidates complete, summary does not
    assert A.main(["summarize", "out"]) == 1


# --- identity of the prediction files read by the selection ---------------------------------------------------------

def set_preds(out, eid, d):
    """Write a prediction file and record its SHA-256 in the manifest, so the check reaches the content."""
    p = out / "preds" / f"{eid}.csv"
    d.to_csv(p, index=False)
    edit_manifest(out, eid, lambda m: m.update(preds_sha256=A.sha256_file(str(p))))
    assert json.load(open(out / "manifests" / f"{eid}.json", encoding="utf-8"))["preds_sha256"] == A.sha256_file(str(p))


def read_preds(out, eid):
    return pd.read_csv(out / "preds" / f"{eid}.csv", dtype={"row_id": str, "collision_index": str})


def test_swapped_preds_path_and_sha_are_rejected(clean_run, tmp_path):
    out, boot = clean_run
    o = copy_run(out, tmp_path / "o")
    a = json.load(open(o / "manifests" / "E1_lr_C1e-5.json", encoding="utf-8"))
    b = json.load(open(o / "manifests" / "E1_lr_baseline.json", encoding="utf-8"))
    edit_manifest(o, "E1_lr_C1e-5", lambda m: m.update(preds_path=b["preds_path"], preds_sha256=b["preds_sha256"]))
    edit_manifest(o, "E1_lr_baseline", lambda m: m.update(preds_path=a["preds_path"], preds_sha256=a["preds_sha256"]))
    with pytest.raises(ValueError, match="E1_lr_.*does not match the manifest's preds_sha256"):
        M.select(str(o), boot, production=False)


def test_swapped_files_with_matching_sha_are_rejected(clean_run, tmp_path):
    out, boot = clean_run
    o = copy_run(out, tmp_path / "o")
    a, b = o / "preds" / "E1_lr_C1e-5.csv", o / "preds" / "E1_lr_baseline.csv"
    tmp = o / "preds" / "swap.tmp"
    a.rename(tmp)
    b.rename(a)
    tmp.rename(b)
    for eid in ("E1_lr_C1e-5", "E1_lr_baseline"):                         # hashes now match the swapped files
        edit_manifest(o, eid, lambda m, eid=eid: m.update(preds_sha256=A.sha256_file(str(o / "preds" / f"{eid}.csv"))))
    with pytest.raises(ValueError, match="E1_lr_C1e-5: .*has experiment_id 'E1_lr_baseline', expected 'E1_lr_C1e-5'"):
        M.select(str(o), boot, production=False)


@pytest.mark.parametrize("case, message", [
    ("outside_evaluation_rows", "mixes experiment_id values"),
    ("all_rows", "has experiment_id 'E1_lr_C1e-4', expected 'E1_lr_C1e-3'"),
    ("one_null", "rows without an experiment_id"),
    ("missing_column", r"lacks the columns \['experiment_id'\]"),
    ("header_only", "has no rows"),
    ("zero_bytes", "is empty"),
    ("no_evaluation_rows", "no evaluation rows"),
])
def test_prediction_file_identity_and_content(clean_run, tmp_path, case, message):
    out, boot = clean_run
    o = copy_run(out, tmp_path / "o")
    eid = "E1_lr_C1e-3"
    d = read_preds(o, eid)
    outside = ~((d.split == "val") & (d.cohort == EVAL_COHORT))
    assert outside.any() and (~outside).any()
    if case == "outside_evaluation_rows":                                  # evaluation rows untouched
        d.loc[outside, "experiment_id"] = "E1_lr_C1e-4"
    elif case == "all_rows":
        d["experiment_id"] = "E1_lr_C1e-4"
    elif case == "one_null":
        d.loc[d.index[outside][0], "experiment_id"] = None
    elif case == "missing_column":
        d = d.drop(columns="experiment_id")
    elif case == "header_only":
        d = d.iloc[0:0]
    elif case == "no_evaluation_rows":
        d = d[outside]
    if case == "zero_bytes":
        p = o / "preds" / f"{eid}.csv"
        p.write_bytes(b"")
        edit_manifest(o, eid, lambda m: m.update(preds_sha256=A.sha256_file(str(p))))
    else:
        set_preds(o, eid, d)
    with pytest.raises(ValueError, match=f"{eid}: .*{message}"):
        M.select(str(o), boot, production=False)


def test_missing_local_file_is_not_replaced_by_the_manifest_path(clean_run, tmp_path):
    out, boot = clean_run
    o = tmp_path / "o"
    shutil.copytree(out, o)                                                # manifests still point at the source folder
    m = json.load(open(o / "manifests" / "E1_lr_C1e-3.json", encoding="utf-8"))
    assert os.path.isfile(m["preds_path"]) and A.sha256_file(m["preds_path"]) == m["preds_sha256"]
    os.remove(o / "preds" / "E1_lr_C1e-3.csv")
    with pytest.raises(ValueError, match="E1_lr_C1e-3: prediction file not found: preds/E1_lr_C1e-3.csv"):
        M.select(str(o), boot, production=False)


def test_corrupted_local_file_is_not_replaced_by_the_manifest_path(clean_run, tmp_path):
    out, boot = clean_run
    o = tmp_path / "o"
    shutil.copytree(out, o)
    p = o / "preds" / "E1_lr_C1e-3.csv"
    p.write_bytes(p.read_bytes()[:-20])                                    # truncated local copy; the source is intact
    with pytest.raises(ValueError, match="E1_lr_C1e-3: prediction file preds/E1_lr_C1e-3.csv does not match"):
        M.select(str(o), boot, production=False)


def test_moved_folder_reads_its_own_files(clean_run, tmp_path):
    out, boot = clean_run
    first = copy_run(out, tmp_path / "first")
    moved = tmp_path / "moved"
    shutil.copytree(first, moved)                                          # manifests of the copy point at first/
    expected = M.select(str(first), boot, production=False)
    for f in os.listdir(first / "preds"):                                  # the old location changes, then disappears
        d = pd.read_csv(first / "preds" / f)
        d["p_ksi"] = 1 - d["p_ksi"]
        d.to_csv(first / "preds" / f, index=False)
    res = M.select(str(moved), boot, production=False)
    assert res["selected"] == expected["selected"] and res["table"] == expected["table"]
    shutil.rmtree(first / "preds")
    res = M.select(str(moved), boot, production=False)
    assert res["selected"] == expected["selected"] and res["table"] == expected["table"]
    assert all(s["preds_file"] == f"preds/{s['experiment_id']}.csv" for s in res["sources"].values())


def test_non_convergence_fallback_selects_the_fallback_predictions(plan, data, tmp_path, monkeypatch):
    orig = lr.convergence_record

    def fake(m):
        return {**orig(m), "converged": False} if m.C == 1e-5 and m.solver == "newton-cholesky" else orig(m)
    monkeypatch.setattr(lr, "convergence_record", fake)
    o = tmp_path / "o"
    go(plan, data, o)
    monkeypatch.setattr(lr, "convergence_record", orig)
    for eid in ("E1_lr_C1e-5", "E1_lr_C1e-5__fallback_lbfgs"):            # first attempt left a manifest and predictions
        assert (o / "manifests" / f"{eid}.json").is_file() and (o / "preds" / f"{eid}.csv").is_file()
    rep, att = reported(o)
    assert att == "" and not rep["E1_lr_C1e-5"] and rep["E1_lr_C1e-5__fallback_lbfgs"]
    _, _, preds, src = M.load_val_preds(str(o))
    assert src["lr_C1e-5"]["experiment_id"] == "E1_lr_C1e-5__fallback_lbfgs"
    assert src["lr_C1e-5"]["role"] == "fallback_run"
    assert src["lr_C1e-5"]["preds_file"] == "preds/E1_lr_C1e-5__fallback_lbfgs.csv"
    np.testing.assert_array_equal(preds["lr_C1e-5"], val_preds(o / "preds" / "E1_lr_C1e-5__fallback_lbfgs.csv"))
    d = read_preds(o, "E1_lr_C1e-5__fallback_lbfgs")                       # fallback file carrying the first attempt's id
    d["experiment_id"] = "E1_lr_C1e-5"
    set_preds(o, "E1_lr_C1e-5__fallback_lbfgs", d)
    with pytest.raises(ValueError, match="has experiment_id 'E1_lr_C1e-5', expected 'E1_lr_C1e-5__fallback_lbfgs'"):
        M.load_val_preds(str(o))
