"""Tests of the E4 run script on SYNTHETIC prediction files; no real data, no model training, no 2026 data.
Each test checks an acceptance criterion of the run or a critical failure scenario."""
import glob
import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from src.label_sensitivity import analysis as e4
from src.label_sensitivity import run as R
from src.evaluation import bootstrap as bt
from tests.test_label_sensitivity_analysis import B_TEST, canon_pop, make_preds, write

MAIN3 = {"val", "seen_2025", "seen_2025_h1"}
SECONDARY = {"val_ibrs_flag", "val_all", "seen_2025_ibrs_flag", "seen_2025_all"}


def met_pair(h, s, seed=3):
    """Met-excluded pair: same rows and labels, different experiment_id and slightly different probabilities."""
    rng = np.random.default_rng(seed)
    f = lambda d, eid: d.assign(experiment_id=eid, p_ksi=expit(logit(d.p_ksi) + rng.normal(0, .2, len(d))))  # noqa: E731
    return f(h, "E4C_hard_nomet"), f(s, "E4C_soft_nomet")


# Training rows and data table of each pair: the Met-excluded runs are trained on fewer rows from another table.
PAIR_DATA = {"main": {"rows": "r", "expanded": "e", "matrix": "p", "table": "t", "n": 100},
             "met_excluded": {"rows": "m", "expanded": "f", "matrix": "q", "table": "u", "n": 80}}


def fingerprint(arm="hard", pair="main", **over):
    """Synthetic training fingerprint in the runner schema. In SOFT, 1_fit_rows is the row list after the two-row
    expansion (different from HARD); in HARD it equals the original training rows."""
    d = PAIR_DATA[pair]
    fp = {"1_fit_rows_sha256": (d["rows"] if arm == "hard" else d["expanded"]) * 64,
          "1_n_fit_rows": d["n"] if arm == "hard" else d["n"] + 25,
          **R.FP_EXPECTED[arm], "3_features": ["speed_limit", "hour"],
          "4_preprocessor": {"factory": "src.data.preprocessing.build_preprocessor", "encoding": "ordinal",
                             "strategy": "S0", "repr_sha256": "c" * 64},
          "5_pre_fit_rows_sha256": d["rows"] * 64, "5_pre_fit_matrix_sha256": d["matrix"] * 64,
          "6_model_class": "HistGradientBoostingClassifier", "6_model_params": {"max_iter": 300, "learning_rate": 0.1},
          "7_seeds": {"model_random_state": 42, "undersample": None}, "8_early_stopping": False, "8_sampling": "natural",
          "9_data_sha256": d["table"] * 64, "9_versions": {"python": "3.12.10", "sklearn": "1.9.1", "numpy": "2.4.4"}}
    fp.update(over)
    fp["fingerprint_sha256"] = R.fingerprint_digest(fp)
    return fp


def F(arm, **over):
    """Field names start with a digit, so overrides are passed as a dictionary: F("soft", **{"6_model_params": {...}})."""
    return fingerprint(arm, **over)


def write_manifest(path, preds_path, arm, fp=None, drop=(), pair="main", **top):
    eid = pd.read_csv(preds_path, nrows=1)["experiment_id"].iat[0]
    f = fp if fp is not None else fingerprint(arm, pair)
    f = {k: v for k, v in f.items() if k not in drop}
    if drop and "fingerprint_sha256" in f:                     # field missing but digest consistent (missing evidence)
        f["fingerprint_sha256"] = R.fingerprint_digest(f)
    m = {"experiment_id": eid, "preds_sha256": e4._sha256(preds_path), "train_fingerprint": f, **top}
    path.write_text(json.dumps(m), encoding="utf-8")
    return str(path)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(e4, "N_BOOT", B_TEST)     # production mode with a small B (production seed unchanged)
    monkeypatch.setattr(R, "N_BOOT", B_TEST)
    monkeypatch.setattr(bt, "N_BOOT", B_TEST)     # production check of load_bootstrap
    h, s = make_preds(seed=0)
    hm, sm = met_pair(h, s)
    cp = tmp_path / "canonical.parquet"
    canon_pop(h).to_parquet(cp)
    pairs = {"main": {"hard_dev": write(h, tmp_path / "h.csv"), "soft_dev": write(s, tmp_path / "s.csv")},
             "met_excluded": {"hard_dev": write(hm, tmp_path / "hm.csv"), "soft_dev": write(sm, tmp_path / "sm.csv")}}
    for name, p in pairs.items():
        p["hard_manifest"] = write_manifest(tmp_path / f"{name}_h.json", p["hard_dev"], "hard", pair=name)
        p["soft_manifest"] = write_manifest(tmp_path / f"{name}_s.json", p["soft_dev"], "soft", pair=name)
    plan = {"label": "E4", "canonical": str(cp), "bootstrap_dir": str(tmp_path / "boot"), "out_dir": str(tmp_path / "out"),
            "pairs": pairs}
    return {"plan": plan, "dir": tmp_path, "h": h}


def plan_file(env, name="plan.json", **over):
    p = env["dir"] / name
    p.write_text(json.dumps({**env["plan"], **over}), encoding="utf-8")
    return str(p)


def run(env, **kw):
    plan = R.load_plan(plan_file(env, **{k: kw.pop(k) for k in list(kw) if k in ("pairs", "cells", "out_dir")}))
    return plan, R.run_plan(plan, **kw)


def out_csv(env, name):
    return pd.read_csv(env["dir"] / "out" / f"E4_summary_{name}.csv")


# --- full run and correctness ------------------------------------------------------------------------------------------

def test_full_run_gives_acceptance(env):
    """With every criterion evidenced (fingerprints match, Met pair present, production mode) the run is ACCEPTED,
    and the summary table equals analyze_label_sensitivity."""
    plan, m = run(env, make_bootstrap=True, acceptance=True)
    assert m["acceptance"]["result"] == "ACCEPTED" and m["status"] == "completed"
    assert set(m["acceptance"]["criteria"]) == {"not_synthetic", "main_cells", "secondary_cells", "met_excluded_pair",
                                                "fingerprints_main", "fingerprints_met_excluded", "pair_roles",
                                                "bootstrap", "technical"}
    assert {c["cell"] for c in m["cells"] if c["pair"] == "main"} == MAIN3 | SECONDARY
    assert {c["cell"] for c in m["cells"] if c["pair"] == "met_excluded"} == MAIN3
    comp = out_csv(env, "comparisons")
    s, _ = e4.analyze_label_sensitivity(plan["pairs"]["main"]["hard_dev"], plan["pairs"]["main"]["soft_dev"],
                                        R.bootstrap_path(plan, {"split": "seen_2025", "population": "all", "h1": False}),
                                        "seen_2025", canonical=plan["canonical"], population="all")
    r = comp[(comp.pair == "main") & (comp.cell == "seen_2025_all") & (comp.id == "primary_dbrier_uncal")].iloc[0]
    assert (r.delta, r.lo, r.hi) == pytest.approx(tuple(s["comparisons"][0][k] for k in ("delta", "lo", "hi")), abs=1e-14)
    out = env["dir"] / "out"
    assert (out / "main" / "plots" / "E4_main_seen_2025_h1_reliability.png").stat().st_size > 1000
    assert (out / "E4_summary_comparisons.png").exists()
    assert R.main([plan_file(env), "--acceptance-check", "--overwrite"]) == 0


# --- the Met-excluded pair is required for acceptance -------------------------------------------------------------------

def test_missing_met_pair_blocks_acceptance(env):
    pairs = {"main": env["plan"]["pairs"]["main"]}
    _, m = run(env, pairs=pairs, make_bootstrap=True)                        # a development run is allowed
    assert m["acceptance"]["result"] == "NOT ACCEPTED"
    assert m["acceptance"]["criteria"]["met_excluded_pair"]["status"] == R.S_NOEV
    assert m["acceptance"]["blocking"] == {"met_excluded_pair": R.S_NOEV}
    assert "fingerprints_met_excluded" not in m["acceptance"]["criteria"]


def test_acceptance_mode_stops_before_any_computation(env, tmp_path):
    pairs = {"main": env["plan"]["pairs"]["main"]}
    with pytest.raises(R.LabelExperimentValidationError, match="met_excluded_pair"):
        run(env, pairs=pairs, make_bootstrap=True, acceptance=True)
    assert not os.path.exists(env["plan"]["out_dir"]) and not os.path.exists(env["plan"]["bootstrap_dir"])
    assert not glob.glob(env["plan"]["out_dir"] + ".*")
    pairs = json.loads(json.dumps(env["plan"]["pairs"]))
    pairs["met_excluded"]["soft_manifest"] = str(tmp_path / "missing.json")
    assert R.main([plan_file(env, pairs=pairs), "--make-bootstrap"]) == 0     # development run: exit code 0
    with pytest.raises(R.LabelExperimentValidationError, match="fingerprints_met_excluded"):
        R.main([plan_file(env, pairs=pairs), "--acceptance-check", "--overwrite"])


def test_met_pair_missing_main_cell_is_missing_evidence(env):
    plan = {**env["plan"], "met_excluded_cells": [{"split": "val"}, {"split": "seen_2025"}]}
    p = env["dir"] / "pm.json"
    p.write_text(json.dumps(plan), encoding="utf-8")
    pre = R.precheck(R.load_plan(str(p)), False)
    assert pre["met_excluded_pair"]["status"] == R.S_NOEV and "seen_2025_h1" in pre["met_excluded_pair"]["detail"]


def test_acceptance_never_opens_2026_and_rejects_synthetic(env):
    with pytest.raises(e4.LockError):
        R.load_plan(plan_file(env, cells=[{"split": "val"}, {"split": "test_2026"}]))
    with pytest.raises(e4.LockError):
        R.load_plan(plan_file(env, pairs={**env["plan"]["pairs"], "main": {**env["plan"]["pairs"]["main"],
                                                                           "hard_final": "x.csv"}}))
    with pytest.raises(ValueError, match="synthetic"):
        R.run_plan(R.load_plan(plan_file(env)), synthetic=True, acceptance=True)


# --- training fingerprints: missing evidence kept apart from failure ---------------------------------------------------

def _run_fingerprint_check(env, tmp, arm_over=None, **kw):
    pair = dict(env["plan"]["pairs"]["main"])
    if arm_over:
        arm, kwargs = arm_over
        pair[f"{arm}_manifest"] = write_manifest(tmp / f"z_{arm}.json", pair[f"{arm}_dev"], arm, **kwargs)
    pair.update(kw)
    return R.check_fingerprints("main", pair, "reuse")


def test_missing_evidence_cases(env, tmp_path):
    assert _run_fingerprint_check(env, tmp_path, hard_manifest=None)["status"] == R.S_NOEV               # not given
    assert _run_fingerprint_check(env, tmp_path, soft_manifest=str(tmp_path / "none.json"))["status"] == R.S_NOEV
    v1 = tmp_path / "runner_v1.json"                                                       # manifest without the fields
    v1.write_text(json.dumps({"experiment_id": "E1_hgb_ref", "config_hash": "x", "seed_model": 42}))
    r = _run_fingerprint_check(env, tmp_path, hard_manifest=str(v1))
    assert r["status"] == R.S_NOEV and "train_fingerprint" in r["detail"] and "preds_sha256" in r["detail"]
    r = _run_fingerprint_check(env, tmp_path, ("soft", {"drop": ("6_model_params",)}))
    assert r["status"] == R.S_NOEV and "model_params" in r["detail"]


def test_matching_fingerprints_pass(env, tmp_path):
    r = _run_fingerprint_check(env, tmp_path)
    assert r["status"] == R.S_OK and "all train_fingerprint fields match" in r["detail"]
    pair = env["plan"]["pairs"]["met_excluded"]
    r = R.check_fingerprints("met_excluded", pair, "met")
    assert r["status"] == R.S_OK and "only the target differs" in r["detail"]


@pytest.mark.parametrize("arm,kwargs,msg", [
    ("soft", {"fp": F("soft", **{"6_model_params": {"max_iter": 200}})}, "model_params"),
    ("soft", {"fp": F("soft", **{"5_pre_fit_rows_sha256": "q" * 64})}, "5_pre_fit_rows_sha256"),
    ("soft", {"fp": F("soft", **{"5_pre_fit_matrix_sha256": "q" * 64})}, "5_pre_fit_matrix_sha256"),
    ("hard", {"fp": F("hard", **{"8_early_stopping": True})}, "early_stopping"),
    ("soft", {"fp": F("soft", **{"2_target": "y_raw", "2_weight_scheme": "none"})}, "target"),
    ("hard", {"fp": F("hard", **{"8_sampling": "undersample"})}, "sampling"),
    ("hard", {"fp": F("hard", **{"1_fit_rows_sha256": "u" * 64})}, "fit rows filtered or balanced"),
    ("soft", {"fp": {**F("soft"), "9_data_sha256": "z" * 64}}, "fingerprint_sha256 does not match the content"),
    ("hard", {"experiment_id": "other_run"}, "experiment_id"),
    ("soft", {"preds_sha256": "0" * 64}, "SHA-256"),
])
def test_fingerprint_verification_failures(env, tmp_path, arm, kwargs, msg):
    r = _run_fingerprint_check(env, tmp_path, (arm, kwargs))
    assert r["status"] == R.S_FAIL and msg in r["detail"]


def test_soft_fit_rows_differ_from_hard_without_failure(env, tmp_path):
    """1_fit_rows_sha256 is never compared across the arms (two-row expansion in SOFT); it is only required to exist."""
    fh = F("hard")
    fs = F("soft", **{"1_fit_rows_sha256": "x" * 64, "1_n_fit_rows": 999})
    assert fh["1_fit_rows_sha256"] != fs["1_fit_rows_sha256"]
    r = _run_fingerprint_check(env, tmp_path, ("soft", {"fp": fs}))
    assert r["status"] == R.S_OK


def test_failure_takes_precedence_over_missing_field(env, tmp_path):
    fp = {k: v for k, v in F("soft", **{"7_seeds": {"model_random_state": 7, "undersample": None}}).items()
          if k != "3_features"}
    r = _run_fingerprint_check(env, tmp_path, ("soft", {"fp": fp}))
    assert r["status"] == R.S_FAIL and "seeds" in r["detail"]


# --- period and leakage tags in every summary output ---------------------------------------------------------------------

def test_period_and_leakage_tags_in_all_exports(env):
    run(env, make_bootstrap=True)
    for name in ("comparisons", "arms"):
        d = out_csv(env, name)
        soft = d if name == "comparisons" else d[d.arm.str.startswith("soft")]
        for tag, split in (("val", "val"), ("seen_2025", "seen_2025"), ("seen_2025_h1", "seen_2025"), ("val_all", "val")):
            rows = soft[soft.cell == tag]
            assert len(rows) and (rows.leakage_tag == e4.LEAKAGE_TAG[split]).all(), (name, tag)
            assert (rows.period_status == e4.PERIOD_STATUS[split]).all()
            assert (rows.calibration_in_sample == (split == "val")).all()
    k = out_csv(env, "arms")
    assert (k[k.arm.str.startswith("hard")].leakage_tag == e4.HARD_LEAKAGE).all()
    md = (env["dir"] / "out" / "E4_summary.md").read_text(encoding="utf-8")
    for t in (R.PERIOD_SHORT["val"], R.PERIOD_SHORT["seen_2025"], e4.LEAKAGE_TAG["val"], e4.LEAKAGE_TAG["seen_2025"],
              e4.H1_NOTE):
        assert t in md
    assert md.count(R.PERIOD_SHORT["seen_2025"]) >= 3                                       # seen_2025 and _h1 rows
    foot = R.forest_footnote(out_csv(env, "comparisons"))
    assert e4.LEAKAGE_TAG["val"] in foot and e4.LEAKAGE_TAG["seen_2025"] in foot and e4.H1_NOTE in foot
    pc = pd.read_csv(env["dir"] / "out" / "main" / "preds_cal" / "E4_soft_platt_seen_2025_h1.csv")
    assert (pc.leakage_tag == e4.LEAKAGE_TAG["seen_2025"]).all()


# --- calibration parameters constant per arm -----------------------------------------------------------------------------

def test_calibration_constant_across_cells_and_recorded_once(env):
    _, m = run(env, make_bootstrap=True)
    cal = m["calibration"]
    assert set(cal) == {f"{e}/{k}" for e, k in [("E1_hgb_ref", "hard_platt"), ("E1_hgb_ref", "hard_intercept"),
                                                ("E4_soft", "soft_platt"), ("E4C_hard_nomet", "hard_platt"),
                                                ("E4C_hard_nomet", "hard_intercept"), ("E4C_soft_nomet", "soft_platt")]}
    n_val = len(e4.eval_rows(env["h"], "val"))
    assert all(v["n"] == n_val and v["fit_population"] == "val/concordant_ibrs/y_raw" for v in cal.values())


def test_inconsistent_calibration_detected():
    base = {"a": 0.1, "b": 1.0, "n": 10, "source_sha256": "x", "fit_population": "val/concordant_ibrs/y_raw"}
    R.calibration_consistency([("c1", {"E/hard_platt": base}), ("c2", {"E/hard_platt": dict(base)})])
    with pytest.raises(RuntimeError, match="differ between cells"):
        R.calibration_consistency([("c1", {"E/hard_platt": base}), ("c2", {"E/hard_platt": {**base, "a": 0.2}})])
    with pytest.raises(RuntimeError, match="calibration population"):
        R.calibration_consistency([("c1", {"E/hard_platt": {**base, "fit_population": "seen_2025/all"}})])


# --- an incomplete run never counts as completed -------------------------------------------------------------------------

def test_failed_run_never_becomes_result_and_old_result_kept(env, monkeypatch):
    plan, m1 = run(env, make_bootstrap=True)
    out = env["dir"] / "out"
    sha_old = hashlib.sha256((out / "E4_run_manifest.json").read_bytes()).hexdigest()
    orig, calls = e4.analyze_label_sensitivity, []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("injected failure")
        return orig(*a, **k)
    monkeypatch.setattr(e4, "analyze_label_sensitivity", flaky)
    with pytest.raises(RuntimeError, match="injected failure"):
        R.run_plan(plan, overwrite=True)
    assert hashlib.sha256((out / "E4_run_manifest.json").read_bytes()).hexdigest() == sha_old   # old result intact
    half = glob.glob(str(out) + ".incomplete-*")
    assert len(half) == 1 and not os.path.exists(str(out) + ".tmp")
    st = json.load(open(os.path.join(half[0], "RUN_STATUS.json"), encoding="utf-8"))
    assert st["status"] == "failed" and not glob.glob(os.path.join(half[0], "E4_run_manifest.json"))


def test_first_run_failure_leaves_no_result_dir(env, monkeypatch):
    monkeypatch.setattr(R, "calibration_consistency",
                        lambda _: (_ for _ in ()).throw(RuntimeError("calibration inconsistency")))
    with pytest.raises(RuntimeError, match="calibration inconsistency"):
        run(env, make_bootstrap=True)
    assert not os.path.exists(env["plan"]["out_dir"]) and len(glob.glob(env["plan"]["out_dir"] + ".incomplete-*")) == 1


def test_overwrite_moves_old_result_and_bootstrap_never_overwritten(env):
    plan, _ = run(env, make_bootstrap=True)
    p = R.bootstrap_path(plan, {"split": "val", "population": "concordant_ibrs", "h1": False})
    sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
    with pytest.raises(FileExistsError):
        R.run_plan(plan, make_bootstrap=True)
    m = R.run_plan(plan, make_bootstrap=True, overwrite=True)
    assert hashlib.sha256(open(p, "rb").read()).hexdigest() == sha
    assert set(m["bootstrap_status"].values()) == {"existing"}
    assert len(glob.glob(plan["out_dir"] + ".previous-*")) == 1 and m["status"] == "completed"


def test_output_guards(env):
    with pytest.raises(ValueError, match="bootstrap_dir cannot be inside out_dir"):
        R.load_plan(plan_file(env, bootstrap_dir=os.path.join(env["plan"]["out_dir"], "boot")))
    with pytest.raises(FileNotFoundError, match="shared bootstrap file missing"):
        run(env)
    assert not os.path.exists(env["plan"]["out_dir"])


# --- shared bootstrap integrity ------------------------------------------------------------------------------------------

def test_unverified_bootstrap_blocks_acceptance(env):
    _, m = run(env, make_bootstrap=True)
    b = m["acceptance"]["criteria"]["bootstrap"]
    assert b["status"] == R.S_OK and "generated in this run" in b["detail"]
    assert all(c["bootstrap_check"]["regenerated_equal"] for c in m["cells"])
    _, m = run(env, overwrite=True)                                          # files now exist
    assert m["acceptance"]["criteria"]["bootstrap"]["status"] == R.S_OK
    assert set(m["bootstrap_status"].values()) == {"existing"}
    assert R.bootstrap_criterion({"val": "existing"}, [])["status"] == R.S_FAIL
    cells = [{"bootstrap_check": {"regenerated_equal": True}}, {"bootstrap_check": {"regenerated_equal": False}}]
    assert R.bootstrap_criterion({"val": "existing"}, cells)["status"] == R.S_FAIL


def test_forged_bootstrap_stops_the_run(env):
    """A bootstrap file whose counts are not the declared (B, seed) stream stops the run before any output; nothing
    becomes the result and the earlier result is kept."""
    plan, _ = run(env, make_bootstrap=True)
    sha_old = hashlib.sha256((env["dir"] / "out" / "E4_run_manifest.json").read_bytes()).hexdigest()
    p = R.bootstrap_path(plan, {"split": "val", "population": "concordant_ibrs", "h1": False})
    ids = np.load(p, allow_pickle=False)["clusters"]
    other = bt.make_cluster_bootstrap(ids, B=B_TEST, seed=7)
    bt.save_bootstrap({**other, "seed": 20261128}, p)
    with pytest.raises(ValueError, match="differ from the counts regenerated"):
        R.run_plan(plan, overwrite=True)
    assert not glob.glob(plan["out_dir"] + ".incomplete-*") and not os.path.exists(plan["out_dir"] + ".tmp")
    assert hashlib.sha256((env["dir"] / "out" / "E4_run_manifest.json").read_bytes()).hexdigest() == sha_old


def test_met_pair_rows_must_match_main(env, tmp_path):
    """The Met pair uses the same evaluation rows as the main pair. The bootstrap file does not depend on row order:
    a Met file in another row order is accepted; if the row set differs (one evaluation row missing from both Met arms)
    the canonical check refuses it."""
    pairs = json.loads(json.dumps(env["plan"]["pairs"]))
    hm = pd.read_csv(pairs["met_excluded"]["hard_dev"]).sample(frac=1, random_state=0)
    pairs["met_excluded"]["hard_dev"] = write(hm, tmp_path / "hm2.csv")
    pairs["met_excluded"]["hard_manifest"] = write_manifest(tmp_path / "hm2.json", pairs["met_excluded"]["hard_dev"], "hard",
                                                            pair="met_excluded")
    run(env, pairs=pairs, make_bootstrap=True, out_dir=str(tmp_path / "out_order"))
    pairs = json.loads(json.dumps(env["plan"]["pairs"]))
    for arm in ("hard_dev", "soft_dev"):
        d = pd.read_csv(pairs["met_excluded"][arm])
        drop = d.index[(d.split == "seen_2025") & (d.cohort == "concordant_ibrs")][0]
        pairs["met_excluded"][arm] = write(d.drop(index=drop), tmp_path / f"m_missing_{arm}.csv")
    with pytest.raises(ValueError, match="differ from the canonical label set"):
        run(env, pairs=pairs, make_bootstrap=True, out_dir=str(tmp_path / "out_missing"))


def _roll_first_replicate(path):
    """Shift counts[0] by one collision: same row total, same collision list, same metadata file."""
    z = np.load(path, allow_pickle=False)
    counts, clusters = z["counts"].copy(), z["clusters"]
    z.close()
    counts[0] = np.roll(counts[0], 1)
    assert not np.array_equal(counts[0], np.load(path, allow_pickle=False)["counts"][0])
    np.savez_compressed(path, counts=counts, clusters=clusters)


@pytest.mark.parametrize("acceptance", [True, False])
def test_corrupt_late_bootstrap_stops_before_any_computation(env, monkeypatch, acceptance):
    """A corrupt bootstrap file of the last secondary cell is found before the first calibration, metric or output:
    zero calibration fits, zero metric evaluations, zero bootstrap deltas, zero cell summaries, no temporary folder."""
    plan, _ = run(env, make_bootstrap=True)
    sha_old = hashlib.sha256((env["dir"] / "out" / "E4_run_manifest.json").read_bytes()).hexdigest()
    p = R.bootstrap_path(plan, {"split": "seen_2025", "population": "all", "h1": False})
    meta = open(p + ".json", encoding="utf-8").read()
    _roll_first_replicate(p)
    assert open(p + ".json", encoding="utf-8").read() == meta
    calls = {"fit": 0, "evaluate": 0, "paired_delta": 0, "write_outputs": 0}

    def counted(name, fn):
        def wrapper(*a, **k):
            calls[name] += 1
            return fn(*a, **k)
        return wrapper
    for name, mod in (("fit", "fit_for_arm"), ("evaluate", "evaluate"), ("paired_delta", "paired_delta"),
                      ("write_outputs", "write_outputs")):
        monkeypatch.setattr(e4, mod, counted(name, getattr(e4, mod)))
    with pytest.raises(ValueError, match="differ from the counts regenerated"):
        R.run_plan(plan, overwrite=True, acceptance=acceptance)
    assert calls == {"fit": 0, "evaluate": 0, "paired_delta": 0, "write_outputs": 0}
    assert not glob.glob(plan["out_dir"] + ".incomplete-*") and not os.path.exists(plan["out_dir"] + ".tmp")
    assert hashlib.sha256((env["dir"] / "out" / "E4_run_manifest.json").read_bytes()).hexdigest() == sha_old


def test_bootstrap_files_are_verified_once_per_collision_set(env, monkeypatch):
    """Files shared by both pairs are loaded once when the collision sets are the same; missing files are still
    generated and existing files never overwritten."""
    plan = R.load_plan(plan_file(env))
    R.ensure_bootstraps(plan, plan["cells_by_pair"], make=True)
    loads = []
    orig = e4.load_bootstrap
    monkeypatch.setattr(e4, "load_bootstrap", lambda *a, **k: loads.append(a[0]) or orig(*a, **k))
    assert R.verify_bootstraps(plan, plan["cells_by_pair"]) == 7 and len(loads) == 7


# --- the two arm pairs are four different runs in their registered roles ---------------------------------------------

def _pairs(env):
    return json.loads(json.dumps(env["plan"]["pairs"]))


def _copy_pair(env, tmp_path, src, eid=None, fp_pair=None):
    """Copies of a pair's files under other paths; optionally a new experiment id (manifest rewritten)."""
    out = {}
    for arm in ("hard", "soft"):
        if eid:
            d = pd.read_csv(env["plan"]["pairs"][src][f"{arm}_dev"]).assign(experiment_id=f"{eid}_{arm}")
            out[f"{arm}_dev"] = write(d, tmp_path / f"copy_{src}_{arm}.csv")
        else:                                                   # byte copy
            c = tmp_path / f"copy_{src}_{arm}.csv"
            c.write_bytes(open(env["plan"]["pairs"][src][f"{arm}_dev"], "rb").read())
            out[f"{arm}_dev"] = str(c)
        if eid or fp_pair:
            out[f"{arm}_manifest"] = write_manifest(tmp_path / f"copy_{src}_{arm}.json", out[f"{arm}_dev"], arm,
                                                    pair=fp_pair or src)
        else:
            m = tmp_path / f"copy_{src}_{arm}.json"
            m.write_bytes(open(env["plan"]["pairs"][src][f"{arm}_manifest"], "rb").read())
            out[f"{arm}_manifest"] = str(m)
    return out


def _bad_pairs(env, tmp_path, case):
    pairs = _pairs(env)
    if case == "met_is_main":                                   # exact copy of the main pair entry (audit finding)
        pairs["met_excluded"] = dict(pairs["main"])
    elif case == "pairs_swapped":
        pairs["main"], pairs["met_excluded"] = pairs["met_excluded"], pairs["main"]
    elif case == "main_copied_to_other_paths":                  # same content, different paths
        pairs["met_excluded"] = _copy_pair(env, tmp_path, "main")
    elif case == "main_relabelled":                             # same training rows and table, new ids and files
        pairs["met_excluded"] = _copy_pair(env, tmp_path, "main", eid="E4C_relabelled", fp_pair="main")
    elif case == "hard_arm_reused":                             # main HARD also in the Met HARD slot
        pairs["met_excluded"]["hard_dev"] = pairs["main"]["hard_dev"]
        pairs["met_excluded"]["hard_manifest"] = pairs["main"]["hard_manifest"]
    elif case == "met_fingerprints_of_main":                    # the G10 synthetic example: Met runs claim main rows
        for arm in ("hard", "soft"):
            pairs["met_excluded"][f"{arm}_manifest"] = write_manifest(
                tmp_path / f"met_as_main_{arm}.json", pairs["met_excluded"][f"{arm}_dev"], arm, pair="main")
    elif case == "met_not_smaller":
        for arm in ("hard", "soft"):
            pairs["met_excluded"][f"{arm}_manifest"] = write_manifest(
                tmp_path / f"met_big_{arm}.json", pairs["met_excluded"][f"{arm}_dev"], arm,
                fp=F(arm, pair="met_excluded", **{"1_n_fit_rows": 100 if arm == "hard" else 125}))
    return pairs


@pytest.mark.parametrize("case,msg", [
    ("met_is_main", "same prediction file content"),
    ("pairs_swapped", "must have fewer"),
    ("main_copied_to_other_paths", "same prediction file content"),
    ("main_relabelled", "5_pre_fit_rows_sha256 is the same"),
    ("hard_arm_reused", "same prediction file content in main/hard and met_excluded/hard"),
    ("met_fingerprints_of_main", "9_data_sha256 is the same"),
    ("met_not_smaller", "must have fewer"),
])
def test_wrong_pair_roles_are_never_accepted(env, tmp_path, case, msg):
    pairs = _bad_pairs(env, tmp_path, case)
    plan = R.load_plan(plan_file(env, pairs=pairs))
    pre = R.precheck(plan, False)
    assert pre["pair_roles"]["status"] == R.S_FAIL and msg in pre["pair_roles"]["detail"], pre["pair_roles"]
    with pytest.raises(R.LabelExperimentValidationError, match="pair_roles"):
        R.run_plan(plan, make_bootstrap=True, acceptance=True)
    assert not os.path.exists(env["plan"]["out_dir"]) and not os.path.exists(env["plan"]["bootstrap_dir"])
    if case in ("met_is_main", "pairs_swapped"):
        m = R.run_plan(plan, make_bootstrap=True)                         # a development run stays NOT ACCEPTED
        assert m["acceptance"]["result"] == "NOT ACCEPTED" and m["acceptance"]["blocking"]["pair_roles"] == R.S_FAIL


def test_pair_roles_pass_without_comparing_soft_expansion(env, tmp_path):
    """Valid pairs pass. SOFT fit rows (two-row expansion) are not compared with HARD or across pairs (P14)."""
    pre = R.precheck(R.load_plan(plan_file(env)), False)
    assert pre["pair_roles"]["status"] == R.S_OK and "which rows were removed is not shown" in pre["pair_roles"]["detail"]
    pairs = _pairs(env)
    pairs["met_excluded"]["soft_manifest"] = write_manifest(
        tmp_path / "met_s_exp.json", pairs["met_excluded"]["soft_dev"], "soft",
        fp=F("soft", pair="met_excluded", **{"1_fit_rows_sha256": "e" * 64, "1_n_fit_rows": 125}))
    pre = R.precheck(R.load_plan(plan_file(env, pairs=pairs)), False)
    assert pre["pair_roles"]["status"] == R.S_OK and pre["fingerprints_met_excluded"]["status"] == R.S_OK


def test_pair_roles_need_the_four_manifests(env, tmp_path):
    pairs = _pairs(env)
    pairs["met_excluded"]["soft_manifest"] = str(tmp_path / "absent.json")
    assert R.precheck(R.load_plan(plan_file(env, pairs=pairs)), False)["pair_roles"]["status"] == R.S_NOEV
    pairs = _pairs(env)
    pairs["met_excluded"]["hard_manifest"] = write_manifest(tmp_path / "no_n.json", pairs["met_excluded"]["hard_dev"],
                                                            "hard", pair="met_excluded", drop=("1_n_fit_rows",))
    r = R.precheck(R.load_plan(plan_file(env, pairs=pairs)), False)["pair_roles"]
    assert r["status"] == R.S_NOEV and "met_excluded/hard: train_fingerprint.1_n_fit_rows" in r["detail"]


# --- reporting scope: every registered cell, in any order ---------------------------------------------------------------

ALL_CELLS = {R.eval_tag(R._norm_cell(c)): c for c in R.DEFAULT_CELLS}


@pytest.mark.parametrize("drop", sorted(ALL_CELLS))
def test_each_main_pair_cell_is_required(env, drop):
    cells = [c for t, c in ALL_CELLS.items() if t != drop]
    plan = R.load_plan(plan_file(env, cells=cells, met_excluded_cells=[ALL_CELLS[t] for t in sorted(MAIN3)]))
    pre = R.precheck(plan, False)
    crit = "main_cells" if drop in MAIN3 else "secondary_cells"
    assert pre[crit]["status"] == R.S_NOEV and drop in pre[crit]["detail"]
    with pytest.raises(R.LabelExperimentValidationError, match=crit):
        R.run_plan(plan, make_bootstrap=True, acceptance=True)


@pytest.mark.parametrize("drop", sorted(MAIN3))
def test_each_met_pair_cell_is_required(env, drop):
    plan = R.load_plan(plan_file(env, met_excluded_cells=[ALL_CELLS[t] for t in sorted(MAIN3) if t != drop]))
    pre = R.precheck(plan, False)
    assert pre["met_excluded_pair"]["status"] == R.S_NOEV and drop in pre["met_excluded_pair"]["detail"]
    with pytest.raises(R.LabelExperimentValidationError, match="met_excluded_pair"):
        R.run_plan(plan, make_bootstrap=True, acceptance=True)


def test_only_main_population_cells_are_not_accepted(env):
    """The audit case: cells limited to the three main-population cells."""
    plan = R.load_plan(plan_file(env, cells=[ALL_CELLS[t] for t in ("val", "seen_2025", "seen_2025_h1")]))
    with pytest.raises(R.LabelExperimentValidationError, match="secondary_cells"):
        R.run_plan(plan, make_bootstrap=True, acceptance=True)
    m = R.run_plan(plan, make_bootstrap=True)                             # a partial development run
    assert m["acceptance"]["result"] == "NOT ACCEPTED" and len(m["cells"]) == 6


def test_cell_order_is_free_and_scope_is_checked(env):
    cells = list(reversed(R.DEFAULT_CELLS))
    met = [ALL_CELLS[t] for t in ("seen_2025_h1", "val", "seen_2025")]
    _, m = run(env, cells=cells, make_bootstrap=True, acceptance=True)
    assert m["acceptance"]["result"] == "ACCEPTED"
    plan = R.load_plan(plan_file(env, cells=cells, met_excluded_cells=met))
    assert R.overall(R.precheck(plan, False))["result"] == "ACCEPTED"
    with pytest.raises(ValueError, match="repeated cell in met_excluded_cells"):
        R.load_plan(plan_file(env, met_excluded_cells=met + [{"split": "val"}]))
    with pytest.raises(ValueError, match="only contain concordant_ibrs cells"):
        R.load_plan(plan_file(env, met_excluded_cells=met + [{"split": "val", "population": "all"}]))
    with pytest.raises(ValueError, match="H1 subset is only for seen_2025"):
        R.load_plan(plan_file(env, cells=[{"split": "val", "h1": True}]))
    with pytest.raises(ValueError, match="unknown population"):
        R.load_plan(plan_file(env, cells=[{"split": "val", "population": "other"}]))
    extra = R.DEFAULT_CELLS + [{"split": "seen_2025", "h1": True, "population": "all"}]
    pre = R.precheck(R.load_plan(plan_file(env, cells=extra)), False)
    assert pre["secondary_cells"]["status"] == R.S_FAIL and "seen_2025_h1_all" in pre["secondary_cells"]["detail"]


# --- every row of a prediction file carries the run's identifier -------------------------------------------------------

@pytest.mark.parametrize("case", ["blank", "spaces", "other_id", "blank_outside_evaluation"])
def test_row_without_the_run_identifier_is_rejected(env, tmp_path, case):
    """The audit case: one experiment_id cell emptied in the main SOFT file (not the first row), manifest SHA updated."""
    pairs = _pairs(env)
    d = pd.read_csv(pairs["main"]["soft_dev"])
    if case == "blank_outside_evaluation":
        i = d.index[(d.split == "train")][5]
    else:
        i = d.index[(d.split == "val") & (d.cohort == "concordant_ibrs")][3]
    assert i != d.index[0]
    d["experiment_id"] = d["experiment_id"].astype(object)
    d.loc[i, "experiment_id"] = {"blank": None, "spaces": "   ", "other_id": "E4_other",
                                 "blank_outside_evaluation": None}[case]
    pairs["main"]["soft_dev"] = write(d, tmp_path / f"s_{case}.csv")
    pairs["main"]["soft_manifest"] = write_manifest(tmp_path / f"s_{case}.json", pairs["main"]["soft_dev"], "soft")
    with pytest.raises(ValueError, match="experiment_id"):
        e4.read_preds(pairs["main"]["soft_dev"])
    plan = R.load_plan(plan_file(env, pairs=pairs))
    r = R.precheck(plan, False)["fingerprints_main"]
    assert r["status"] == R.S_FAIL and "soft: prediction file rejected" in r["detail"]
    with pytest.raises(R.LabelExperimentValidationError, match="fingerprints_main"):
        R.run_plan(plan, make_bootstrap=True, acceptance=True)
    with pytest.raises(ValueError, match="experiment_id"):              # a development run stops as well
        R.run_plan(plan, make_bootstrap=True)
    for sha, status in ((None, R.S_FAIL), ("0" * 64, R.S_FAIL)):          # missing or wrong SHA: never passed
        m = json.load(open(pairs["main"]["soft_manifest"], encoding="utf-8"))
        if sha is None:
            m.pop("preds_sha256")
        else:
            m["preds_sha256"] = sha
        q = tmp_path / f"s_{case}_{sha}.json"
        q.write_text(json.dumps(m), encoding="utf-8")
        r = R.check_fingerprints("main", {**pairs["main"], "soft_manifest": str(q)}, "reuse")
        assert r["status"] == status and "prediction file rejected" in r["detail"]


# --- secondary populations: full reporting, descriptive status ----------------------------------------------------------

def test_secondary_cells_reported_in_full_as_descriptive(env):
    _, m = run(env, make_bootstrap=True)
    assert {c["cell"] for c in m["cells"]} == MAIN3 | SECONDARY
    comp, arms = out_csv(env, "comparisons"), out_csv(env, "arms")
    sec = comp[comp.cell.isin(SECONDARY)]
    assert len(sec) == 4 * len(SECONDARY)                                    # four comparisons per secondary cell
    assert set(sec.id) == set(R.COMP_ORDER) and sec[["delta", "lo", "hi"]].notna().all().all()
    assert (sec.status == R.SECONDARY_STATUS).all()
    sa = arms[arms.cell.isin(SECONDARY)]
    assert sa[["n", "pos_rate", "ap", "brier", "ece", "cal_slope", "threshold"]].notna().all().all()
    assert not comp[~comp.cell.isin(SECONDARY)].status.str.startswith("secondary").any()
    assert (comp[comp.pair == "met_excluded"].status.str.contains("Met excluded from the training rows only")).all()
    md = (env["dir"] / "out" / "E4_summary.md").read_text(encoding="utf-8")
    assert "## Secondary populations - " + R.SECONDARY_STATUS in md


def test_synthetic_run_is_never_accepted(env):
    m = R.run_plan(R.load_plan(plan_file(env)), make_bootstrap=True, synthetic=True)
    comp = out_csv(env, "comparisons")
    assert (comp[comp.cell.isin(SECONDARY)].status == R.SECONDARY_STATUS).all()
    assert m["acceptance"]["criteria"]["not_synthetic"]["status"] == R.S_FAIL
    assert m["acceptance"]["result"] == "NOT ACCEPTED"
    assert "SYNTHETIC" in (env["dir"] / "out" / "E4_summary.md").read_text(encoding="utf-8")


def test_plan_guards(env):
    base = env["plan"]
    with pytest.raises(ValueError, match="template"):
        R.load_plan(plan_file(env, status="template"))
    with pytest.raises(ValueError, match="pairs.main"):
        R.load_plan(plan_file(env, pairs={"met_excluded": base["pairs"]["met_excluded"]}))
    with pytest.raises(ValueError, match="unknown arm pair"):
        R.load_plan(plan_file(env, pairs={**base["pairs"], "other": base["pairs"]["main"]}))
    with pytest.raises(ValueError, match="repeated cell"):
        R.load_plan(plan_file(env, cells=[{"split": "val"}, {"split": "val"}]))
    with pytest.raises(ValueError, match="val or seen_2025"):
        R.load_plan(plan_file(env, cells=[{"split": "train"}]))
    with pytest.raises(ValueError, match="canonical label table .* is required"):   # canonical table required
        R.run_plan(R.load_plan(plan_file(env, canonical=None, cells=[{"split": "val"}])), make_bootstrap=True)


def test_plan_template_is_refused_and_matches_the_run_plan(tmp_path):
    """The template has the fields of the E4 run plan plus `status: template`, which load_plan refuses. With the
    placeholder paths filled in and `status` removed, it loads exactly like the run plan."""
    tpl_path = "configs/run_plans/label_sensitivity_plan_template.json"
    plan_path = "configs/run_plans/label_sensitivity_plan.json"
    with pytest.raises(ValueError, match="template"):
        R.load_plan(tpl_path)
    tpl, plan = (json.load(open(p, encoding="utf-8")) for p in (tpl_path, plan_path))
    assert all("<" in v for pair in tpl["pairs"].values() for v in pair.values())
    filled = {k: v for k, v in tpl.items() if k != "status"}
    filled["pairs"] = {name: {k: plan["pairs"][name][k] for k in pair} for name, pair in tpl["pairs"].items()}
    filled["description"] = plan["description"]
    assert filled == plan
    p = tmp_path / "filled.json"
    p.write_text(json.dumps(filled), encoding="utf-8")
    assert R.load_plan(str(p)) == R.load_plan(plan_path)


# --- training fingerprints with REAL runner manifests (synthetic table, not a model experiment) ------------------------

def test_train_fingerprints_with_real_runner_manifests(tmp_path, table_csv):
    """The runner writes HARD (y_raw) and SOFT (y_soft, two rows) HGB runs on the same table. The comparison finds the
    fields in the real schema and matches them; the manifest carries `preds_sha256`, so the result is passed. A removed
    field gives missing_evidence; a different model setting in SOFT fails."""
    from src.runner import run_experiment
    base = {"family": "hgb", "candidate_id": "hgb_lr005_l15", "strategy": "S0", "sampling": "natural"}
    mh = run_experiment({**base, "experiment_id": "E1_hgb_ref", "target": "y_raw"}, table_csv, tmp_path)
    ms = run_experiment({**base, "experiment_id": "E4_soft", "target": "y_soft"}, table_csv, tmp_path)
    assert mh["train_fingerprint"]["1_fit_rows_sha256"] != ms["train_fingerprint"]["1_fit_rows_sha256"]   # expansion
    pair = {"hard_dev": str(tmp_path / "preds" / "E1_hgb_ref.csv"), "soft_dev": str(tmp_path / "preds" / "E4_soft.csv"),
            "hard_manifest": str(tmp_path / "manifests" / "E1_hgb_ref.json"),
            "soft_manifest": str(tmp_path / "manifests" / "E4_soft.json")}
    for arm in ("hard", "soft"):                                    # manifest tied to the prediction file by its hash
        assert json.load(open(pair[f"{arm}_manifest"], encoding="utf-8"))["preds_sha256"] == e4._sha256(pair[f"{arm}_dev"])
    assert R.check_fingerprints("main", pair, "reuse")["status"] == R.S_OK
    m = json.load(open(pair["soft_manifest"], encoding="utf-8"))
    keep = dict(m)
    m.pop("preds_sha256")
    json.dump(m, open(pair["soft_manifest"], "w", encoding="utf-8"), ensure_ascii=False)
    r = R.check_fingerprints("main", pair, "reuse")
    assert r["status"] == R.S_NOEV and r["detail"].endswith("missing field: soft: preds_sha256")
    json.dump(keep, open(pair["soft_manifest"], "w", encoding="utf-8"), ensure_ascii=False)
    ms2 = run_experiment({**base, "experiment_id": "E4_soft", "target": "y_soft", "candidate_id": "hgb_lr01_l15"},
                         table_csv, tmp_path / "b")
    m = json.load(open(tmp_path / "b" / "manifests" / "E4_soft.json", encoding="utf-8"))
    json.dump(m, open(pair["soft_manifest"], "w", encoding="utf-8"), ensure_ascii=False)
    pair["soft_dev"] = str(tmp_path / "b" / "preds" / "E4_soft.csv")
    r = R.check_fingerprints("main", pair, "reuse")
    assert r["status"] == R.S_FAIL and "6_model_params" in r["detail"] and ms2["train_fingerprint"]


# --- bootstrap cell membership (input of make_bootstrap_cells.py) -------------------------------------------------------

def test_membership_file_matches_bootstrap_cells(env, tmp_path, monkeypatch):
    """The membership file writes the cell tags with run.eval_tag; make_bootstrap_cells writes from it the files
    run looks for, and they match the evaluation collision set in load_bootstrap (production mode, test B)."""
    from src.label_sensitivity import bootstrap_membership as U
    from src.evaluation import make_bootstrap_cells as MBC
    canon = pd.read_parquet(env["plan"]["canonical"]).assign(
        first_half=lambda d: d.get("first_half", pd.Series(True, index=d.index)))
    out, counts = U.build_membership(canon)
    assert list(out.columns) == U.OUT_COLS
    assert [c["cell"] for c in counts] == [R.eval_tag(R._norm_cell(c)) for c in R.DEFAULT_CELLS]
    for c in counts:
        ref = e4.membership(canon, c["split"], c["population"], c["h1"])
        assert c["n"] == len(ref) == (out.cell == c["cell"]).sum()
    with pytest.raises(e4.LockError):
        U.build_membership(canon, cells=[{"split": "test_2026"}])
    p = tmp_path / "membership.parquet"
    out.to_parquet(p, index=False)
    monkeypatch.setattr(MBC, "N_BOOT", B_TEST)                     # small B for the test (production seed)
    MBC.main(str(p), str(tmp_path / "boot"))
    for c in R.DEFAULT_CELLS[:2]:
        cell = R._norm_cell(c)
        ids = e4.membership(canon, cell["split"], cell["population"], cell["h1"])["collision_index"].to_numpy()
        bs = bt.load_bootstrap(R.bootstrap_path({"bootstrap_dir": str(tmp_path / "boot")}, cell), ids)
        assert bs["B"] == B_TEST and bs["cell"] == R.eval_tag(cell)
