"""Final-test runs and the E4 2026 analysis under the release integrity record (B) and a sealed reproduction record (D).

One synthetic example is built the way the release is used: setup -> development runs -> B -> setup -> final-test
runs of the four E4 arms. The development evidence of the Met-excluded HARD arm is missing in B, as in the delivered
results, so that pair must stop while the main pair runs. Small decision trees stand in for the recorded models.
"""
import json
import os
import shutil

import pandas as pd
import pytest

from src import runner
from src.label_sensitivity import final_test as R
from src.label_sensitivity import analysis as e4
from src.final_test import access
from src.final_test import integrity as I
from src.labels import target_cohort_split
from src.runner import run_experiment
from tests import final_test_fixtures as F
from tests import synthetic_raw_data as RAW

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TRAIN_ROWS = sum(sum(v) for y, v in F.SMALL_COHORTS.items() if y <= 2023)
MAIN = I.E4_PAIRS["main"]
MET = I.E4_PAIRS["met_excluded"]


@pytest.fixture(scope="module", autouse=True)
def small_label_constants():
    mp = pytest.MonkeyPatch()
    mp.setattr(target_cohort_split, "EXPECTED_COHORTS", F.SMALL_COHORTS)
    mp.setattr(target_cohort_split, "EXPECTED_TRAIN_ROWS", TRAIN_ROWS)
    mp.setattr(target_cohort_split, "EXPECTED_TWO_ROW_TRAIN", F.SMALL_TWO_ROW_TRAIN)
    yield
    mp.undo()


@pytest.fixture(scope="module")
def ex(tmp_path_factory):
    base = str(tmp_path_factory.mktemp("release"))
    guide, dev, test = RAW.write_raw_files(os.path.join(base, "raw"), F.SMALL_COHORTS, F.SMALL_TWO_ROW_TRAIN,
                                           F.SMALL_COHORTS_2026)
    return F.build_release_example(base, I.raw_input_paths(guide, dev, test), guide, dev, test, ROOT,
                                   missing_dev=(MET["hard"],))


def _log(folder, name=access.RUNNER_LOG):
    p = os.path.join(folder, name)
    return [json.loads(x) for x in open(p, encoding="utf-8")] if os.path.exists(p) else []


def _final(ex, eid, out, **cfg_changes):
    return run_experiment({**ex["final_cfg"][eid], **cfg_changes}, ex["test_table"], str(out), mode="final_test",
                          integrity_record=ex["record"], run_root=ex["run_root"])


# --- runner -------------------------------------------------------------------------------------------------------

def test_final_test_runs_are_logged_and_bound_to_the_records(ex):
    rec = I.load_integrity_record(ex["record"])
    d_sha = I.sha256_file(os.path.join(ex["run_root"], I.REPRODUCTION_RECORD_FILE))
    lines = _log(ex["final_dir"])
    assert [l["event"] for l in lines] == ["access", "completed"] * 4
    assert {(l["integrity_record_sha256"], l["reproduction_record_sha256"]) for l in lines} == {(rec.sha256, d_sha)}
    for eid in F.E4_ARM_CONFIGS:
        m = json.load(open(os.path.join(ex["final_dir"], "manifests", f"{eid}.json"), encoding="utf-8"))
        done = [l for l in lines if l["event"] == "completed" and l["experiment_id"] == eid]
        assert done[0]["preds_sha256"] == m["preds_sha256"] == I.sha256_file(
            os.path.join(ex["final_dir"], "preds", f"{eid}.csv"))
        assert m["integrity_record_sha256"] == rec.sha256 and m["reproduction_record_sha256"] == d_sha
        assert m["model_sha256"] == ex["dev"][eid]["model_sha256"]
        assert m["metrics"]["test_2026"]["threshold"] == pytest.approx(ex["final_cfg"][eid]["frozen_threshold"])
    runs = pd.read_csv(os.path.join(ex["final_dir"], "runs.csv"))
    assert (runs["mode"] == "final_test").sum() == 4
    assert not os.path.exists(os.path.join(ex["final_dir"], access.LOCK_FILE))


def test_a_config_runs_once(ex):
    before = open(os.path.join(ex["final_dir"], access.RUNNER_LOG), "rb").read()
    with pytest.raises(I.FinalTestIntegrityError, match="already been started .*state: completed"):
        _final(ex, MAIN["hard"], ex["final_dir"])
    assert open(os.path.join(ex["final_dir"], access.RUNNER_LOG), "rb").read() == before


def _changed_copy(src, dst, edit):
    shutil.copyfile(src, dst)
    with open(dst, "ab") as f:
        f.write(edit)
    return str(dst)


@pytest.mark.parametrize("case", ["no records", "not in scope", "threshold", "model", "test table", "changed D file",
                                  "changed code"])
def test_a_failed_precheck_leaves_no_trace(ex, tmp_path, monkeypatch, case):
    eid, out = MAIN["hard"], tmp_path / "out"
    kw = {"integrity_record": ex["record"], "run_root": ex["run_root"]}
    cfg = dict(ex["final_cfg"][eid])
    data = ex["test_table"]
    if case == "no records":
        kw = {}
    elif case == "not in scope":
        cfg["experiment_id"] = "E2_hgb_S2_other"
    elif case == "threshold":
        cfg["frozen_threshold"] += 2e-12
    elif case == "model":
        cfg["model_path"] = _changed_copy(cfg["model_path"], tmp_path / "m.joblib", b"\0")
    elif case == "test table":
        data = _changed_copy(data, tmp_path / "t.parquet", b"\0")
    elif case == "changed D file":
        run = tmp_path / "run"
        shutil.copytree(ex["run_root"], run)
        with open(I.derived_path(str(run), "test_canonical"), "ab") as f:
            f.write(b"\0")
        kw["run_root"] = str(run)
    else:
        code = tmp_path / "code"
        for rel in I.FINAL_TEST_CODE:
            (code / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(os.path.join(ROOT, rel), code / rel)
        with open(code / "src" / "evaluation" / "metrics.py", "a") as f:
            f.write("\n")
        monkeypatch.setattr(runner, "REPO_ROOT", str(code))
    with pytest.raises(I.FinalTestIntegrityError):
        run_experiment(cfg, data, str(out), mode="final_test", **kw)
    assert not out.exists() or not os.listdir(out)


def test_threshold_within_tolerance_is_accepted(ex, tmp_path):
    eid = MAIN["hard"]
    m = _final(ex, eid, tmp_path / "out", frozen_threshold=ex["final_cfg"][eid]["frozen_threshold"] + 5e-13)
    assert [l["event"] for l in _log(tmp_path / "out")] == ["access", "completed"]
    assert m["metrics"]["test_2026"]["n"] > 0


def test_failure_after_access_is_logged_and_does_not_block_other_configs(ex, tmp_path, monkeypatch):
    out = tmp_path / "out"
    real = runner.evaluate
    monkeypatch.setattr(runner, "evaluate", lambda *a, **k: (_ for _ in ()).throw(MemoryError("synthetic failure")))
    with pytest.raises(MemoryError):
        _final(ex, MAIN["hard"], out)
    lines = _log(out)
    assert [l["event"] for l in lines] == ["access", "failed"] and "synthetic failure" in lines[1]["error"]
    assert all(".incomplete-" in f for f in os.listdir(out / "preds"))       # a trace, never a published file
    assert not (out / "manifests").exists() and not (out / "runs.csv").exists()
    monkeypatch.setattr(runner, "evaluate", real)
    with pytest.raises(I.FinalTestIntegrityError, match="state: failed"):
        _final(ex, MAIN["hard"], out)
    _final(ex, MAIN["soft"], out)
    assert [l["event"] for l in _log(out)] == ["access", "failed", "access", "completed"]


def test_an_unfinished_run_blocks_its_config_and_a_held_lock_is_never_removed(ex, tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    rec = I.load_integrity_record(ex["record"])
    d_sha = I.sha256_file(os.path.join(ex["run_root"], I.REPRODUCTION_RECORD_FILE))
    cfg = ex["final_cfg"][MAIN["hard"]]
    # another process has written its access line and is still running
    access.append_line(str(out / access.RUNNER_LOG), {
        "config_hash": runner.config_hash(cfg), "experiment_id": cfg["experiment_id"], "event": "access",
        "integrity_record_sha256": rec.sha256, "reproduction_record_sha256": d_sha, "time": access.now()})
    with pytest.raises(I.FinalTestIntegrityError, match="state: unfinished"):
        _final(ex, MAIN["hard"], out)
    (out / access.LOCK_FILE).write_text("pid 1")
    monkeypatch.setattr(access, "LOCK_WAIT_SECONDS", 0.2)
    with pytest.raises(I.FinalTestIntegrityError, match="not removed automatically"):
        _final(ex, MAIN["soft"], out)
    assert (out / access.LOCK_FILE).read_text() == "pid 1"
    assert len(_log(out)) == 1


@pytest.mark.parametrize("case", ["results without a log", "runs.csv row without completion", "foreign log"])
def test_a_folder_with_partial_or_foreign_results_is_refused(ex, tmp_path, case):
    out = tmp_path / "out"
    shutil.copytree(ex["final_dir"], out)
    log = out / access.RUNNER_LOG
    lines = log.read_text(encoding="utf-8").splitlines()
    if case == "results without a log":
        log.unlink()
    elif case == "runs.csv row without completion":
        log.write_text("\n".join(l for l in lines if not ('"completed"' in l and MAIN["soft"] in l)) + "\n",
                       encoding="utf-8")
    else:
        log.write_text(lines[0].replace('"reproduction_record_sha256": "', '"reproduction_record_sha256": "0') + "\n",
                       encoding="utf-8")
    first = json.loads(lines[0])
    new = {"config_hash": "f" * 16, "experiment_id": "E_new", "integrity_record_sha256": first["integrity_record_sha256"],
           "reproduction_record_sha256": first["reproduction_record_sha256"]}
    with pytest.raises(I.FinalTestIntegrityError):
        runner._check_final_test_folder(str(out), str(log), new)


def test_a_complete_folder_accepts_a_new_config(ex, tmp_path):
    first = _log(ex["final_dir"])[0]
    new = {"config_hash": "f" * 16, "experiment_id": "E_new", "integrity_record_sha256": first["integrity_record_sha256"],
           "reproduction_record_sha256": first["reproduction_record_sha256"]}
    runner._check_final_test_folder(ex["final_dir"], os.path.join(ex["final_dir"], access.RUNNER_LOG), new)


# --- E4 ------------------------------------------------------------------------------------------------------------

def _plan(ex, out):
    return F.e4_plan(ex, out)


def test_main_pair_is_accepted_and_logged(ex, tmp_path):
    summary, chk, out = R.run_pair(_plan(ex, tmp_path / "e4"), "main", "main-1")
    assert chk["accepted"] and out.endswith(os.path.join("main", "main-1"))
    assert {k: r["ok"] for k, r in chk["calibration"].items()} == dict.fromkeys(R.CALIBRATION_KEYS, True)
    lines = _log(tmp_path / "e4", access.E4_LOG)
    assert [l["event"] for l in lines] == ["access", "accepted"]
    assert summary["final_test"]["access_time"] == lines[0]["time"]
    assert summary["eval_split"] == "test_2026" and summary["experiment_ids"] == MAIN
    assert "DfT" in summary["leakage_tag"] and "2004-2025" in summary["leakage_tag"]
    with pytest.raises(I.FinalTestIntegrityError, match="already exists"):
        R.run_pair(_plan(ex, tmp_path / "e4"), "main", "main-1")
    assert len(_log(tmp_path / "e4", access.E4_LOG)) == 2


def test_missing_development_evidence_stops_only_its_pair(ex, tmp_path):
    plan = _plan(ex, tmp_path / "e4")
    with pytest.raises(I.FinalTestIntegrityError, match=f"development evidence is missing for {MET['hard']}"):
        R.run_pair(plan, "met_excluded", "met-1")
    assert _log(tmp_path / "e4", access.E4_LOG) == []
    assert R.run_pair(plan, "main", "main-1")[1]["accepted"]


@pytest.mark.parametrize("case", ["final preds changed", "no completed run", "dev preds not recorded",
                                  "other bootstrap"])
def test_provenance_problems_stop_before_the_access_line(ex, tmp_path, case):
    plan = _plan(ex, tmp_path / "e4")
    final = tmp_path / "final"
    shutil.copytree(ex["final_dir"], final)
    plan["pairs"]["main"]["final_runs"] = {"hard": str(final), "soft": str(final)}
    if case == "final preds changed":
        with open(final / "preds" / f"{MAIN['soft']}.csv", "a") as f:
            f.write("\n")
    elif case == "no completed run":
        log = final / access.RUNNER_LOG
        log.write_text("".join(l for l in open(log, encoding="utf-8")
                               if not ('"completed"' in l and MAIN["hard"] in l)), encoding="utf-8")
    elif case == "dev preds not recorded":
        plan["pairs"]["main"]["hard_dev"] = _changed_copy(plan["pairs"]["main"]["hard_dev"], tmp_path / "h.csv", b"")
        pd.read_csv(plan["pairs"]["main"]["hard_dev"]).iloc[::-1].to_csv(plan["pairs"]["main"]["hard_dev"], index=False)
    else:
        R.build_bootstrap(I.derived_path(ex["run_root"], "test_canonical"), tmp_path / "b.npz", B=1000, seed=1)
        bs = str(tmp_path / "b.npz")
        with pytest.raises(I.FinalTestIntegrityError, match="bootstrap"):
            e4.analyze_label_sensitivity(
                plan["pairs"]["main"]["hard_dev"], plan["pairs"]["main"]["soft_dev"], bs, "test_2026",
                hard_eval=str(final / "preds" / f"{MAIN['hard']}.csv"),
                soft_eval=str(final / "preds" / f"{MAIN['soft']}.csv"),
                canonical=I.derived_path(ex["run_root"], "dev_canonical_populations"),
                integrity_record=ex["record"], run_root=ex["run_root"], pair="main",
                final_manifests={a: str(final / "manifests" / f"{MAIN[a]}.json") for a in MAIN},
                access_log=str(tmp_path / "e4" / access.E4_LOG), analysis_id="x-1")
        assert _log(tmp_path / "e4", access.E4_LOG) == []
        return
    with pytest.raises((I.FinalTestIntegrityError, e4.LockError)):
        R.run_pair(plan, "main", "x-1")
    assert _log(tmp_path / "e4", access.E4_LOG) == []


def test_failure_after_access_keeps_its_traces(ex, tmp_path, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("synthetic failure")
    monkeypatch.setattr(e4, "write_outputs", broken)
    with pytest.raises(RuntimeError):
        R.run_pair(_plan(ex, tmp_path / "e4"), "main", "main-1")
    assert [l["event"] for l in _log(tmp_path / "e4", access.E4_LOG)] == ["access", "failed"]
    assert (tmp_path / "e4" / "main" / "main-1.tmp").is_dir()
    with pytest.raises(I.FinalTestIntegrityError, match="already exists"):
        R.run_pair(_plan(ex, tmp_path / "e4"), "main", "main-1")


def test_failed_post_checks_are_not_accepted(ex, tmp_path, monkeypatch):
    real = R.post_checks
    monkeypatch.setattr(R, "post_checks", lambda path, rec, pair, sha: real(path, rec, pair, "0" * 64))
    _, chk, out = R.run_pair(_plan(ex, tmp_path / "e4"), "main", "main-1")
    assert not chk["accepted"] and out.endswith("main-1.not_accepted")
    assert [l["event"] for l in _log(tmp_path / "e4", access.E4_LOG)] == ["access", "not_accepted"]


# --- post-checks on written summaries, both pairs ------------------------------------------------------------------

def _summary_text(ex, pair, edit=None):
    rec = I.load_integrity_record(ex["record"])
    cal = {k: {"method": k.split("_")[1], "a": v["a"], "b": v["b"], "n": v["n"], "arm": v["experiment_id"],
               "source_sha256": v["source_sha256"], "fit_population": v["fit_population"]}
           for k, v in rec.data["e4_calibration"][pair].items()}
    d = I.load_strict_json(os.path.join(ex["run_root"], I.REPRODUCTION_RECORD_FILE), "D")[0]
    s = {"experiment_ids": I.E4_PAIRS[pair], "calibration": cal,
         "final_test": {"canonical_test_sha256": d["derived_files"]["test_canonical"]["sha256"]}}
    if edit:
        edit(s)
    return json.dumps(s), rec, d["derived_files"]["test_canonical"]["sha256"]


def _drop(*keys):
    return lambda s: [s["calibration"].pop(k) for k in keys]


def _shift(by):
    return lambda s: s["calibration"]["soft_platt"].update(a=s["calibration"]["soft_platt"]["a"] + by)


POST_CASES = {
    "valid": (None, True),
    "0/3": (_drop(*R.CALIBRATION_KEYS), False),
    "2/3": (_drop("hard_intercept"), False),
    "extra": (lambda s: s["calibration"].update(soft_intercept=dict(s["calibration"]["hard_intercept"])), False),
    "not finite": (lambda s: s["calibration"]["hard_platt"].update(b=float("nan")), False),
    "bool": (lambda s: s["calibration"]["hard_platt"].update(b=True), False),
    "diff 5e-13": (_shift(5e-13), True),
    "diff 1e-12": (_shift(1e-12), False),
    "wrong canonical": (lambda s: s["final_test"].update(canonical_test_sha256="0" * 64), False),
    "other arm": (lambda s: s["calibration"]["hard_platt"].update(arm="E1_lr_baseline"), False),
}


@pytest.mark.parametrize("pair", sorted(I.E4_PAIRS))
@pytest.mark.parametrize("case", sorted(POST_CASES))
def test_post_checks(ex, tmp_path, pair, case):
    edit, accepted = POST_CASES[case]
    text, rec, canon = _summary_text(ex, pair, edit)
    p = tmp_path / "s.json"
    p.write_text(text, encoding="utf-8")
    assert R.post_checks(str(p), rec, pair, canon)["accepted"] is accepted


@pytest.mark.parametrize("pair", sorted(I.E4_PAIRS))
def test_post_checks_refuse_a_repeated_key(ex, tmp_path, pair):
    text, rec, canon = _summary_text(ex, pair)
    key = '"hard_intercept": '
    i = text.index(key)
    j = text.index("}", i) + 1
    p = tmp_path / "s.json"
    p.write_text(text[:j] + ", " + text[i:j] + text[j:], encoding="utf-8")
    chk = R.post_checks(str(p), rec, pair, canon)
    assert not chk["accepted"] and "repeated key" in chk["problems"][0]
