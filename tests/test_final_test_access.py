"""Hold-out protections of the E4 2026 analysis under the release integrity record (B) and a sealed run root (D).

Uses the shared synthetic release example of `final_test_fixtures` (setup -> development runs -> B -> setup ->
final-test runs), here with development evidence for all four E4 arms. The checks of the records themselves (loading
B, sealing D, scope, threshold, runner folder states) are tested in `test_final_test_integrity.py`,
`test_final_test_setup.py` and `test_final_test_runs.py`; this module keeps the scientific protections of the E4
analysis that those modules do not repeat:
  - development and final-test prediction files are never mixed with the other period;
  - a final-test manifest whose config, model, test table, records or predictions changed is refused before any 2026
    value is read and before the access line;
  - the E4 access line is on disk before the first target or prediction value of 2026 is read;
  - evaluation rows match the canonical label set and y_ref equals the canonical y_raw;
  - an end line of the E4 log closes only the access line written by the same call.
"""
import json
import os
import shutil

import pandas as pd
import pytest

from src.label_sensitivity import final_test as R
from src.label_sensitivity import analysis as e4
from src.final_test import access
from src.final_test import integrity as I
from src.labels import target_cohort_split
from src.runner import config_hash
from tests import final_test_fixtures as F
from tests import synthetic_raw_data as RAW

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TRAIN_ROWS = sum(sum(v) for y, v in F.SMALL_COHORTS.items() if y <= 2023)
MAIN = I.E4_PAIRS["main"]
META_COLUMNS = (["split"], ["split", "experiment_id"])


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
    base = str(tmp_path_factory.mktemp("release_all_arms"))
    guide, dev, test = RAW.write_raw_files(os.path.join(base, "raw"), F.SMALL_COHORTS, F.SMALL_TWO_ROW_TRAIN,
                                           F.SMALL_COHORTS_2026)
    out = F.build_release_example(base, I.raw_input_paths(guide, dev, test), guide, dev, test, ROOT)
    out["dev_canonical"] = pd.read_parquet(I.derived_path(out["run_root"], "dev_canonical_populations"))
    return out


def _final_paths(final_dir, kind):
    ext = "json" if kind == "manifests" else "csv"
    return {arm: os.path.join(str(final_dir), kind, f"{MAIN[arm]}.{ext}") for arm in MAIN}


def kw(ex, tmp_path, final_dir=None, **over):
    """Arguments of a direct test_2026 call for the main pair; every test has its own E4 access log."""
    final_dir = final_dir or ex["final_dir"]
    preds = _final_paths(final_dir, "preds")
    k = dict(hard_eval=preds["hard"], soft_eval=preds["soft"], canonical=ex["dev_canonical"],
             integrity_record=ex["record"], run_root=ex["run_root"], pair="main",
             final_manifests=_final_paths(final_dir, "manifests"),
             access_log=str(tmp_path / "e4" / access.E4_LOG), analysis_id="a-1")
    k.update(over)
    return k


def go(ex, tmp_path, hard_dev=None, final_dir=None, **over):
    return e4.analyze_label_sensitivity(hard_dev or ex["dev_preds"][MAIN["hard"]], ex["dev_preds"][MAIN["soft"]],
                                        I.derived_path(ex["run_root"], "test_bootstrap_npz"), "test_2026",
                                        **kw(ex, tmp_path, final_dir, **over))


def log_events(path):
    return [json.loads(x)["event"] for x in open(path, encoding="utf-8")] if os.path.exists(path) else []


def spy_reads(monkeypatch):
    """Records every _read_any call as (absolute path, columns)."""
    calls, orig = [], e4._read_any

    def read(p, usecols=None):
        calls.append((os.path.abspath(str(p)), usecols))
        return orig(p, usecols)
    monkeypatch.setattr(e4, "_read_any", read)
    return calls


def values_of_2026(calls, ex, final_dir=None):
    """Reads of 2026 targets or predictions: the final-test prediction files and D's 2026 canonical table, beyond the
    metadata columns."""
    files = {os.path.abspath(p) for p in _final_paths(final_dir or ex["final_dir"], "preds").values()}
    files.add(os.path.abspath(I.derived_path(ex["run_root"], "test_canonical")))
    return [c for c in calls if c[0] in files and c[1] not in META_COLUMNS]


# --- mixed development / test periods ------------------------------------------------------------------------------

def _mixed(tmp_path, name, *frames):
    p = tmp_path / name
    pd.concat(frames).to_csv(p, index=False)
    return str(p)


def test_a_development_file_with_2026_rows_is_refused(ex, tmp_path, monkeypatch):
    dev = pd.read_csv(ex["dev_preds"][MAIN["hard"]])
    mixed = _mixed(tmp_path, f"{MAIN['hard']}.csv", dev, pd.read_csv(_final_paths(ex["final_dir"], "preds")["hard"]).head(5))
    calls = spy_reads(monkeypatch)
    with pytest.raises(e4.LockError, match="development prediction file contains test_2026"):
        go(ex, tmp_path, hard_dev=mixed)
    with pytest.raises(e4.LockError, match="development prediction file contains test_2026"):
        e4.analyze_label_sensitivity(mixed, ex["dev_preds"][MAIN["soft"]], "unused.npz", "val",
                                     canonical=ex["dev_canonical"])
    assert values_of_2026(calls, ex) == [] and not os.path.exists(tmp_path / "e4" / access.E4_LOG)


def test_final_test_files_contain_only_2026_and_stay_out_of_development_cells(ex, tmp_path):
    preds = _final_paths(ex["final_dir"], "preds")
    mixed = _mixed(tmp_path, "mixed_final.csv", pd.read_csv(preds["hard"]),
                   pd.read_csv(ex["dev_preds"][MAIN["hard"]]).head(5))
    with pytest.raises(e4.LockError, match="must contain only test_2026"):
        go(ex, tmp_path, hard_eval=mixed)
    with pytest.raises(e4.LockError, match="a file with test_2026 rows cannot be used"):
        e4.analyze_label_sensitivity(ex["dev_preds"][MAIN["hard"]], ex["dev_preds"][MAIN["soft"]], "unused.npz", "val",
                                     hard_eval=preds["hard"], soft_eval=preds["soft"], canonical=ex["dev_canonical"])
    with pytest.raises(ValueError, match="needs the final-test prediction files"):
        go(ex, tmp_path, hard_eval=None, soft_eval=None)
    with pytest.raises(ValueError, match="given only for test_2026"):
        e4.analyze_label_sensitivity(ex["dev_preds"][MAIN["hard"]], ex["dev_preds"][MAIN["soft"]], "unused.npz", "val",
                                     canonical=ex["dev_canonical"], integrity_record=ex["record"])
    t26 = pd.read_parquet(I.derived_path(ex["run_root"], "test_canonical"))
    with pytest.raises(e4.LockError, match="canonical table contains test_2026 rows"):
        e4.load_canonical(pd.concat([ex["dev_canonical"], t26[ex["dev_canonical"].columns.intersection(t26.columns)]]))
    assert not os.path.exists(tmp_path / "e4" / access.E4_LOG)


# --- changed final-test manifests and records: refused before values and access -----------------------------------

def _edit_manifest(ex, tmp_path, fn, arm="soft"):
    final = tmp_path / "final"
    shutil.copytree(ex["final_dir"], final)
    p = _final_paths(final, "manifests")[arm]
    d = json.load(open(p, encoding="utf-8"))
    fn(d)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    return final


def _not_in_scope(d):
    d["config"]["candidate_id"] = "dt_d4_l100"
    d["config_hash"] = config_hash(d["config"])


MANIFEST_CASES = {
    "config changed, hash kept": (lambda d: d["config"].update(candidate_id="dt_d4_l100"), "hash of its config"),
    "config not in scope": (_not_in_scope, "not in the final-test scope"),
    "other test table": (lambda d: d.update(data_sha256="b" * 64), "2026 test table of the reproduction record"),
    "other model": (lambda d: d.update(model_sha256="c" * 64), "not the recorded model"),
    "other records": (lambda d: d.update(integrity_record_sha256="e" * 64), "another integrity or reproduction"),
    "preds hash changed": (lambda d: d.update(preds_sha256="d" * 64), "differs from the manifest's preds_sha256"),
    "preds hash missing": (lambda d: d.pop("preds_sha256"), "differs from the manifest's preds_sha256"),
    "development run": (lambda d: d.update(mode="dev"), "not the final-test run"),
    "other experiment": (lambda d: d.update(experiment_id="E2_other"), "not the final-test run"),
    "edited after completion": (lambda d: d.update(timestamp="2026-01-01T00:00:00"), "files of the completed run"),
}


@pytest.mark.parametrize("case", sorted(MANIFEST_CASES))
def test_a_changed_final_test_manifest_is_refused_before_values(ex, tmp_path, monkeypatch, case):
    fn, msg = MANIFEST_CASES[case]
    final = _edit_manifest(ex, tmp_path, fn)
    calls = spy_reads(monkeypatch)
    with pytest.raises(I.FinalTestIntegrityError, match=msg):
        go(ex, tmp_path, final_dir=final)
    assert values_of_2026(calls, ex, final) == []
    assert not os.path.exists(tmp_path / "e4" / access.E4_LOG)


def _other_record(ex, tmp_path):
    data = json.load(open(ex["record"], encoding="utf-8"))
    data["bootstrap_2026"]["seed"] += 1
    return F.write_record(str(tmp_path / "b_other.json"), data)


RECORD_CASES = {
    "no release record": lambda ex, t: {"integrity_record": None},
    "record not readable": lambda ex, t: {"integrity_record": str(t / "missing.json")},
    "record D was not sealed with": lambda ex, t: {"integrity_record": _other_record(ex, t)},
    "access log of another name": lambda ex, t: {"access_log": str(t / "e4" / "access.log")},
    "no analysis id": lambda ex, t: {"analysis_id": None},
}


@pytest.mark.parametrize("case", sorted(RECORD_CASES))
def test_records_are_checked_before_any_prediction_file_is_hashed(ex, tmp_path, monkeypatch, case):
    hashed, orig = [], e4._sha256
    monkeypatch.setattr(e4, "_sha256", lambda p, *a: (hashed.append(os.path.basename(str(p))), orig(p, *a))[1])
    calls = spy_reads(monkeypatch)
    over = RECORD_CASES[case](ex, tmp_path)
    with pytest.raises(I.FinalTestIntegrityError):
        go(ex, tmp_path, **over)
    if case in ("no release record", "record not readable", "record D was not sealed with"):
        assert hashed == []
    assert values_of_2026(calls, ex) == []
    assert not os.path.exists(tmp_path / "e4")


# --- access line before the first 2026 value ----------------------------------------------------------------------

def _access_on_disk(log, analysis_id):
    return os.path.exists(log) and any(json.loads(x)["event"] == "access" and json.loads(x)["analysis_id"] == analysis_id
                                       for x in open(log, encoding="utf-8"))


def test_the_access_line_is_on_disk_before_the_first_2026_value_is_read(ex, tmp_path, monkeypatch):
    log = str(tmp_path / "e4" / access.E4_LOG)
    seen, orig = [], e4._read_any

    def read(p, usecols=None):
        seen.append((os.path.abspath(str(p)), usecols, _access_on_disk(log, "a-1")))
        return orig(p, usecols)
    monkeypatch.setattr(e4, "_read_any", read)
    summary, _ = go(ex, tmp_path)
    reads = values_of_2026(seen, ex)
    assert len(reads) >= 3                                    # both prediction files and the 2026 canonical table
    assert all(on_disk for _, _, on_disk in reads)
    line = json.loads(open(log, encoding="utf-8").readline())
    rec = I.load_integrity_record(ex["record"])
    assert line["integrity_record_sha256"] == rec.sha256
    assert line["config_hashes"] == {a: config_hash(ex["final_cfg"][MAIN[a]]) for a in MAIN}
    assert summary["final_test"]["access_time"] == line["time"]


def test_a_failure_after_access_keeps_the_access_line(ex, tmp_path, monkeypatch):
    def broken(*a, **k):
        raise ValueError("synthetic failure after access")
    monkeypatch.setattr(e4, "align_arms", broken)
    with pytest.raises(ValueError, match="synthetic failure"):
        go(ex, tmp_path)
    assert log_events(tmp_path / "e4" / access.E4_LOG) == ["access"]


def test_a_2026_summary_without_its_access_record_is_not_written(ex, tmp_path):
    summary, cal = go(ex, tmp_path)
    summary["final_test"] = None
    with pytest.raises(e4.LockError, match="without its access record"):
        e4.write_outputs(summary, cal, str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()


# --- canonical label set and y_raw ------------------------------------------------------------------------------

def test_development_rows_must_carry_the_canonical_y_raw(ex, tmp_path):
    c = ex["dev_canonical"].copy()
    j = c.index[(c["split"] == "val") & (c["cohort"] == "concordant_ibrs")][0]
    c.loc[j, "y_raw"] = 1 - c.loc[j, "y_raw"]
    with pytest.raises(ValueError, match="y_ref differs from the canonical y_raw"):
        e4.analyze_label_sensitivity(ex["dev_preds"][MAIN["hard"]], ex["dev_preds"][MAIN["soft"]], "unused.npz", "val",
                                     canonical=c)


def test_2026_rows_must_match_the_canonical_set_and_y_raw(ex):
    rows = e4.eval_rows(pd.read_csv(_final_paths(ex["final_dir"], "preds")["hard"]), "test_2026")
    canon = pd.read_parquet(I.derived_path(ex["run_root"], "test_canonical"))
    assert e4.check_canonical(rows, canon, "test_2026")["ok"]
    j = canon.index[canon["cohort"] == "concordant_ibrs"][0]
    flipped = canon.copy()
    flipped.loc[j, "y_raw"] = 1 - flipped.loc[j, "y_raw"]
    with pytest.raises(ValueError, match="y_ref differs from the canonical y_raw"):
        e4.check_canonical(rows, flipped, "test_2026")
    extra = canon.loc[[j]].assign(row_id="not-predicted")                 # a canonical row without a prediction
    with pytest.raises(ValueError, match="missing 1"):
        e4.check_canonical(rows, pd.concat([canon, extra]), "test_2026")


def test_the_2026_canonical_table_is_read_only_with_access_and_unchanged(ex, tmp_path):
    with pytest.raises(e4.LockError, match="only after the access line"):
        e4.load_canonical_test(None)
    run = tmp_path / "run"
    shutil.copytree(ex["run_root"], run)
    with open(I.derived_path(str(run), "test_canonical"), "ab") as f:
        f.write(b"\0")
    with pytest.raises(I.FinalTestIntegrityError):
        go(ex, tmp_path, run_root=str(run))
    assert not os.path.exists(tmp_path / "e4" / access.E4_LOG)


# --- E4 log: an end line closes only this call's access line ---------------------------------------------------------

def test_a_refused_analysis_does_not_end_an_earlier_one(ex, tmp_path):
    plan = F.e4_plan(ex, tmp_path / "e4")
    log = tmp_path / "e4" / access.E4_LOG
    assert R.run_pair(plan, "main", "example")[1]["accepted"]
    before = log.read_bytes()
    with pytest.raises(I.FinalTestIntegrityError, match="analysis id example is already in"):
        R.run_pair(plan, "met_excluded", "example")
    assert log.read_bytes() == before
    assert not (tmp_path / "e4" / "met_excluded" / "example.tmp").exists()
    assert R.run_pair(plan, "main", "next")[1]["accepted"]
    assert log_events(log) == ["access", "accepted", "access", "accepted"]
    assert R.run_pair(plan, "met_excluded", "met-1")[1]["accepted"]       # the pair itself is valid
