"""Release integrity record (B): schema, loading and the checks built on it. Synthetic records only; no archived record,
real data, model or 2026 file is read."""
import json
import math
import os
import shutil
import subprocess
import sys

import pytest

from src.final_test import integrity as I
from tests import final_test_fixtures as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture()
def data():
    return F.record_data(ROOT)


def _load(tmp_path, d, name="b.json"):
    return I.load_integrity_record(F.write_record(tmp_path / name, d))


def _raises(tmp_path, d, match=None):
    with pytest.raises(I.FinalTestIntegrityError, match=match):
        _load(tmp_path, d)


def _first_hash(d, eid=None):
    return next(h for h, e in d["final_test_scope"].items() if eid is None or e["experiment_id"] == eid)


def test_valid_record_loads(tmp_path, data):
    r = _load(tmp_path, data)
    assert set(r.config_hash_of) == set(I.FINAL_TEST_EXPERIMENTS)
    assert r.sha256 == I.sha256_file(tmp_path / "b.json")
    assert all(r.derived_status(k) == I.COMPUTED for k in I.DERIVED_FILES)


SCHEMA_ERRORS = {
    "missing top-level key": lambda d: d.pop("bootstrap_2026"),
    "extra top-level key": lambda d: d.update(approvals=[]),
    "other schema": lambda d: d.update(schema="stats19-release-integrity/0"),
    "experiment missing from scope": lambda d: d["final_test_scope"].pop(_first_hash(d)),
    "experiment outside the scope": lambda d: d["final_test_scope"][_first_hash(d)].update(experiment_id="E1_dt_baseline"),
    "extra scope field": lambda d: d["final_test_scope"][_first_hash(d)].update(owner="A"),
    "scope key is not a config hash": lambda d: d["final_test_scope"].update(
        {"XYZ": d["final_test_scope"].pop(_first_hash(d))}),
    "config path outside configs": lambda d: d["final_test_scope"][_first_hash(d)].update(config_path="../x.json"),
    "model hash not a SHA-256": lambda d: d["final_test_scope"][_first_hash(d)].update(model_sha256="abc"),
    "two configs with one model": lambda d: d["final_test_scope"][_first_hash(d, "E2_hgb_S1")].update(
        model_sha256=d["final_test_scope"][_first_hash(d, "E2_hgb_S2")]["model_sha256"]),
    "calibration pair missing": lambda d: d["e4_calibration"].pop("met_excluded"),
    "calibration method missing (2/3)": lambda d: d["e4_calibration"]["main"].pop("hard_intercept"),
    "calibration methods missing (0/3)": lambda d: d["e4_calibration"].update(main={}),
    "extra calibration method": lambda d: d["e4_calibration"]["main"].update(
        soft_intercept=dict(d["e4_calibration"]["main"]["hard_intercept"])),
    "calibration bound to the wrong arm": lambda d: d["e4_calibration"]["main"]["soft_platt"].update(
        experiment_id="E2_hgb_S2"),
    "calibration bound to the other pair": lambda d: d["e4_calibration"]["met_excluded"]["hard_platt"].update(
        experiment_id="E2_hgb_S2"),
    "extra calibration field": lambda d: d["e4_calibration"]["main"]["hard_platt"].update(kalibrasyon=1),
    "calibration a is bool": lambda d: d["e4_calibration"]["main"]["hard_platt"].update(a=True),
    "calibration b is too large to be finite": lambda d: d["e4_calibration"]["main"]["soft_platt"].update(b=1e999),
    "calibration a is text": lambda d: d["e4_calibration"]["main"]["soft_platt"].update(a="0.8"),
    "intercept with b != 1": lambda d: d["e4_calibration"]["main"]["hard_intercept"].update(b=0.999999),
    "calibration n is bool": lambda d: d["e4_calibration"]["main"]["hard_platt"].update(n=True),
    "calibration n is 0": lambda d: d["e4_calibration"]["main"]["hard_platt"].update(n=0),
    "other fit population": lambda d: d["e4_calibration"]["main"]["hard_platt"].update(fit_population="val/all/y_raw"),
    "hard methods from different files": lambda d: d["e4_calibration"]["main"]["hard_intercept"].update(
        source_sha256="0" * 64),
    "dev evidence: model differs from final model": lambda d: d["e4_development_inputs"]["E2_hgb_S2"].update(
        dev_model_sha256="1" * 64),
    "dev evidence: predictions differ from calibration source": lambda d: d["e4_development_inputs"][
        "E4_hgb_S2_soft"].update(dev_preds_sha256="2" * 64),
    "dev evidence: only one of the two hashes": lambda d: d["e4_development_inputs"]["E2_hgb_S2"].pop(
        "dev_preds_sha256"),
    "dev evidence: missing without reason": lambda d: d["e4_development_inputs"].update(
        E4C_hgb_S2_hard={"status": "missing_evidence", "reason": " "}),
    "dev evidence: missing with hashes": lambda d: d["e4_development_inputs"].update(
        E4C_hgb_S2_hard={"status": "missing_evidence", "reason": "x", "dev_preds_sha256": "3" * 64}),
    "dev evidence: unknown status": lambda d: d["e4_development_inputs"]["E2_hgb_S2"].update(status="assumed"),
    "dev evidence: arm missing": lambda d: d["e4_development_inputs"].pop("E4C_hgb_S2_soft"),
    "required code file missing": lambda d: d["code_sha256"].pop("src/final_test/derivation.py"),
    "code path escapes the repository": lambda d: d["code_sha256"].update({"../outside.py": "4" * 64}),
    "absolute code path": lambda d: d["code_sha256"].update({"/etc/x.py": "4" * 64}),
    "raw development file missing": lambda d: d["inputs"]["raw_dev"].pop(I.RAW_DEV_FILES[0]),
    "extra raw 2026 file": lambda d: d["inputs"]["raw_2026"].update({"extra.csv": "5" * 64}),
    "data guide hash invalid": lambda d: d["inputs"].update(data_guide="G" * 64),
    "derived file missing from the closed list": lambda d: d["derived_files"].pop("code_map"),
    "computed value outside the closed list": lambda d: d["derived_files"].update(
        test_predictions={"status": I.COMPUTED}),
    "2026 derived file recorded": lambda d: d["derived_files"].update(
        test_table={"status": I.RECORDED, "sha256": "6" * 64}),
    "recorded without hash": lambda d: d["derived_files"].update(code_map={"status": I.RECORDED}),
    "unknown derived status": lambda d: d["derived_files"].update(code_map={"status": "measured"}),
    "model hash given as computed": lambda d: d["final_test_scope"][_first_hash(d)].update(
        model_sha256=I.COMPUTED),
    "dev counts do not add up": lambda d: d["dev_counts"]["by_split"].update(val=d["dev_counts"]["by_split"]["val"] + 1),
    "dev count is bool": lambda d: d["dev_counts"]["by_split_cohort"]["train"].update(discordant=True),
    "bootstrap B differs from the study": lambda d: d["bootstrap_2026"].update(B=999),
    "bootstrap seed differs from the study": lambda d: d["bootstrap_2026"].update(seed=1),
    "bootstrap B is bool": lambda d: d["bootstrap_2026"].update(B=True),
}


@pytest.mark.parametrize("case", sorted(SCHEMA_ERRORS))
def test_every_schema_error_is_refused(tmp_path, data, case):
    _raises(tmp_path, F.mutated(data, SCHEMA_ERRORS[case]))


@pytest.mark.parametrize("bad", [True, False, "nan", "inf", "-inf", -0.01, 1.01, "0.3", None])
def test_every_bad_recorded_threshold_is_refused(tmp_path, data, bad):
    """Each of the twelve thresholds is checked; NaN and infinities are written as the JSON tokens they would become."""
    for h in data["final_test_scope"]:
        d = F.mutated(data, lambda x: x["final_test_scope"][h].update(frozen_threshold=0.123456))
        path = F.write_record(tmp_path / f"{h}.json", d)
        text = open(path, encoding="utf-8").read()
        token = {"nan": "NaN", "inf": "Infinity", "-inf": "-Infinity"}.get(bad, json.dumps(bad))
        open(path, "w", encoding="utf-8").write(text.replace("0.123456", token, 1))
        with pytest.raises(I.FinalTestIntegrityError):
            I.load_integrity_record(path)


def test_repeated_keys_are_refused_at_any_level(tmp_path, data):
    path = F.write_record(tmp_path / "b.json", data)
    text = open(path, encoding="utf-8").read()
    for old, new in (('"schema"', '"schema": "x",\n "schema"'),
                     ('"hard_platt": {', '"hard_platt": {"a": 0.5,\n'),          # repeated a inside an entry
                     ('"main": {', '"main": {}, "main": {')):
        open(path, "w", encoding="utf-8").write(text.replace(old, new, 1))
        with pytest.raises(I.FinalTestIntegrityError, match="repeated key"):
            I.load_integrity_record(path)


def test_missing_record_is_an_error_not_a_skip(tmp_path):
    with pytest.raises(I.FinalTestIntegrityError, match="not found"):
        I.load_integrity_record(tmp_path / "integrity" / "release_integrity.json")


def test_development_evidence_missing_for_one_arm(tmp_path):
    """A missing dev manifest is represented explicitly: B loads, the other pair can run, the affected pair stops."""
    r = _load(tmp_path, F.record_data(ROOT, missing_dev=("E4C_hgb_S2_hard",)))
    assert set(I.e4_pair_development_inputs(r, "main")) == {"hard", "soft"}
    with pytest.raises(I.FinalTestIntegrityError, match="E4C_hgb_S2_hard"):
        I.e4_pair_development_inputs(r, "met_excluded")
    assert I.scope_entry(r, r.config_hash_of["E4C_hgb_S2_hard"])["model_sha256"]   # runner scope unaffected


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), -0.01, 1.01])
def test_runtime_threshold_values_are_refused(tmp_path, data, bad):
    r = _load(tmp_path, data)
    with pytest.raises(I.FinalTestIntegrityError):
        I.check_frozen_threshold(r, _first_hash(data), bad)


def test_runtime_threshold_tolerance_is_inclusive_at_1e_12(tmp_path, data):
    h = _first_hash(data)
    r = _load(tmp_path, F.mutated(data, lambda d: d["final_test_scope"][h].update(frozen_threshold=0.0)))
    assert I.check_frozen_threshold(r, h, 1e-12) == 1e-12                   # difference exactly 1e-12 passes
    with pytest.raises(I.FinalTestIntegrityError, match="differs"):
        I.check_frozen_threshold(r, h, math.nextafter(1e-12, 1.0))
    with pytest.raises(I.FinalTestIntegrityError, match="not in the final-test scope"):
        I.check_frozen_threshold(r, "0" * 16, 0.0)


def test_model_file_missing_changed_or_retrained_stops_only_that_config(tmp_path, data):
    h1, h2 = _first_hash(data, "E1_lr_baseline"), _first_hash(data, "E1_rf_ord_l20")
    m1, m2 = tmp_path / "m1.joblib", tmp_path / "m2.joblib"
    m1.write_bytes(b"model one"), m2.write_bytes(b"model two")
    d = F.mutated(data, lambda x: (x["final_test_scope"][h1].update(model_sha256=I.sha256_file(m1)),
                                   x["final_test_scope"][h2].update(model_sha256=I.sha256_file(m2))))
    r = _load(tmp_path, d)
    assert I.verify_model_file(r, h1, str(m1)) and I.verify_model_file(r, h2, str(m2))
    with pytest.raises(I.FinalTestIntegrityError, match="not found"):
        I.verify_model_file(r, h1, str(tmp_path / "absent.joblib"))
    m1.write_bytes(b"model onE")                                             # one byte, or a retrained model
    with pytest.raises(I.FinalTestIntegrityError, match="expects"):
        I.verify_model_file(r, h1, str(m1))
    assert I.verify_model_file(r, h2, str(m2))                               # the other config is not affected


def test_code_check_passes_with_the_record_and_fails_without_it_or_after_one_byte(tmp_path, data):
    code_root = tmp_path / "code"
    for rel in I.REQUIRED_CODE_FILES:
        dst = code_root.joinpath(*rel.split("/"))
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(os.path.join(ROOT, *rel.split("/")), dst)
    r = _load(tmp_path, data)
    I.verify_code(r, str(code_root))
    with pytest.raises(I.FinalTestIntegrityError, match="not found"):
        I.load_integrity_record(tmp_path / "absent.json")
    target = code_root / "src" / "final_test" / "filter_invalid_severity_2026.py"
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(I.FinalTestIntegrityError, match="filter_invalid_severity_2026.py differs"):
        I.verify_code(r, str(code_root))


def test_raw_file_names_match_the_development_reader():
    from src.data import join_stats19_tables
    got = sorted(os.path.relpath(join_stats19_tables.dev_path("R", t, y), "R").replace(os.sep, "/")
                 for t in join_stats19_tables.TABLES for y in join_stats19_tables.DEV_YEARS)
    assert got == sorted(I.RAW_DEV_FILES)


def test_checks_are_kept_under_python_O(tmp_path, data):
    """The integrity checks are explicit exceptions, not assert statements: -O does not remove them."""
    bad = F.write_record(tmp_path / "bad.json", F.mutated(data, lambda d: d["bootstrap_2026"].update(seed=1)))
    good = F.write_record(tmp_path / "good.json", data)
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from src.final_test import integrity as I\n"
            "r = I.load_integrity_record(sys.argv[3])\n"
            "try:\n    I.load_integrity_record(sys.argv[2])\nexcept I.FinalTestIntegrityError as e:\n"
            "    print('REFUSED', __debug__)\n"
            "try:\n    I.check_frozen_threshold(r, next(iter(r.scope)), float('nan'))\n"
            "except I.FinalTestIntegrityError:\n    print('THRESHOLD REFUSED')\n")
    out = subprocess.run([sys.executable, "-O", "-B", "-c", code, ROOT, bad, good], capture_output=True, text=True,
                         check=True).stdout
    assert "REFUSED False" in out and "THRESHOLD REFUSED" in out
