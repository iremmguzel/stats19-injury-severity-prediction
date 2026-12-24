"""Setup flow S1-S10 and the reproduction record (D), end to end on small synthetic raw files.

Real code in these tests: every producer of S1-S10, the setup flow, the integrity and reproduction-record checks.
Mocked dependency: the pre-registered production counts of the label step (`target_cohort_split.EXPECTED_COHORTS`,
`EXPECTED_TRAIN_ROWS`, `EXPECTED_TWO_ROW_TRAIN`) are replaced by the counts of the small synthetic data for this module
only, because the label step asserts the real study counts (652,821 rows). No full-scale run with the unchanged constants
has been made; the first run with them is the reproduction on the real data. Faults are injected by wrapping a real producer or the step runner; the
wrapped producer still runs.
"""
import json
import os
import shutil
import stat
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest

from src.final_test import derivation
from src.final_test import integrity as I
from src.final_test import setup as S
from src.final_test import filter_invalid_severity_2026 as invalid_severity
from src.labels import target_cohort_split
from tests import final_test_fixtures as F
from tests import synthetic_raw_data as R

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TRAIN_ROWS = sum(sum(v) for y, v in F.SMALL_COHORTS.items() if y <= 2023)
PATCH_CONSTANTS = (f"from src.labels import target_cohort_split as A; A.EXPECTED_COHORTS = {F.SMALL_COHORTS!r}; "
                   f"A.EXPECTED_TRAIN_ROWS = {TRAIN_ROWS}; A.EXPECTED_TWO_ROW_TRAIN = {F.SMALL_TWO_ROW_TRAIN}")


@pytest.fixture(scope="module", autouse=True)
def small_label_constants():
    mp = pytest.MonkeyPatch()
    mp.setattr(target_cohort_split, "EXPECTED_COHORTS", F.SMALL_COHORTS)
    mp.setattr(target_cohort_split, "EXPECTED_TRAIN_ROWS", TRAIN_ROWS)
    mp.setattr(target_cohort_split, "EXPECTED_TWO_ROW_TRAIN", F.SMALL_TWO_ROW_TRAIN)
    yield
    mp.undo()


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    guide, dev, test = R.write_raw_files(str(tmp_path_factory.mktemp("raw")), F.SMALL_COHORTS, F.SMALL_TWO_ROW_TRAIN,
                                         F.SMALL_COHORTS_2026)
    return {"guide": guide, "dev": dev, "test": test, "paths": I.raw_input_paths(guide, dev, test)}


def _record(raw, path, **changes):
    d = F.record_data(ROOT, raw["paths"])
    for key, value in changes.items():
        d[key] = value
    return F.write_record(path, d)


def _setup(record, root, raw, code_root=ROOT):
    return S.run_setup(record, str(root), raw["guide"], raw["dev"], raw["test"], code_root=code_root)


@pytest.fixture(scope="module")
def sealed(raw, tmp_path_factory):
    base = tmp_path_factory.mktemp("sealed")
    rec = _record(raw, base / "integrity" / "release_integrity.json")
    _setup(rec, base / "run", raw)
    return rec, base / "run"


def _copy_run(sealed, tmp_path):
    dst = tmp_path / "run"
    shutil.copytree(sealed[1], dst)
    os.chmod(dst / I.REPRODUCTION_RECORD_FILE, stat.S_IREAD | stat.S_IWRITE)
    return dst


def _failed(root, step, match, fn):
    with pytest.raises(I.FinalTestIntegrityError, match=match):
        fn()
    assert not (root / I.REPRODUCTION_RECORD_FILE).exists()
    failure = json.load(open(root / "setup" / S.FAILURE_FILE, encoding="utf-8"))
    assert failure["failed_step"] == step
    return failure


def _wrap(monkeypatch, step, after):
    real = derivation._PRODUCERS[step]

    def wrapped(ctx):
        real(ctx)
        after(ctx)
    monkeypatch.setitem(derivation._PRODUCERS, step, wrapped)


def _swap_cohorts(path):
    t = pd.read_parquet(path)
    i = t.index[t["cohort"] == "concordant_ibrs"][0]
    j = t.index[t["cohort"] == "discordant"][0]
    t.loc[[i, j], "cohort"] = t.loc[[j, i], "cohort"].to_numpy()
    t.to_parquet(path, index=False)


def _tree(root):
    return {os.path.relpath(os.path.join(d, f), root): open(os.path.join(d, f), "rb").read()
            for d, _, fs in os.walk(root) for f in fs}


# --- the valid chain ---------------------------------------------------------------------------------------------------

def test_setup_seals_a_record_that_verifies(sealed):
    rec, run = sealed
    record, data, sha = S.verify_run_root(rec, str(run), code_root=ROOT)
    assert [s["step"] for s in data["steps"]] == [s.name for s in I.STEPS]
    assert set(data["derived_files"]) == set(I.DERIVED_FILES)
    assert all(e["source"] == I.COMPUTED for e in data["derived_files"].values())
    assert data["label"] == "reproduction" and data["sealed"] is True and data["limitation"] == I.LIMITATION
    assert not os.access(run / I.REPRODUCTION_RECORD_FILE, os.W_OK)
    assert not (run / "setup" / S.FAILURE_FILE).exists()
    progress = json.load(open(run / "setup" / S.PROGRESS_FILE, encoding="utf-8"))
    assert progress["completed_steps"] == [s.name for s in I.STEPS] and progress["target_summary_written"] is False
    meta = json.load(open(I.derived_path(str(run), "test_bootstrap_meta"), encoding="utf-8"))
    assert meta["B"] == 1000 and meta["seed"] == 20261128 and "kanonik_sha256" not in meta


def test_recorded_development_files_are_authoritative(raw, sealed, tmp_path):
    """Second scenario (after Y4): S1-S5 recorded in B. A measured value must equal B; it never replaces it."""
    data = json.load(open(sealed[1] / I.REPRODUCTION_RECORD_FILE, encoding="utf-8"))
    dev_keys = [k for k in I.DERIVED_FILES if k not in I.TEST_DERIVED]
    recorded = {k: {"status": I.RECORDED, "sha256": data["derived_files"][k]["sha256"]} for k in dev_keys}
    derived = {**{k: {"status": I.COMPUTED} for k in I.DERIVED_FILES}, **recorded}
    rec = _record(raw, tmp_path / "b_recorded.json", derived_files=derived)
    _setup(rec, tmp_path / "ok", raw)
    _, d2, _ = S.verify_run_root(rec, str(tmp_path / "ok"), code_root=ROOT)
    assert all(d2["derived_files"][k]["source"] == I.RECORDED for k in dev_keys)
    assert all(d2["derived_files"][k]["source"] == I.COMPUTED for k in I.TEST_DERIVED)
    for key, step in (("code_map", "S1"), ("dev_feature_manifest", "S4"), ("dev_canonical_populations", "S5")):
        wrong = {**derived, key: {"status": I.RECORDED, "sha256": "0" * 64}}
        rec_w = _record(raw, tmp_path / f"b_{key}.json", derived_files=wrong)
        _failed(tmp_path / f"run_{key}", step, "authoritative", lambda: _setup(rec_w, tmp_path / f"run_{key}", raw))
    # a sealed D cannot override a recorded value either
    run = tmp_path / "ok"
    os.chmod(run / I.REPRODUCTION_RECORD_FILE, stat.S_IREAD | stat.S_IWRITE)
    d2["derived_files"]["code_map"]["source"] = I.COMPUTED
    json.dump(d2, open(run / I.REPRODUCTION_RECORD_FILE, "w", encoding="utf-8"))
    with pytest.raises(I.FinalTestIntegrityError, match="source must be 'recorded'"):
        S.verify_run_root(rec, str(run), code_root=ROOT)


# --- failures before the run root is claimed ---------------------------------------------------------------------------

RAW_FAULTS = [("data_guide", "missing"), ("data_guide", "changed"),
              (f"raw_dev/{I.RAW_DEV_FILES[7]}", "missing"), (f"raw_dev/{I.RAW_DEV_FILES[14]}", "changed"),
              (f"raw_2026/{I.RAW_2026_FILES[2]}", "missing"), (f"raw_2026/{I.RAW_2026_FILES[0]}", "changed")]


@pytest.mark.parametrize("key,mode", RAW_FAULTS)
def test_raw_input_missing_or_changed_stops_before_the_run_root_is_touched(raw, tmp_path, key, mode):
    copy = tmp_path / "raw"
    shutil.copytree(os.path.dirname(raw["guide"]), copy)
    guide, dev, test = str(copy / "data_guide.xlsx"), str(copy / "raw_dev"), str(copy / "raw_2026")
    paths = I.raw_input_paths(guide, dev, test)
    rec = _record(raw, tmp_path / "b.json")
    if mode == "missing":
        os.remove(paths[key])
    else:
        with open(paths[key], "ab") as f:
            f.write(b"\n")
    with pytest.raises(I.FinalTestIntegrityError, match="not found" if mode == "missing" else "expects"):
        S.run_setup(rec, str(tmp_path / "run"), guide, dev, test, code_root=ROOT)
    assert not (tmp_path / "run").exists()


def test_invalid_record_or_changed_code_stops_before_the_run_root_is_touched(raw, tmp_path):
    bad = F.mutated(F.record_data(ROOT, raw["paths"]), lambda d: d["dev_counts"].update(rows=1))
    with pytest.raises(I.FinalTestIntegrityError):
        _setup(F.write_record(tmp_path / "bad.json", bad), tmp_path / "run", raw)
    with pytest.raises(I.FinalTestIntegrityError, match="not found"):
        _setup(str(tmp_path / "absent.json"), tmp_path / "run", raw)
    code = tmp_path / "code"
    for rel in I.REQUIRED_CODE_FILES:
        dst = code.joinpath(*rel.split("/"))
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(os.path.join(ROOT, *rel.split("/")), dst)
    (code / "src" / "data" / "preprocessing.py").write_text("# changed\n", encoding="utf-8")
    with pytest.raises(I.FinalTestIntegrityError, match="preprocessing.py differs"):
        _setup(_record(raw, tmp_path / "b.json"), tmp_path / "run", raw, code_root=str(code))
    assert not (tmp_path / "run").exists()


# --- failures inside the chain -----------------------------------------------------------------------------------------

DERIVED_INPUTS = [(s.name, k) for s in I.STEPS for k in s.inputs if k not in I.RAW_INPUTS]


@pytest.mark.parametrize("step,key", DERIVED_INPUTS)
@pytest.mark.parametrize("mode", ["missing", "changed"])
def test_required_input_missing_or_changed_before_a_step_stops_it(raw, tmp_path, monkeypatch, step, key, mode):
    real = derivation.run_step

    def faulty(spec, ctx, code_root):
        if spec.name == step:
            p = I.derived_path(ctx.run_root, key)
            if mode == "missing":
                os.remove(p)
            else:
                with open(p, "ab") as f:
                    f.write(b"\0")
        return real(spec, ctx, code_root)
    monkeypatch.setattr(derivation, "run_step", faulty)
    rec, run = _record(raw, tmp_path / "b.json"), tmp_path / "run"
    _failed(run, step, "is missing" if mode == "missing" else "changed after step", lambda: _setup(rec, run, raw))
    with pytest.raises(I.FinalTestIntegrityError, match="not empty"):          # a failed run root is not reused
        _setup(rec, run, raw)


def test_feature_manifest_of_another_development_table_stops_the_chain(raw, tmp_path, monkeypatch):
    def other_table(ctx):
        p = I.derived_path(ctx.run_root, "dev_feature_manifest")
        m = json.load(open(p, encoding="utf-8"))
        m["output"]["sha256"] = "98127fe6a71c54fc0affb38cb7573b33fe00a8a3661a208f7dfb9c370cb714e2"
        json.dump(m, open(p, "w", encoding="utf-8"), indent=2)
    _wrap(monkeypatch, "S4", other_table)
    run = tmp_path / "run"
    _failed(run, "S4", "belongs to another dev_analytic_table", lambda: _setup(_record(raw, tmp_path / "b.json"), run, raw))


def test_bootstrap_sidecar_or_array_of_another_canonical_set_stops_S10(raw, tmp_path, monkeypatch):
    def other_canonical(ctx):
        p = I.derived_path(ctx.run_root, "test_bootstrap_meta")
        m = json.load(open(p, encoding="utf-8"))
        m["canonical_sha256"] = "0" * 64
        json.dump(m, open(p, "w", encoding="utf-8"))
    _wrap(monkeypatch, "S10", other_canonical)
    run = tmp_path / "run1"
    _failed(run, "S10", "another canonical 2026 set", lambda: _setup(_record(raw, tmp_path / "b.json"), run, raw))

    def other_array(ctx):
        from src.evaluation import bootstrap as bt
        canon = pd.read_parquet(I.derived_path(ctx.run_root, "test_canonical"))
        ids = sorted(set(canon.loc[canon["cohort"] == "concordant_ibrs", "collision_index"].astype(str)))
        bs = bt.make_cluster_bootstrap(np.array(["999999"] + ids[1:]), B=1000)      # same k, other collisions
        np.savez_compressed(I.derived_path(ctx.run_root, "test_bootstrap_npz"), counts=bs["counts"],
                            clusters=bs["clusters"].astype(str))
    monkeypatch.setitem(derivation._PRODUCERS, "S10", derivation._s10_bootstrap)
    _wrap(monkeypatch, "S10", other_array)
    run = tmp_path / "run2"
    _failed(run, "S10", "do not belong together", lambda: _setup(_record(raw, tmp_path / "b2.json"), run, raw))


def test_canonical_2026_table_that_differs_from_the_labels_stops_S8(raw, tmp_path, monkeypatch):
    _wrap(monkeypatch, "S8", lambda ctx: _swap_cohorts(I.derived_path(ctx.run_root, "test_canonical")))
    run = tmp_path / "run"
    _failed(run, "S8", "rebuilt from the 2026 labels", lambda: _setup(_record(raw, tmp_path / "b.json"), run, raw))


def test_development_counts_that_differ_from_the_record_stop_S3(raw, tmp_path):
    counts = F.dev_counts()
    counts["by_split_cohort"]["train"]["discordant"] -= 1          # same totals, other cohort split
    counts["by_split_cohort"]["train"]["concordant_ibrs"] += 1
    run = tmp_path / "run"
    _failed(run, "S3", "P09", lambda: _setup(_record(raw, tmp_path / "b.json", dev_counts=counts), run, raw))


@pytest.mark.parametrize("step,key", [("S4", "dev_analytic_table"), ("S5", "dev_canonical_populations"),
                                      ("S9", "test_table")])
def test_swapped_cohorts_with_equal_counts_and_row_ids_stop_the_chain(raw, tmp_path, monkeypatch, step, key):
    """P09 is row-level: two rows exchange their cohorts, counts and the row_id set stay the same."""
    _wrap(monkeypatch, step, lambda ctx: _swap_cohorts(I.derived_path(ctx.run_root, key)))
    run = tmp_path / "run"
    _failed(run, step, "row-level binding", lambda: _setup(_record(raw, tmp_path / "b.json"), run, raw))


def test_row_binding_check_compares_each_column():
    ref = pd.DataFrame({"row_id": ["a", "b", "c"], "split": "test_2026", "cohort": ["concordant_ibrs", "discordant",
                        "discordant"], "collision_index": ["1", "1", "2"], "y_raw": [1, 0, 0]})
    derivation.check_row_bindings(ref, ref.iloc[::-1].copy(), derivation.BINDING_COLUMNS, "ref", "same rows reordered")
    for col, value in (("collision_index", "3"), ("y_raw", 1), ("split", "val")):
        other = ref.copy()
        other.loc[2, col] = value
        with pytest.raises(I.FinalTestIntegrityError, match=f"in {col}"):
            derivation.check_row_bindings(ref, other, derivation.BINDING_COLUMNS, "ref", "other")
    with pytest.raises(I.FinalTestIntegrityError, match="row_id sets"):
        derivation.check_row_bindings(ref, ref.iloc[:2], derivation.BINDING_COLUMNS, "ref", "other")


@pytest.mark.parametrize("step,key", [("S8", "test_labels"), ("S9", "test_table")])
def test_2026_row_id_sets_must_be_equal(raw, tmp_path, monkeypatch, step, key):
    def drop_row(ctx):
        p = I.derived_path(ctx.run_root, key)
        pd.read_parquet(p).iloc[1:].to_parquet(p, index=False)
    _wrap(monkeypatch, step, drop_row)
    run = tmp_path / "run"
    _failed(run, step, "different row_id sets", lambda: _setup(_record(raw, tmp_path / "b.json"), run, raw))


def test_filter_removes_only_minus_one_and_stops_on_any_other_code(raw, tmp_path, monkeypatch):
    base = pd.DataFrame({"row_id": list("abcde"), "casualty_severity": [1, -1, 2, 3, -1]})
    kept, dropped = invalid_severity.filter_invalid(base)
    assert kept["row_id"].tolist() == ["a", "c", "d"] and dropped == ["b", "e"]
    for bad in (4, 0, np.nan, "-1"):
        with pytest.raises(ValueError, match="-1"):
            invalid_severity.filter_invalid(base.assign(casualty_severity=[1, -1, 2, bad, 3]))

    def other_code(ctx):
        p = I.derived_path(ctx.run_root, "test_base_table")
        t = pd.read_parquet(p)
        t.loc[t.index[3], "casualty_severity"] = 7
        t.to_parquet(p, index=False)
    _wrap(monkeypatch, "S6", other_code)
    run = tmp_path / "run"
    _failed(run, "S7", "covers only -1", lambda: _setup(_record(raw, tmp_path / "b.json"), run, raw))


@pytest.mark.parametrize("fault", ["drops a valid row", "keeps a -1 row", "reorders rows", "changes a kept value"])
def test_filtered_table_must_be_the_base_table_without_minus_one_rows(raw, tmp_path, monkeypatch, fault):
    def change(ctx):
        p = I.derived_path(ctx.run_root, "test_base_table_filtered")
        kept = pd.read_parquet(p)
        if fault == "drops a valid row":
            kept = kept.iloc[1:]
        elif fault == "keeps a -1 row":
            base = pd.read_parquet(I.derived_path(ctx.run_root, "test_base_table"))
            kept = pd.concat([kept, base[base["casualty_severity"] == -1].iloc[:1]])
        elif fault == "reorders rows":
            kept = kept.iloc[::-1]
        else:                                     # regression: casualty_severity 3 -> 2 in a kept row was accepted
            i = kept.index[kept["casualty_severity"] == 3][0]
            kept.loc[i, "casualty_severity"] = 2
        kept.to_parquet(p, index=False)
    _wrap(monkeypatch, "S7", change)
    run = tmp_path / "run"
    _failed(run, "S7", "without its casualty_severity = -1 rows", lambda: _setup(_record(raw, tmp_path / "b.json"), run, raw))


# --- the sealed record afterwards --------------------------------------------------------------------------------------

def _edit_record(run, fn):
    p = run / I.REPRODUCTION_RECORD_FILE
    d = json.load(open(p, encoding="utf-8"))
    fn(d)
    json.dump(d, open(p, "w", encoding="utf-8"), indent=1)


def _step(d, name):
    return next(s for s in d["steps"] if s["step"] == name)


SEALED_FAULTS = {
    "derived file byte changed": ("changed after setup",
                                  lambda run: open(I.derived_path(str(run), "test_table"), "ab").write(b"\0")),
    "derived file missing": ("is missing", lambda run: os.remove(I.derived_path(str(run), "dev_labels"))),
    "bootstrap sidecar changed": ("changed after setup", lambda run: open(
        I.derived_path(str(run), "test_bootstrap_meta"), "a").write(" ")),
    "wrong dependency": ("unexpected keys", lambda run: _edit_record(run, lambda d: _step(d, "S9")["inputs"].update(
        dev_analytic_table=d["derived_files"]["dev_analytic_table"]["sha256"]))),
    "missing link": ("missing keys", lambda run: _edit_record(run, lambda d: _step(d, "S4")["inputs"].pop("code_map"))),
    "broken link": ("broken link", lambda run: _edit_record(run, lambda d: _step(d, "S8")["inputs"].update(
        test_base_table_filtered="0" * 64))),
    "extra key in a step": ("unexpected keys", lambda run: _edit_record(run, lambda d: _step(d, "S2").update(note="x"))),
    "extra producer": ("unexpected keys", lambda run: _edit_record(run, lambda d: _step(d, "S1")["producers"].update(
        {"src/runner.py": "0" * 64}))),
    "producer hash changed": ("does not match", lambda run: _edit_record(run, lambda d: _step(d, "S3")["producers"].update(
        {"src/labels/soft_target.py": "0" * 64}))),
    "output hash only in derived_files": ("differs from the output", lambda run: _edit_record(
        run, lambda d: d["derived_files"]["test_canonical"].update(sha256="0" * 64))),
    "source claims recorded": ("source must be", lambda run: _edit_record(
        run, lambda d: d["derived_files"]["code_map"].update(source=I.RECORDED))),
    "derived path moved": ("path must be", lambda run: _edit_record(
        run, lambda d: d["derived_files"]["code_map"].update(path="setup/code_map.csv"))),
    "extra derived file": ("unexpected keys", lambda run: _edit_record(
        run, lambda d: d["derived_files"].update(test_predictions={"path": "x", "sha256": "0" * 64, "source": "x"}))),
    "not sealed": ("not sealed", lambda run: _edit_record(run, lambda d: d.update(sealed=False))),
    "limitation removed": ("limitation", lambda run: _edit_record(run, lambda d: d.update(limitation=""))),
    "other integrity record": ("another release integrity record", lambda run: _edit_record(
        run, lambda d: d.update(integrity_record_sha256="0" * 64))),
    "steps reordered": ("in order", lambda run: _edit_record(run, lambda d: d["steps"].reverse())),
    "record removed": ("no sealed reproduction record", lambda run: os.remove(run / I.REPRODUCTION_RECORD_FILE)),
}


@pytest.mark.parametrize("case", sorted(SEALED_FAULTS))
def test_sealed_record_or_files_changed_later_are_refused(sealed, tmp_path, case):
    match, fault = SEALED_FAULTS[case]
    run = _copy_run(sealed, tmp_path)
    S.verify_run_root(sealed[0], str(run), code_root=ROOT)                  # the copy verifies before the fault
    fault(run)
    with pytest.raises(I.FinalTestIntegrityError, match=match):
        S.verify_run_root(sealed[0], str(run), code_root=ROOT)


def test_failed_final_verification_leaves_no_record(raw, tmp_path, monkeypatch):
    """The last check runs on the assembled record before it is written: if it fails, D never exists."""
    def broken(*args, **kwargs):
        raise I.FinalTestIntegrityError("final verification failed (injected)")
    monkeypatch.setattr(I, "verify_reproduction_data", broken)
    run = tmp_path / "run"
    rec = _record(raw, tmp_path / "b.json")
    _failed(run, "seal", "injected", lambda: _setup(rec, run, raw))
    monkeypatch.undo()
    with pytest.raises(I.FinalTestIntegrityError, match="setup failed"):
        S.verify_run_root(rec, str(run), code_root=ROOT)


def test_run_root_with_a_failure_record_is_never_accepted(sealed, tmp_path):
    run = _copy_run(sealed, tmp_path)
    S.verify_run_root(sealed[0], str(run), code_root=ROOT)
    (run / "setup" / S.FAILURE_FILE).write_text("{}", encoding="utf-8")       # a D file exists next to the failure
    with pytest.raises(I.FinalTestIntegrityError, match="setup failed"):
        S.verify_run_root(sealed[0], str(run), code_root=ROOT)


def test_repeated_key_in_the_sealed_record_is_refused(sealed, tmp_path):
    run = _copy_run(sealed, tmp_path)
    p = run / I.REPRODUCTION_RECORD_FILE
    text = p.read_text(encoding="utf-8")
    p.write_text(text.replace('"sealed": true', '"sealed": true,\n "sealed": true', 1), encoding="utf-8")
    with pytest.raises(I.FinalTestIntegrityError, match="repeated key"):
        S.verify_run_root(sealed[0], str(run), code_root=ROOT)


def test_record_cannot_be_changed_or_resealed_after_setup(raw, sealed, tmp_path):
    rec, run = sealed
    before = _tree(run)
    with pytest.raises(I.FinalTestIntegrityError, match="not empty"):
        _setup(rec, run, raw)
    with pytest.raises(I.FinalTestIntegrityError, match="never rewritten"):
        I.seal_reproduction_record(str(run), {"schema": "x"})
    with pytest.raises(PermissionError):
        open(run / I.REPRODUCTION_RECORD_FILE, "a").close()
    assert _tree(run) == before


def test_setup_starts_only_in_a_new_or_empty_run_root(raw, tmp_path):
    rec = _record(raw, tmp_path / "b.json")
    used = tmp_path / "used"
    used.mkdir()
    (used / "notes.txt").write_text("previous work", encoding="utf-8")
    before = _tree(used)
    with pytest.raises(I.FinalTestIntegrityError, match="not empty"):
        _setup(rec, used, raw)
    assert _tree(used) == before
    empty = tmp_path / "empty"
    empty.mkdir()
    _setup(rec, empty, raw)
    S.verify_run_root(rec, str(empty), code_root=ROOT)


CLAIM_CHILD = ("import sys, os, time; sys.path.insert(0, sys.argv[1]); {patch}\n"
               "from src.final_test import setup as S, integrity as I\n"
               "open(sys.argv[-1] + '.ready.' + str(os.getpid()), 'w').close()\n"
               "while not os.path.exists(sys.argv[-1]): time.sleep(0.001)\n"
               "try:\n    {call}\n    print('OWNER')\n"
               "except I.FinalTestIntegrityError as e:\n    print('REFUSED', e)\n")


def _start_children(code, args, go):
    procs = [subprocess.Popen([sys.executable, "-B", "-c", code, ROOT, *args, str(go)], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) for _ in range(2)]
    deadline = time.time() + 120
    while len([f for f in os.listdir(go.parent) if f.startswith(go.name + ".ready.")]) < 2:   # both wait to start
        assert time.time() < deadline and all(p.poll() is None for p in procs)
        time.sleep(0.01)
    go.write_text("go", encoding="utf-8")
    return [p.communicate(timeout=300) for p in procs]


def test_two_concurrent_claims_of_one_run_root_have_one_owner(tmp_path):
    for i in range(3):
        code = CLAIM_CHILD.format(patch="", call="S.claim_run_root(sys.argv[2])")
        outs = _start_children(code, [str(tmp_path / f"root{i}")], tmp_path / f"go{i}")
        owners = [o for o, _ in outs if o.startswith("OWNER")]
        assert len(owners) == 1, outs
        assert sum(o.startswith("REFUSED") for o, _ in outs) == 1


def test_two_concurrent_setups_of_one_run_root_seal_one_record(raw, tmp_path):
    rec = _record(raw, tmp_path / "b.json")
    run = tmp_path / "run"
    call = f"S.run_setup(sys.argv[2], {str(run)!r}, {raw['guide']!r}, {raw['dev']!r}, {raw['test']!r})"
    code = CLAIM_CHILD.format(patch=PATCH_CONSTANTS, call=call)
    outs = _start_children(code, [rec], tmp_path / "go")
    results = [next(line.split()[0] for line in reversed(o.splitlines()) if line.startswith(("OWNER", "REFUSED")))
               for o, _ in outs]                                       # the producers also print their reports
    assert sorted(results) == ["OWNER", "REFUSED"], outs
    S.verify_run_root(rec, str(run), code_root=ROOT)


def test_setup_refuses_python_O(raw, tmp_path):
    rec = _record(raw, tmp_path / "b.json")
    call = f"S.run_setup(sys.argv[2], {str(tmp_path / 'run')!r}, {raw['guide']!r}, {raw['dev']!r}, {raw['test']!r})"
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from src.final_test import setup as S, integrity as I\n"
            f"try:\n    {call}\nexcept I.FinalTestIntegrityError as e:\n    print('REFUSED', e)\n")
    out = subprocess.run([sys.executable, "-O", "-B", "-c", code, ROOT, rec], capture_output=True, text=True,
                         check=True).stdout
    assert "REFUSED" in out and "python -O" in out
    assert not (tmp_path / "run").exists()


def test_code_map_producer_imports_without_running_anything():
    """S1 imports `build_code_map` from a script: its module level holds only imports, constants and definitions."""
    import ast
    path = os.path.join(ROOT, "scripts", "feature_selection", "code_map_and_feature_evidence.py")
    tree = ast.parse(open(path, encoding="utf-8").read())
    for node in tree.body:
        ok = isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.Assign)) or (
            isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)) or (
            isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'")
        assert ok, ast.unparse(node)[:80]
