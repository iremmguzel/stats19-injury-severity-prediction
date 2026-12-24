"""2026 labels and canonical table (setup step S8; src/final_test/build_test_labels_2026.py), synthetic data."""
import os
import subprocess
import sys

import pandas as pd
import pytest

from src.final_test import build_test_labels_2026 as C
from tests.test_target_cohort_split import meta


def _base(tmp_path):
    p = tmp_path / "base2026.parquet"
    meta([(5, "15/03/2026", 0, 3, 0.1), (5, "16/03/2026", 0, 2, 1.0)]).to_parquet(p, index=False)
    return p


def test_writes_labels_and_canonical(tmp_path):
    record = tmp_path / "release_integrity.json"
    record.write_text("{}", encoding="utf-8")
    lab_p, can_p = tmp_path / "labels_2026.parquet", tmp_path / "canonical_2026.parquet"
    lab, can = C.write_labels_and_canonical(_base(tmp_path), lab_p, can_p, str(record))
    assert set(lab.split) == {"test_2026"} and list(can.columns) == C.CANON_COLS and len(can) == len(lab) == 2
    assert pd.read_parquet(can_p).equals(C.canonical_from_labels(pd.read_parquet(lab_p)))
    with pytest.raises(PermissionError):
        C.write_labels_and_canonical(_base(tmp_path), lab_p, can_p, str(tmp_path / "missing.json"))


def test_no_command_line_outside_the_setup_flow(tmp_path):
    r = subprocess.run([sys.executable, "-m", C.__name__, str(_base(tmp_path)), str(tmp_path / "out")],
                       capture_output=True, text=True, cwd=str(C.ROOT))
    assert r.returncode != 0 and "src.final_test.setup" in r.stderr and not (tmp_path / "out").exists()


def test_label_code_is_bound_to_the_release_integrity_record(tmp_path):
    """The 2026 label code is part of the code the release integrity record fixes: it verifies against a record made
    from it, and a one-byte change is refused."""
    from src.final_test import integrity as I
    from tests import final_test_fixtures as F
    root = str(C.ROOT)
    label_code = sorted(os.path.relpath(str(p), root).replace(os.sep, "/") for p in C.LABEL_CODE_FILES.values())
    assert set(label_code) <= set(I.REQUIRED_CODE_FILES)
    record = I.load_integrity_record(F.write_record(tmp_path / "b.json", F.record_data(root)))
    I.verify_code(record, root, label_code)
    copy = tmp_path / "code"
    for rel in label_code:
        (copy / rel).parent.mkdir(parents=True, exist_ok=True)
        (copy / rel).write_bytes((C.ROOT / rel).read_bytes())
    I.verify_code(record, str(copy), label_code)
    (copy / label_code[0]).write_bytes((copy / label_code[0]).read_bytes() + b" ")
    with pytest.raises(I.FinalTestIntegrityError, match="differs from the release integrity record"):
        I.verify_code(record, str(copy), label_code)


def test_release_record_matches_label_code():
    """The published release integrity record fixes the 2026 label code. The record is written in the release step;
    until then this test fails on purpose (a missing record is not skipped)."""
    from src.final_test import integrity as I
    path = C.ROOT / "integrity" / "release_integrity.json"
    assert path.is_file(), f"{path} not found: the release integrity record has not been written yet"
    label_code = [os.path.relpath(str(p), str(C.ROOT)).replace(os.sep, "/") for p in C.LABEL_CODE_FILES.values()]
    I.verify_code(I.load_integrity_record(str(path)), str(C.ROOT), label_code)
