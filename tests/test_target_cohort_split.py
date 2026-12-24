"""Synthetic unit tests of the target, cohort and split labels (no real data is read).
Run: python -m pytest -q tests/test_target_cohort_split.py"""
import json

import numpy as np
import pandas as pd
import pytest

from src.config import SPLITS_DEV, forbidden_columns
from src.labels import target_cohort_split as A
from src.labels.ibrs_flag_audit import FIXED_DISCORDANT_FORCES


def meta(rows):
    """rows: (police_force, 'dd/mm/yyyy', flag, severity, adj_serious)"""
    df = pd.DataFrame(rows, columns=["police_force", "date", "casualty_injury_based", "casualty_severity",
                                     "casualty_adjusted_severity_serious"])
    n = len(df)
    df["year"] = df.date.str[-4:].astype(int)
    df["collision_index"] = [f"{y}X{i:05d}" for i, y in enumerate(df.year)]
    df["vehicle_reference"] = 1
    df["casualty_reference"] = 1
    df["row_id"] = df.collision_index + "_1_1"
    return df[A.META_IN]


def test_cohort_rule_k1():
    # 20 = West Midlands (official 2015-11); 5 = Merseyside (no official date); 6 = GMP (official 2021-02)
    m = meta([(20, "10/03/2022", 1, 3, 0.0),    # flag 1, officially adopted -> concordant_ibrs
              (20, "10/03/2022", 0, 3, 0.2),    # flag 0, officially adopted -> discordant
              (5, "10/03/2022", 0, 3, 0.2),     # flag 0, no official date -> concordant_non_ibrs
              (5, "10/03/2022", 1, 3, 0.0),     # flag 1, no official date -> discordant
              (6, "15/01/2021", 0, 3, 0.1),     # before the adoption month -> concordant_non_ibrs
              (6, "15/02/2021", 1, 3, 0.0)])    # in the adoption month, month level -> concordant_ibrs
    c = A.label_table(m).cohort.tolist()
    assert c == ["concordant_ibrs", "discordant", "concordant_non_ibrs", "discordant",
                 "concordant_non_ibrs", "concordant_ibrs"]


def test_fixed_list_34_44_any_year():
    assert tuple(FIXED_DISCORDANT_FORCES) == (34, 44)
    rows = [(f, f"01/06/{y}", 0, 3, 0.0) for f in (34, 44) for y in (2021, 2023, 2024, 2025, 2026)]
    rows += [(34, "01/06/2024", 1, 2, 1.0)]     # flag 1 after the official 2024-01 date -> concordant_ibrs (the rule is for flag 0 only)
    lab = A.label_table(meta(rows), split_of_year={**A.SPLIT_OF_YEAR, 2026: "test_2026"})
    assert (lab.cohort.iloc[:-1] == "discordant").all()
    assert lab.cohort.iloc[-1] == "concordant_ibrs"


def test_met_flag0_discordant():
    lab = A.label_table(meta([(1, "01/05/2022", 0, 2, 1.0)]))
    assert lab.cohort.iloc[0] == "discordant"


def test_targets():
    m = meta([(5, "01/01/2022", 0, 1, 0.0),     # fatal: probability 0 but y_soft = 1
              (5, "01/01/2022", 0, 2, 1.0),
              (5, "01/01/2022", 0, 3, 0.37),
              (20, "01/01/2022", 1, 3, 0.0)])
    lab = A.label_table(m)
    assert lab.y_raw.tolist() == [1, 1, 0, 0]
    assert lab.y_soft.tolist() == [1.0, 1.0, 0.37, 0.0]
    assert lab.y_soft_valid.all()


def test_invalid_probability_flagged_not_dropped():
    m = meta([(5, "01/01/2022", 0, 3, np.nan), (5, "01/01/2022", 0, 3, 1.4), (5, "01/01/2022", 0, 1, np.nan)])
    lab = A.label_table(m)
    assert lab.y_soft_valid.tolist() == [False, False, True]   # a fatality needs no probability
    assert len(lab) == 3 and lab.y_soft.iloc[:2].isna().all()


def test_split_mapping_and_runner_contract():
    m = meta([(5, f"01/01/{y}", 0, 3, 0.1) for y in (2021, 2022, 2023, 2024, 2025)])
    lab = A.label_table(m)
    assert lab.split.tolist() == ["train", "train", "train", "val", "seen_2025"]
    assert set(lab.split) <= set(SPLITS_DEV)                     # runner development mode
    # label and metadata columns must be caught by the runner's forbidden list
    # (y_soft_valid is checked in the preprocessing tests; the runner only puts the feature list into X)
    assert set(forbidden_columns(A.OUT_COLS)) >= {"y_raw", "y_soft", "cohort", "ibrs_flag", "row_id",
                                                  "collision_index", "year"}


def test_check_fails_and_main_writes_nothing(tmp_path):
    m = meta([(5, "01/01/2022", 0, 3, 0.1)])
    p = tmp_path / "base.parquet"
    m.to_parquet(p, index=False)
    out = tmp_path / "out"
    with pytest.raises(AssertionError):
        A.main(str(p), str(out))                                 # counts differ from the pre-registered table -> stop
    assert not out.exists() or not any(out.iterdir())


def test_main_rejects_2026_rows(tmp_path):
    m = meta([(5, "01/01/2026", 0, 3, 0.1)])
    p = tmp_path / "base.parquet"
    m.to_parquet(p, index=False)
    with pytest.raises(AssertionError, match="2026"):
        A.main(str(p), str(tmp_path / "out"))


def test_2026_labels_require_the_release_integrity_record(tmp_path):
    m = meta([(5, "15/03/2026", 0, 3, 0.1)])
    with pytest.raises(PermissionError):
        A.label_2026(m, None)
    record = tmp_path / "release_integrity.json"
    record.write_text("{}")
    assert A.label_2026(m, str(record)).split.iloc[0] == "test_2026"


def test_2026_h1_filter_enforced(tmp_path):
    record = tmp_path / "release_integrity.json"
    record.write_text("{}")
    ok = meta([(5, "30/06/2026", 0, 3, 0.1)])
    A.label_2026(ok, str(record))
    with pytest.raises(AssertionError):
        A.label_2026(meta([(5, "01/07/2026", 0, 3, 0.1)]), str(record))


def test_concordant_ibrs_soft_equals_raw_detected():
    # flag 1 and officially adopted, but an intermediate probability -> check() counts it as a violation
    m = meta([(20, "01/01/2022", 1, 3, 0.3)])
    lab = A.label_table(m)
    ci = lab.cohort == "concordant_ibrs"
    assert ci.iloc[0] and lab.y_soft.iloc[0] != lab.y_raw.iloc[0]
