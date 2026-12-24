"""Synthetic unit tests of the STATS19 table join (no real data is read).
Run: python -m pytest -q tests/test_join_stats19_tables.py"""
import os, sys, subprocess, hashlib
import pandas as pd
import pytest

from src.data.join_stats19_tables import join_and_check
from src.data.source_manifest import build_source_manifest
from src.final_test.build_base_table_2026 import filter_h1

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def toy(year=2026, dates=("15/01/2026", "30/06/2026", "01/07/2026")):
    n = len(dates)
    col = pd.DataFrame({"collision_index": [f"{year}0{i}" for i in range(n)], "collision_year": year,
                        "collision_ref_no": "x", "date": list(dates), "police_force": 1,
                        "collision_severity": 3, "collision_injury_based": 1, "speed_limit": 30})
    veh = pd.DataFrame({"collision_index": [f"{year}0{i}" for i in range(n) for _ in (0, 1)],
                        "collision_year": year, "collision_ref_no": "x",
                        "vehicle_reference": [1, 2] * n, "vehicle_type": 9})
    cas = pd.DataFrame({"collision_index": [f"{year}0{i}" for i in range(n)], "collision_year": year,
                        "collision_ref_no": "x", "vehicle_reference": 1, "casualty_reference": 1,
                        "casualty_severity": 3, "casualty_adjusted_severity_serious": 0.0,
                        "casualty_adjusted_severity_slight": 1.0, "casualty_injury_based": 1,
                        "enhanced_casualty_severity": -1})
    return col, veh, cas


def test_join_ok_one_row_per_casualty():
    base, q = join_and_check(*toy(), [2026])
    assert len(base) == 3 and q["row_id_unique"] and q["rows_equal_casualties"]


def test_duplicate_vehicle_key_stops():
    col, veh, cas = toy()
    with pytest.raises(AssertionError):
        join_and_check(col, pd.concat([veh, veh.iloc[:1]]), cas, [2026])


def test_orphan_casualty_stops():
    col, veh, cas = toy()
    cas.loc[0, "collision_index"] = "no_such_collision"
    with pytest.raises(AssertionError):
        join_and_check(col, veh, cas, [2026])


def test_minus1_key_stops():
    col, veh, cas = toy()
    cas.loc[0, "vehicle_reference"] = -1
    with pytest.raises(AssertionError):
        join_and_check(col, veh, cas, [2026])


def test_unexpected_year_stops():
    with pytest.raises(AssertionError):
        join_and_check(*toy(), [2025])


def test_2026_filter_keeps_only_jan_jun():
    col, veh, cas = filter_h1(*toy())
    assert list(col.date) == ["15/01/2026", "30/06/2026"]          # 01/07 excluded, boundaries included
    assert set(veh.collision_index) == set(cas.collision_index) == set(col.collision_index)


def test_2026_script_points_to_the_setup_flow(tmp_path):
    """The 2026 base table has no command line of its own: it is built only by the setup flow."""
    r = subprocess.run([sys.executable, "-m", "src.final_test.build_base_table_2026", str(tmp_path),
                        str(tmp_path / "out")], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0 and "src.final_test.setup" in r.stderr
    assert not (tmp_path / "out").exists()


ADJUSTMENT_NOTE = ("severity adjustment probabilities: model fitted on 2004-2025 data, no 2026 data; the 2025 final "
                   "values have not changed since first release (written confirmation from the DfT road safety statistics team)")
GUIDE_REMARK = "sheet name 2024_code_list, file name 2025: version not confirmed"
ROW_COUNT_REMARK = "row count from the schema check"


def source_inputs(tmp_path, blank=()):
    """Measured data manifest, documentation files and download manifest; notes of the rows in `blank` left empty."""
    raw = tmp_path / "raw"
    raw.mkdir()
    main = "data/raw/stats19"
    dm, rows = [], []
    for t in ("collision", "vehicle", "casualty"):
        f = f"dft-road-casualty-statistics-{t}-2025.csv"
        h = hashlib.sha256(t.encode()).hexdigest()
        dm.append({"table": t, "year": 2025, "file": f"2025/{f}", "rows": 1, "columns": 2, "size_bytes": 3, "sha256": h})
        rows.append({"key": t, "folder": main, "file": f, "sha256": h})
    for key, f in (("data_guide", "dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx"),
                   ("guidance", "dft-road-casualty-statistics-severity-adjustment-figure-guidance.docx")):
        (raw / f).write_bytes(key.encode())
        rows.append({"key": key, "folder": main, "file": f, "sha256": hashlib.sha256(key.encode()).hexdigest()})
    rows.append(dict(rows[0], key="live_check", folder="data/raw/live_check"))
    rows.append({"key": "provisional", "folder": "data/raw/stats19_provisional_2026h1",
                 "file": "dft-road-casualty-statistics-casualty-provisional-2026.csv", "sha256": "0" * 64})
    a = pd.DataFrame(rows).assign(url="https://example.invalid/f", downloaded_utc="2026-11-01T10:00:00Z", size_bytes=1)
    a["note"] = ["" if k in blank else f"note {k}" for k in a.key]
    keys = list(a.key)
    pd.DataFrame(dm).to_csv(tmp_path / "data_manifest.csv", index=False)
    a.drop(columns="key").to_csv(tmp_path / "download_manifest.csv", index=False)
    out = build_source_manifest(str(tmp_path / "data_manifest.csv"), str(raw), str(tmp_path / "download_manifest.csv"))
    out.to_csv(tmp_path / "source_manifest.csv", index=False)
    written = pd.read_csv(tmp_path / "source_manifest.csv", keep_default_na=False)
    return dict(zip(keys, written.note)), written


def test_source_manifest_appends_remarks_to_filled_notes(tmp_path):
    notes, written = source_inputs(tmp_path)
    assert notes == {"collision": "note collision", "vehicle": "note vehicle",
                     "casualty": f"note casualty; {ADJUSTMENT_NOTE}", "data_guide": f"note data_guide; {GUIDE_REMARK}",
                     "guidance": "note guidance", "live_check": "note live_check",
                     "provisional": f"note provisional; {ROW_COUNT_REMARK}"}
    assert list(written.dft_release_date[:3]) == ["30.07.2026"] * 3


@pytest.mark.parametrize("blank, expected", [
    ("casualty", ADJUSTMENT_NOTE), ("collision", ""), ("vehicle", ""), ("data_guide", GUIDE_REMARK),
    ("guidance", ""), ("live_check", ""), ("provisional", ROW_COUNT_REMARK)])
def test_source_manifest_accepts_an_empty_note(tmp_path, blank, expected):
    """pandas reads an empty note as NaN: the remark is written alone, without "nan" or a leading separator."""
    notes, _ = source_inputs(tmp_path, blank=(blank,))
    assert notes[blank] == expected
    assert all(v == f"note {k}" or v.startswith(f"note {k}; ") for k, v in notes.items() if k != blank)
