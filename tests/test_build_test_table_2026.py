"""2026 test table (setup step S9). No 2026 data are read.
Tests 1-4: small synthetic tables. Test 5 (equivalence, optional): 2024 validation rows labelled "as 2026" go through the
2026 code; the features must equal those of the same rows in the development table."""
import os, sys, json, subprocess
import numpy as np, pandas as pd
import pytest

from src.data import preprocessing as P
from src.final_test import build_test_table_2026 as T

UNK = {"junction_control": [9], "vehicle_type": [99]}


def synth(n, split="test_2026", **over):
    d = {f: [1] * n for f in P.FEATURES if f != "hour"}
    d["time"] = ["08:15"] * n
    d.update(over)
    base = pd.DataFrame(d); base["row_id"] = [f"r{i}" for i in range(n)]
    base["collision_index"] = [f"c{i}" for i in range(n)]; base["vehicle_reference"] = 1
    lab = pd.DataFrame({"row_id": base.row_id, "collision_index": [f"c{i}" for i in range(n)], "vehicle_reference": 1,
                        "split": split, "cohort": "concordant_ibrs", "ibrs_flag": np.int8(1), "y_raw": 0, "y_soft": 0.0, "y_soft_valid": True})
    return base, lab


# 1) The rare-category map is not learnt from 2026: a code rare in training -> 900 even if frequent in 2026; a code
#    frequent in training is kept even if rare in 2026
def test_rare_map_frozen_from_train():
    base, lab = synth(300, vehicle_type=[18] * 250 + [9] * 50)
    t, q = T.make_test_table(base, lab, UNK, {"vehicle_type": {18: 43}})
    assert (t.vehicle_type == 900).sum() == 250 and (t.vehicle_type == 9).sum() == 50
    assert q["rare_rows_2026"] == {"vehicle_type": 250}


# 2) Same cleaning function as the development table: -1 / unknown -> NaN, structural rules
def test_same_cleaning_as_dev():
    base, lab = synth(4, junction_detail=[0, 0, 3, 3], junction_control=[-1, 9, -1, 2], vehicle_type=[1, 99, 9, 9],
                      engine_capacity_cc=[-1, -1, 1600, -1])
    t, _ = T.make_test_table(base, lab, UNK, {})
    X = P.clean_features(base, UNK)
    pd.testing.assert_frame_equal(t[P.FEATURES].reset_index(drop=True), X.reset_index(drop=True))
    assert t.junction_control[0] == 0 and np.isnan(t.junction_control[1]) and t.engine_capacity_cc[0] == 0


# 3) A wrong split or unmatched rows are refused
def test_rejects_wrong_split_and_mismatch():
    base, lab = synth(3, split="val")
    with pytest.raises(AssertionError):
        T.make_test_table(base, lab, UNK, {})
    base, lab = synth(3)
    with pytest.raises(AssertionError):
        T.make_test_table(base, lab.iloc[:2], UNK, {})


# 4) The rare-category map of another development table cannot be used; no command line outside the setup flow
def test_requires_the_development_table_and_the_setup_flow(tmp_path):
    with pytest.raises(ValueError, match="another table"):
        T.load_train_rare_map({"output": {"sha256": "abc"}, "rare_map_train_counts": {}})
    r = subprocess.run([sys.executable, "-m", T.__name__, "b.parquet", "l.parquet", "k.csv", "m.json",
                        str(tmp_path / "out")], capture_output=True, text=True,
                       cwd=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    assert r.returncode != 0 and "src.final_test.setup" in r.stderr and not (tmp_path / "out").exists()


# Compare all validation rows from the local development build through both table builders.
# Only this optional check reads local development files. It never reads 2026 observations.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV = os.path.join(ROOT, "data", "processed", "analytic")
BASE = os.path.join(ROOT, "data", "interim", "joined", "base_table.parquet")
LAB = os.path.join(ROOT, "data", "processed", "labels", "labels.parquet")
KM = os.path.join(ROOT, "data", "processed", "feature_selection", "code_map.csv")
ANALYTIC = os.path.join(DEV, "analytic_table_dev.parquet")
MANIFEST = os.path.join(DEV, "feature_manifest.json")
DEV_FILES = (BASE, LAB, KM, ANALYTIC, MANIFEST)


@pytest.mark.skipif(not all(os.path.isfile(p) for p in DEV_FILES), reason="development files not available")
def test_equivalence_on_2024_val_rows():
    with open(MANIFEST, encoding="utf-8") as fh:
        man = json.load(fh)
    rare = T.load_train_rare_map(man, dev_sha=P.sha256(ANALYTIC))
    dev = pd.read_parquet(ANALYTIC)
    lab = pd.read_parquet(LAB)
    lab = lab[lab.split == "val"].copy()
    lab["split"] = "test_2026"
    base = pd.read_parquet(BASE)
    base = base[base.row_id.isin(lab.row_id)]
    t, _ = T.make_test_table(base, lab, P.load_unknown_codes(KM), rare)
    actual = t.set_index("row_id", verify_integrity=True)[P.FEATURES].sort_index()
    expected = dev[dev.split == "val"].set_index("row_id", verify_integrity=True)[P.FEATURES].sort_index()
    pd.testing.assert_frame_equal(actual, expected, check_dtype=True, check_exact=True)
    assert len(actual) == len(expected) > 100000
