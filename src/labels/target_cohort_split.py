"""Target, cohort and split labels for every casualty row (no model training).

Input: the joined base_table.parquet (only metadata and label columns are read).

Usage (from the project root):
    python -m src.labels.target_cohort_split [base_table.parquet] [output folder]
Default: data/interim/joined/base_table.parquet -> data/processed/labels/

Outputs:
    labels.parquet          row_id, collision_index, vehicle_reference, casualty_reference, year, split, cohort,
                            ibrs_flag, y_raw, y_soft, y_soft_valid
    labels_manifest.json    acceptance checks, counts, input/output SHA-256
    cohort_counts.csv

Rules:
  - Every acceptance check is an assert; if one fails, NO output is written.
  - The cohort rule is in one place: cohort_of(). The fixed force list (34/44) and the official adoption calendar
    come from ibrs_flag_audit.py.
  - 2026 is not read here. 2026 labels are produced only in the setup flow under the release integrity record, by
    label_2026() applying the same rule to the 2026 base table; without that record the call is refused.
  - The label columns (y_raw, y_soft, cohort, ibrs_flag) are forbidden features; the runner's forbidden list stops them.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

from .ibrs_flag_audit import FIXED_DISCORDANT_FORCES, OFFICIAL  # single source of the cohort rules
from .soft_target import make_targets  # single source of the target rule

SPLIT_OF_YEAR = {2021: "train", 2022: "train", 2023: "train", 2024: "val", 2025: "seen_2025"}
SPLIT_2026 = "test_2026"
META_IN = ["row_id", "collision_index", "vehicle_reference", "casualty_reference", "year", "date", "police_force",
           "casualty_severity", "casualty_adjusted_severity_serious", "casualty_injury_based"]
OUT_COLS = ["row_id", "collision_index", "vehicle_reference", "casualty_reference", "year", "split", "cohort",
            "ibrs_flag", "y_raw", "y_soft", "y_soft_valid"]
NORTHANTS = 34

# Pre-registered cohort counts per year (concordant_ibrs, concordant_non_ibrs, discordant); the labels must reproduce them
EXPECTED_COHORTS = {
    2021: (66206, 27904, 34099), 2022: (73883, 28630, 32967), 2023: (74023, 27023, 31931),
    2024: (101193, 21616, 5463), 2025: (110093, 11380, 6410),
}
EXPECTED_TRAIN_ROWS = 396666          # training casualty rows, 2021-2023
EXPECTED_TWO_ROW_TRAIN = 73287        # training rows with 0 < y_soft < 1 (expanded to two rows for SOFT training)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cohort_of(police_force, ym, flag):
    """Assign the IBRS cohort. police_force: int Series, ym: 'YYYY-MM' Series, flag: bool Series.

    - if the injury-based flag and the official adoption calendar (month level) agree: concordant_ibrs /
      concordant_non_ibrs, otherwise discordant;
    - flag-1 rows of forces without an official adoption date are discordant (including new 2026 adopters);
    - police_force in {34, 44} with flag 0 -> discordant, in every year.
    """
    off = police_force.map({k: v[2] for k, v in OFFICIAL.items()})
    official_on = off.notna() & (ym >= off.fillna("9999-99"))
    out = pd.Series("discordant", index=police_force.index, dtype=object)
    out[flag & official_on] = "concordant_ibrs"
    out[~flag & ~official_on] = "concordant_non_ibrs"
    out[police_force.isin(FIXED_DISCORDANT_FORCES) & ~flag] = "discordant"
    return out


def label_table(meta, split_of_year=SPLIT_OF_YEAR):
    """meta: table with the META_IN columns. Returns the OUT_COLS table (no checks)."""
    ym = pd.to_datetime(meta["date"], format="%d/%m/%Y").dt.to_period("M").astype(str)
    flag = meta["casualty_injury_based"] == 1
    # the target rule lives in soft_target.make_targets (an invalid probability is flagged, the row is kept)
    t = make_targets(meta["casualty_severity"].to_numpy(), meta["casualty_adjusted_severity_serious"].to_numpy())
    out = pd.DataFrame({
        "row_id": meta["row_id"], "collision_index": meta["collision_index"],
        "vehicle_reference": meta["vehicle_reference"], "casualty_reference": meta["casualty_reference"],
        "year": meta["year"].astype(int),
        "split": meta["year"].astype(int).map(split_of_year),
        "cohort": cohort_of(meta["police_force"].astype(int), ym, flag),
        "ibrs_flag": flag.astype("int8"),
        "y_raw": t.y_raw.to_numpy(),
        "y_soft": t.y_soft.to_numpy(), "y_soft_valid": ~t.soft_invalid.to_numpy(),
    }, index=meta.index)
    return out[OUT_COLS]


def check(lab, meta):
    """Run the acceptance checks. Raises AssertionError on failure; returns the report dictionary."""
    r = {}
    assert lab.split.notna().all(), "a year has no split"
    assert lab.row_id.is_unique and lab.row_id.notna().all(), "row_id is not unique or is empty"
    # 1) cohort counts (pre-registered table)
    cc = lab.groupby(["year", "cohort"]).size().unstack(fill_value=0)
    r["cohort_counts"] = {int(y): {c: int(cc.loc[y].get(c, 0)) for c in
                                   ("concordant_ibrs", "concordant_non_ibrs", "discordant")} for y in cc.index}
    for y, (ci, cn, d) in EXPECTED_COHORTS.items():
        got = r["cohort_counts"].get(y)
        assert got == {"concordant_ibrs": ci, "concordant_non_ibrs": cn, "discordant": d}, \
            f"{y} cohort counts differ from the pre-registered counts: {got}"
    # 2) fixed list: no flag-0 row of force 34 or 44 can be concordant_non_ibrs
    pf = meta.police_force.astype(int)
    bad = (pf.isin(FIXED_DISCORDANT_FORCES) & (lab.ibrs_flag == 0) & (lab.cohort == "concordant_non_ibrs")).sum()
    r["force_34_44_flag0_concordant_non_ibrs"] = int(bad)
    assert bad == 0
    # 3) split sizes
    r["split_rows"] = {k: int(v) for k, v in lab.split.value_counts().items()}
    assert r["split_rows"]["train"] == EXPECTED_TRAIN_ROWS
    r["val_concordant_ibrs"] = int(((lab.split == "val") & (lab.cohort == "concordant_ibrs")).sum())
    assert r["val_concordant_ibrs"] == EXPECTED_COHORTS[2024][0]
    # 4) y_soft range and the fatal rule
    r["y_soft_invalid"] = int((~lab.y_soft_valid).sum())
    v = lab[lab.y_soft_valid]
    assert v.y_soft.between(0, 1).all(), "y_soft outside [0, 1]"
    fatal = meta.casualty_severity == 1
    assert (lab.y_soft[fatal] == 1).all(), "y_soft != 1 for a fatality"
    assert (lab.y_raw[fatal] == 1).all()
    # 5) y_soft == y_raw in concordant_ibrs (force 34 rows of 2024-25 are reported separately)
    ci = lab.y_soft_valid & (lab.cohort == "concordant_ibrs")
    neq = ci & (lab.y_soft != lab.y_raw)
    nh = neq & (pf == NORTHANTS) & lab.year.isin([2024, 2025])
    r["concordant_ibrs_soft_ne_raw"] = int(neq.sum())
    r["northants_2024_25_concordant_ibrs_n"] = int((ci & (pf == NORTHANTS) & lab.year.isin([2024, 2025])).sum())
    r["northants_2024_25_concordant_ibrs_soft_ne_raw"] = int(nh.sum())
    assert (neq & ~nh).sum() == 0, f"y_soft != y_raw in concordant_ibrs: {int((neq & ~nh).sum())} rows (outside force 34 in 2024-25)"
    # 6) HARD and SOFT use the same rows
    r["hard_soft_same_row_ids"] = bool(lab.y_raw.notna().all() and len(lab) == len(meta))
    assert r["hard_soft_same_row_ids"]
    # 7) no collision spans two splits
    r["collisions_in_multiple_splits"] = int(lab.groupby("collision_index").split.nunique().gt(1).sum())
    assert r["collisions_in_multiple_splits"] == 0
    # 8) size of the E4 two-row expansion (training rows)
    tr = lab[(lab.split == "train") & lab.y_soft_valid]
    r["train_two_row_records"] = int(((tr.y_soft > 0) & (tr.y_soft < 1)).sum())
    assert r["train_two_row_records"] == EXPECTED_TWO_ROW_TRAIN, r["train_two_row_records"]
    # information: KSI rates per split (2025 is descriptive only)
    r["pos_rate_y_raw"] = {s: round(float(g.y_raw.mean()), 4) for s, g in lab.groupby("split")}
    return r


def main(base_path="data/interim/joined/base_table.parquet", out_dir="data/processed/labels"):
    meta = pd.read_parquet(base_path, columns=META_IN)
    assert set(meta.year.astype(int).unique()) <= set(SPLIT_OF_YEAR), "base table has a year outside 2021-2025 (2026 is not allowed)"
    lab = label_table(meta)
    rep = check(lab, meta)
    # every check passed -> write
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lab.to_parquet(out / "labels.parquet", index=False)
    lab.groupby(["year", "split", "cohort"]).size().rename("n").reset_index().to_csv(out / "cohort_counts.csv", index=False)
    rep.update({"input": str(base_path), "input_sha256": sha256_file(base_path),
                "output_sha256": sha256_file(out / "labels.parquet"), "n_rows": len(lab), "columns": OUT_COLS,
                "rules": {"cohort": "flag and official adoption month agree -> concordant_ibrs / concordant_non_ibrs, "
                                    "otherwise discordant; flag 1 without an official date -> discordant; "
                                    "forces 34 and 44 with flag 0 -> discordant",
                          "fixed_discordant_forces": list(FIXED_DISCORDANT_FORCES),
                          "split": SPLIT_OF_YEAR, "y_raw": "casualty_severity in {1,2}",
                          "y_soft": "1 if fatal else casualty_adjusted_severity_serious; NaN + y_soft_valid=False if missing/out of [0,1]"},
                "data_2026_read": False})
    json.dump(rep, open(out / "labels_manifest.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


def label_2026(meta_2026, record_path):
    """Apply the same rules to the 2026 January-June base table (setup step S8, under the release integrity record).

    Refused when the record does not exist.
    """
    if not record_path or not os.path.exists(record_path):
        raise PermissionError("2026 labels are produced only under an existing release integrity record")
    dt = pd.to_datetime(meta_2026["date"], format="%d/%m/%Y")
    assert ((dt >= "2026-01-01") & (dt <= "2026-06-30")).all(), "the 2026 table has a collision outside January-June"
    return label_table(meta_2026, split_of_year={2026: SPLIT_2026})


if __name__ == "__main__":
    main(*sys.argv[1:3])
