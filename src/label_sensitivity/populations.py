"""Canonical evaluation populations of the E4 label experiment.

Two membership columns are added to the label table; there is no new label and no new fit:
  - `ibrs_flag`  : already in the label table. Secondary population "ibrs_flag" = ibrs_flag == 1 (pilot definition).
  - `first_half` : collision date 1 January - 30 June (2025 January-June subset, the same calendar months as the 2026
                   test period). The date comes from the joined base table.
The "all" population is every row of a split. The main population is `concordant_ibrs`.
There are no 2026 rows (the input tables hold only 2021-2025); if there are, the script stops.

Usage (from the project root):
    .venv/Scripts/python.exe -m src.label_sensitivity.populations data/interim/joined/base_table.parquet \
        data/processed/labels/labels.parquet data/processed/label_sensitivity
"""
import hashlib
import json
import os
import sys

import pandas as pd

from ..config import EVAL_COHORT, SPLIT_TEST

OUT_COLS = ["row_id", "collision_index", "year", "split", "cohort", "ibrs_flag", "first_half", "y_raw"]
POPULATIONS = ("concordant_ibrs", "ibrs_flag", "all")


def _sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def build(base, labels):
    """base: joined base table (row_id, year, date 'dd/mm/yyyy'); labels: label table. Returns the OUT_COLS table in the
    row order of the label table."""
    if SPLIT_TEST in set(labels["split"].unique()):
        raise RuntimeError("the label table contains test_2026 rows")
    if len(base) != len(labels) or base["row_id"].duplicated().any() or labels["row_id"].duplicated().any():
        raise ValueError("base table and label table rows are not one-to-one")
    b = base[["row_id", "year", "date"]].set_index("row_id")
    if not set(b.index) == set(labels["row_id"]):
        raise ValueError("base table and label table have different row_id sets")
    b = b.loc[labels["row_id"]]
    d = pd.to_datetime(b["date"], format="%d/%m/%Y", errors="raise")
    if not (d.dt.year.to_numpy() == labels["year"].to_numpy()).all() or not (b["year"].to_numpy() == labels["year"].to_numpy()).all():
        raise ValueError("the year of the date does not match the label table year")
    out = labels.copy()
    out["first_half"] = (d.dt.month <= 6).to_numpy()
    return out[OUT_COLS].reset_index(drop=True)


def membership(canon, split, population=EVAL_COHORT, h1=False):
    """Canonical rows of one (split, population, H1) cell."""
    if population not in POPULATIONS:
        raise ValueError(f"unknown population: {population} (allowed: {POPULATIONS})")
    m = canon["split"] == split
    if population == "concordant_ibrs":
        m &= canon["cohort"] == EVAL_COHORT
    elif population == "ibrs_flag":
        if "ibrs_flag" not in canon:
            raise ValueError("the ibrs_flag population needs the ibrs_flag column in the canonical table")
        m &= canon["ibrs_flag"] == 1
    if h1:
        if "first_half" not in canon:
            raise ValueError("the H1 subset needs the first_half column in the canonical table (populations.build)")
        m &= canon["first_half"].astype(bool)
    return canon[m]


def counts(canon):
    rows = []
    for split in sorted(canon["split"].unique()):
        for pop in POPULATIONS:
            for h1 in (False, True):
                r = membership(canon, split, pop, h1)
                rows.append({"split": split, "population": pop, "h1": h1, "n": int(len(r)),
                             "n_collisions": int(r["collision_index"].nunique()), "pos_rate": float(r["y_raw"].mean())})
    return rows


def main(base_p, labels_p, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    labels = pd.read_parquet(labels_p)
    if SPLIT_TEST in set(labels["split"].unique()):
        raise RuntimeError("the label table contains test_2026 rows")
    base = pd.read_parquet(base_p, columns=["row_id", "year", "date"])
    canon = build(base, labels)
    p_out = os.path.join(out_dir, "e4_canonical_populations.parquet")
    canon.to_parquet(p_out, index=False)
    man = {"inputs": {"base_table": {"path": base_p, "sha256": _sha256(base_p)},
                      "labels": {"path": labels_p, "sha256": _sha256(labels_p)}},
           "output": {"path": p_out, "sha256": _sha256(p_out), "rows": int(len(canon)), "columns": OUT_COLS},
           "definitions": {"concordant_ibrs": "cohort == concordant_ibrs (main population)",
                           "ibrs_flag": "ibrs_flag == 1 (secondary population, pilot definition)",
                           "all": "every row of the split (secondary population)",
                           "first_half": "collision month <= 6 (2025 January-June subset)"},
           "counts": counts(canon)}
    with open(os.path.join(out_dir, "e4_canonical_populations_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)
    return man


if __name__ == "__main__":
    m = main(*sys.argv[1:4])
    for r in m["counts"]:
        if r["split"] != "train":
            print(r)
