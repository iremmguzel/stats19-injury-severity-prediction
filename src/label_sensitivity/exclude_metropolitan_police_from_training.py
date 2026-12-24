"""Met-excluded training table of the E4 sensitivity analysis.

From the development analytic table only the **train** rows of the Metropolitan Police (police_force = 1) are removed;
val and seen_2025 stay as they are. The runner therefore fits on training rows without Met, and the evaluation uses
the full 2024 `concordant_ibrs` population (Met included). 2026 is not read.
police_force comes from the joined base table by `row_id` (it is not in the analytic table; it is neither a feature
nor a forbidden column, only used to select rows).

Usage: python -m src.label_sensitivity.exclude_metropolitan_police_from_training
"""
import argparse
import json
import os
import sys

import pandas as pd

from ..runner import sha256_file

MET_FORCE = 1
SRC = os.path.join("data", "processed", "analytic", "analytic_table_dev.parquet")
BASE = os.path.join("data", "interim", "joined", "base_table.parquet")
OUT = os.path.join("data", "processed", "label_sensitivity", "analytic_table_dev_met_excluded.parquet")


def drop_met_train(table, police_force):
    """table: analytic table; police_force: row_id -> police_force (DataFrame). Removes only the Met training rows."""
    pf = table[["row_id"]].merge(police_force, on="row_id", how="left")["police_force"]
    if pf.isna().any():
        raise ValueError(f"{int(pf.isna().sum())} rows have no police_force")
    drop = (table["split"].to_numpy() == "train") & (pf.to_numpy() == MET_FORCE)
    return table[~drop].reset_index(drop=True), int(drop.sum())


def build(src=SRC, base=BASE, out=OUT):
    t = pd.read_parquet(src)
    if "test_2026" in set(t["split"]):
        raise ValueError("the table contains 2026 rows")
    pf = pd.read_parquet(base, columns=["row_id", "police_force"])
    pf["police_force"] = pf["police_force"].astype(int)
    met_rows = t[["row_id", "split", "cohort"]].merge(pf, on="row_id")
    met_train = met_rows[(met_rows.split == "train") & (met_rows.police_force == MET_FORCE)]
    res, n_drop = drop_met_train(t, pf)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    res.to_parquet(out, index=False)
    man = {"source": src, "source_sha256": sha256_file(src), "base_table_sha256": sha256_file(base), "output": out,
           "output_sha256": sha256_file(out),
           "rule": "train rows with police_force = 1 removed; val and seen_2025 unchanged",
           "train_rows_before": int((t.split == "train").sum()), "met_train_rows_removed": n_drop,
           "met_train_rows_by_cohort": met_train.cohort.value_counts().to_dict(),
           "train_rows_after": int((res.split == "train").sum()),
           "val_rows": int((res.split == "val").sum()), "seen_2025_rows": int((res.split == "seen_2025").sum())}
    with open(out.replace(".parquet", "_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)
    return man


def main(argv=None):
    argparse.ArgumentParser(description="Met-excluded training table (E4 sensitivity analysis)").parse_args(argv)
    print(json.dumps(build(), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
