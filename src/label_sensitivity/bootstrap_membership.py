"""Bootstrap cell membership of the E4 label experiment (input of `src/evaluation/make_bootstrap_cells.py`).

Writes the rows of every E4 cell from the canonical population table (populations.build) in long format, columns
`cell, row_id, collision_index`. `cell` is the cell tag of the E4 run (`run.eval_tag`), so the files
`boot_<cell>.npz` written by make_bootstrap_cells are found directly by `run.bootstrap_path`. Default cells:
`run.DEFAULT_CELLS` (never 2026). No new label, no new fit, no model output.

Usage (from the project root):
    .venv/Scripts/python.exe -m src.label_sensitivity.bootstrap_membership \
        data/processed/label_sensitivity/e4_canonical_populations.parquet data/processed/label_sensitivity
"""
import json
import os
import sys

import pandas as pd

from ..config import SPLIT_TEST
from .populations import _sha256, membership

OUT_COLS = ["cell", "row_id", "collision_index"]


def build_membership(canon, cells=None):
    """Canonical rows per cell (long table) and the list of counts. Row order: cell order, canonical order within."""
    from .run import DEFAULT_CELLS, _norm_cell, eval_tag      # run does not import this module; no cycle
    if SPLIT_TEST in set(canon["split"].unique()):
        raise RuntimeError("the canonical table contains test_2026 rows")
    parts, counts = [], []
    for c in (_norm_cell(c) for c in (cells or DEFAULT_CELLS)):    # _norm_cell refuses test_2026
        tag = eval_tag(c)
        r = membership(canon, c["split"], c["population"], c["h1"])
        if len(r) == 0:
            raise ValueError(f"{tag}: the cell has no rows")
        parts.append(pd.DataFrame({"cell": tag, "row_id": r["row_id"].astype(str).to_numpy(),
                                   "collision_index": r["collision_index"].astype(str).to_numpy()}))
        counts.append({"cell": tag, **c, "n": int(len(r)), "n_collisions": int(r["collision_index"].nunique())})
    out = pd.concat(parts, ignore_index=True)
    if out.duplicated(["cell", "row_id"]).any():
        raise ValueError("duplicate row_id within a cell")
    return out[OUT_COLS], counts


def main(canon_p, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    canon = pd.read_parquet(canon_p)
    out, counts = build_membership(canon)
    p_out = os.path.join(out_dir, "e4_bootstrap_membership.parquet")
    out.to_parquet(p_out, index=False)
    man = {"purpose": "input of src/evaluation/make_bootstrap_cells.py (B = 1000, seed = 20261128 set there)",
           "input": {"path": canon_p, "sha256": _sha256(canon_p)},
           "output": {"path": p_out, "sha256": _sha256(p_out), "rows": int(len(out)), "columns": OUT_COLS},
           "cells": counts,
           "usage": "python -m src.evaluation.make_bootstrap_cells "
                    "data/processed/label_sensitivity/e4_bootstrap_membership.parquet <output_folder>  ->  "
                    "boot_<cell>.npz (+ .json), bootstrap_cells_manifest.csv"}
    with open(os.path.join(out_dir, "e4_bootstrap_membership_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)
    return man


if __name__ == "__main__":
    for r in main(*sys.argv[1:3])["cells"]:
        print(r)
