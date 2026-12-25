"""Generate the shared bootstrap files for all development evaluation cells in one run.

Input: a membership file (parquet or csv) with the columns `cell` and `collision_index`, one row per
casualty (a collision can appear several times).
Output: <out>/boot_<cell>.npz (+ .json) and <out>/bootstrap_cells_manifest.csv (cell, rows,
collisions, B, seed, file, sha256).

Usage: python -m src.evaluation.make_bootstrap_cells <membership_file> <output_dir>
"""
import csv, hashlib, os, re, sys
import pandas as pd
from .bootstrap import make_cluster_bootstrap, save_bootstrap
from ..config import EVAL_SEED, N_BOOT


def main(member_path, out):
    os.makedirs(out, exist_ok=True)
    m = pd.read_parquet(member_path) if str(member_path).endswith(".parquet") else pd.read_csv(member_path)
    rows = []
    for cell, g in m.groupby("cell", sort=True):
        # The 2026 hold-out set must not enter development bootstraps; its file is built separately
        # after the final-test lock.
        if "2026" in str(cell):
            raise SystemExit("2026 cells are not built here: the final-test bootstrap is created only after the final-test lock")
        bs = make_cluster_bootstrap(g["collision_index"].to_numpy(), B=N_BOOT, seed=EVAL_SEED)
        path = os.path.join(out, f"boot_{re.sub(r'[^A-Za-z0-9_.-]+', '_', str(cell))}.npz")
        save_bootstrap(bs, path, extra_meta={"cell": str(cell), "rows": int(len(g))})
        rows.append({"cell": cell, "rows": len(g), "collisions": bs["k"], "B": N_BOOT, "seed": EVAL_SEED,
                     "file": os.path.basename(path), "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()})
        print(rows[-1], flush=True)
    with open(os.path.join(out, "bootstrap_cells_manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:3])
