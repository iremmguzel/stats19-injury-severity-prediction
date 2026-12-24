"""Decision tree: training runs of the four E1 candidates.

Usage: python scripts/decision_tree/train_candidates.py <repository root> <analytic table> <output folder>"""
import json
import sys
import time

RUNS = ["E1_dt_d8_l50", "E1_dt_d12_l50", "E1_dt_dNone_l50", "E1_dt_baseline"]


def main(repo, table, out):
    sys.path.insert(0, repo)
    from src.runner import run_experiment
    for cid in RUNS:
        cfg = json.load(open(f"{repo}/configs/e1_model_comparison/{cid}.json", encoding="utf-8"))
        t = time.time()
        m = run_experiment(cfg, table, out)
        print(cid, "ok", round(time.time() - t, 1), "s; fit", m["fit_seconds"], "s")


if __name__ == "__main__":
    main(*sys.argv[1:4])
