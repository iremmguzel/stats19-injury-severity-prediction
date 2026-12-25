"""E1 training runs of one model family: every configs/e1_model_comparison/E1_<family>_*.json (hgb, rf, dummy).
Paths in _paths.py.

Usage (from the repository root): python -m scripts.model_comparison.01_train_e1_models <family>"""
import glob
import json
import sys
import time

from scripts.model_comparison._paths import ANALYTIC_TABLE, E1_RUNS_DIR
from src.runner import run_experiment


def main(family):
    for f in sorted(glob.glob("configs/e1_model_comparison/E1_" + family + "_*.json")):
        cfg = json.load(open(f, encoding="utf-8"))
        t = time.time()
        run_experiment(cfg, ANALYTIC_TABLE, E1_RUNS_DIR)
        print(cfg["experiment_id"], round(time.time() - t, 1), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
