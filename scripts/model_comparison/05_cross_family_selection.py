"""Table of the four model families and the selection across families on 2024 validation concordant_ibrs; paired AP
differences HGB - RF, HGB - LR and RF - LR. Paths in _paths.py.

Usage (from the repository root): python -m scripts.model_comparison.05_cross_family_selection
Output: <E1_RUNS_DIR>/family_selection.json"""
import json

import pandas as pd

from scripts.model_comparison._paths import BOOTSTRAP_DIR, DT_PREDS_DIR, E1_RUNS_DIR, LR_RUNS_DIR
from src.evaluation import bootstrap as bt
from src.evaluation.metrics import evaluate, f1_optimal_threshold


def main():
    inputs = {"lr": f"{LR_RUNS_DIR}/preds/E1_lr_baseline.csv",
              "dt": f"{DT_PREDS_DIR}/E1_dt_d8_l50.csv",
              "rf": f"{E1_RUNS_DIR}/preds/E1_rf_ord_l20.csv",
              "hgb": f"{E1_RUNS_DIR}/preds/E1_hgb_lr005_l31.csv",
              "dummy": f"{E1_RUNS_DIR}/preds/E1_dummy_prior.csv"}
    P = {k: pd.read_csv(v) for k, v in inputs.items()}
    ref = P["hgb"]
    mask = ((ref.split == "val") & (ref.cohort == "concordant_ibrs")).to_numpy()
    y = ref.y_ref[mask].to_numpy()
    bs = bt.load_bootstrap(f"{BOOTSTRAP_DIR}/boot_val.npz", ref.collision_index[mask].to_numpy(), production=True)
    r = bt.select_across_model_families(y, {f: P[f].p_ksi[mask].to_numpy() for f in ("lr", "dt", "rf", "hgb")}, bs)
    print("selection across families ->", r["selected"], "best", r["best_ap"])
    rows = []
    for f in ("dummy", "lr", "dt", "rf", "hgb"):
        p = P[f].p_ksi[mask].to_numpy()
        e = evaluate(y, p, threshold=f1_optimal_threshold(y, p))
        t = next((t for t in r["table"] if t["id"] == f), None)
        rows.append({"family": f, "ap": round(e["ap"], 4), "roc_auc": round(e["roc_auc"], 4),
                     "brier": round(e["brier"], 4), "f1": round(e["f1"], 4), "precision": round(e["precision"], 4),
                     "recall": round(e["recall"], 4), "accuracy": round(e["accuracy"], 4), "cal_slope": e["cal_slope"],
                     "ece": round(e["ece"], 4), "threshold": round(e["threshold"], 4),
                     "dAP": None if t is None else round(t["delta"], 4), "lo": None if t is None else round(t["lo"], 4),
                     "hi": None if t is None else round(t["hi"], 4), "in_S": None if t is None else t["in_S"]})
    for x in rows:
        print(x)
    for a, b in (("hgb", "rf"), ("hgb", "lr"), ("rf", "lr")):    # paired differences, reported separately
        d = bt.paired_delta(y, P[a].p_ksi[mask].to_numpy(), P[b].p_ksi[mask].to_numpy(), bs, "ap")
        print(a, "-", b, {k: round(v, 4) for k, v in d.items()})
    json.dump({"selected": r["selected"], "best_ap": r["best_ap"], "selection_table": r["table"], "rows": rows,
               "inputs": inputs},
              open(f"{E1_RUNS_DIR}/family_selection.json", "w", encoding="utf-8"), indent=1, default=str,
              ensure_ascii=False)


if __name__ == "__main__":
    main()
