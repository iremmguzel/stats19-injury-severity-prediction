"""Candidate selection within one model family (simplicity rule with the collision-cluster bootstrap) on 2024
validation concordant_ibrs. Paths in _paths.py.

Usage (from the repository root): python -m scripts.model_comparison.02_within_family_selection <family>
Output: <E1_RUNS_DIR>/candidate_selection_<family>.json"""
import json
import os
import sys

import numpy as np
import pandas as pd

from scripts.model_comparison._paths import BOOTSTRAP_DIR, E1_RUNS_DIR
from src.evaluation import bootstrap as bt
from src.models import FAMILIES


def main(family):
    out = E1_RUNS_DIR
    cands = FAMILIES[family].CANDIDATES
    P = {c["id"]: pd.read_csv(f"{out}/preds/E1_{c['id']}.csv") for c in cands}
    v = P[cands[0]["id"]]
    mask = ((v.split == "val") & (v.cohort == "concordant_ibrs")).to_numpy()
    y = v.y_ref[mask].to_numpy()
    cid = v.collision_index[mask].to_numpy()
    for k in P:
        assert (P[k].row_id.to_numpy() == v.row_id.to_numpy()).all()
    bs = bt.load_bootstrap(f"{BOOTSTRAP_DIR}/boot_val.npz", cid, production=True)
    r = bt.select_by_simplicity(y, {k: P[k].p_ksi[mask].to_numpy() for k in P}, cands, bs)
    rows = []
    for t in r["table"]:
        m = json.load(open(f"{out}/manifests/E1_{t['id']}.json", encoding="utf-8"))
        mv = m["metrics"]["val"]
        rows.append({"candidate": t["id"], "simplicity_rank": t["simplicity_rank"], "params": m["params_used"],
                     "val_AP": round(mv["ap"], 4), "dAP_vs_best": round(t["delta"], 4),
                     "interval": [round(t["lo"], 4), round(t["hi"], 4)], "in_S": t["in_S"],
                     "val_Brier": round(mv["brier"], 4), "F1": round(mv.get("f1", np.nan), 4),
                     "precision": round(mv.get("precision", np.nan), 4), "recall": round(mv.get("recall", np.nan), 4),
                     "accuracy": round(mv.get("accuracy", np.nan), 4), "threshold": mv.get("threshold"),
                     "train_AP": round(m["metrics"]["train_eval"]["ap"], 4),
                     "gap_AP": round(m["metrics"]["overfit_gap"]["ap"], 4),
                     "cal_slope": round(mv.get("cal_slope", np.nan), 3), "fit_s": m["fit_seconds"],
                     "model_mb": round(os.path.getsize(m["model_path"]) / 1e6, 1)})
    res = {"best_ap": r["best_ap"], "selected": r["selected"], "rows": rows}
    print(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    json.dump(res, open(f"{out}/candidate_selection_{family}.json", "w", encoding="utf-8"), indent=1,
              ensure_ascii=False, default=str)


if __name__ == "__main__":
    main(sys.argv[1])
