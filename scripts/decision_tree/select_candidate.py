"""Decision tree: candidate selection with the collision-cluster bootstrap (simplicity rule) on 2024 validation
concordant_ibrs.

Usage: python scripts/decision_tree/select_candidate.py <repository root> <output folder> <boot_val.npz>
Output: <output folder>/candidate_selection_dt.json"""
import json
import sys

import pandas as pd


def main(repo, out, boot):
    sys.path.insert(0, repo)
    from src.evaluation import bootstrap as bt
    from src.models import dt
    cands = dt.CANDIDATES
    pr = {c["id"]: pd.read_csv(f"{out}/preds/E1_{c['id']}.csv") for c in cands}
    ref = pr[cands[0]["id"]]
    mask = (ref.split == "val") & (ref.cohort == "concordant_ibrs")
    for c in cands:
        assert (pr[c["id"]].row_id.values == ref.row_id.values).all()
    y = ref[mask].y_ref.to_numpy()
    cid = ref[mask].collision_index.to_numpy()
    bs = bt.load_bootstrap(boot, cid, production=True)
    r = bt.select_by_simplicity(y, {c["id"]: pr[c["id"]][mask].p_ksi.to_numpy() for c in cands}, cands, bs)
    rows = []
    for t in r["table"]:
        m = json.load(open(f"{out}/manifests/E1_{t['id']}.json", encoding="utf-8"))
        v, tr = m["metrics"]["val"], m["metrics"]["train_eval"]
        rows.append({"candidate": t["id"], "simplicity_rank": t["simplicity_rank"], "params": m["candidate"]["params"],
                     "val_AP": round(v["ap"], 4), "dAP_vs_best": round(t["delta"], 4),
                     "interval": [round(t["lo"], 4), round(t["hi"], 4)], "in_S": t["in_S"],
                     "val_Brier": round(v["brier"], 4), "roc_auc": round(v["roc_auc"], 4), "ece": round(v["ece"], 4),
                     "F1": round(v["f1"], 4), "precision": round(v["precision"], 4), "recall": round(v["recall"], 4),
                     "accuracy": round(v["accuracy"], 4), "threshold": v["threshold"], "tp": v["tp"], "fp": v["fp"],
                     "fn": v["fn"], "tn": v["tn"], "train_AP": round(tr["ap"], 4),
                     "gap_AP": round(m["metrics"]["overfit_gap"]["ap"], 4), "train_Brier": round(tr["brier"], 4),
                     "gap_Brier": round(m["metrics"]["overfit_gap"]["brier"], 4),
                     "cal_slope": (round(v["cal_slope"], 3)
                                   if v.get("cal_slope_defined", True) and v["cal_slope"] == v["cal_slope"] else None),
                     "fit_s": m["fit_seconds"], "model_sha256": m["model_sha256"],
                     "preds_sha256": m.get("preds_sha256"), "config_hash": m["config_hash"],
                     "fingerprint": m["train_fingerprint"]["fingerprint_sha256"]})
    res = {"best_ap": r["best_ap"], "selected": r["selected"],
           "eval": {"split": "val 2024", "cohort": "concordant_ibrs", "n": int(mask.sum()),
                    "pos_rate": round(float(y.mean()), 4)},
           "bootstrap": {"file": "boot_val.npz", "B": 1000, "seed": 20261128}, "rows": rows}
    json.dump(res, open(f"{out}/candidate_selection_dt.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False,
              default=str)
    print(json.dumps({k: res[k] for k in ("best_ap", "selected", "eval")}, ensure_ascii=False))
    print(pd.DataFrame(rows)[["candidate", "val_AP", "dAP_vs_best", "interval", "in_S", "val_Brier", "roc_auc", "F1",
                              "precision", "recall", "accuracy", "train_AP", "gap_AP", "cal_slope",
                              "fit_s"]].to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
