"""2026 final test analysis: AP with 95% collision-cluster bootstrap intervals for the ten models and paired AP
differences against HGB, on 2026 concordant_ibrs. Reads the output of scripts/final_test/evaluate_final_test.py.
Paths in _paths.py.

Usage (from the repository root): python -m scripts.model_comparison.08_final_test_analysis
Output: <FINAL_TEST_DIR>/boot_test_2026.npz (+ .json) and final_test_analysis.json"""
import json

import numpy as np
import pandas as pd

from scripts.model_comparison._paths import FINAL_TEST_DIR
from src.evaluation import bootstrap as bt

METRICS = ("ap", "brier", "roc_auc", "accuracy", "precision", "recall", "f1", "tp", "fp", "fn", "tn", "threshold",
           "cal_slope", "ece")
COMPARED_WITH_HGB = ("E1_rf_ord_l20", "E1_lr_baseline", "E1_dt_d8_l50", "E2_hgb_S2", "E2_hgb_S1")


def main():
    F = FINAL_TEST_DIR
    S = json.load(open(f"{F}/final_test_summary.json", encoding="utf-8"))
    P = {s["experiment_id"]: pd.read_csv(f"{F}/preds/{s['experiment_id']}.csv") for s in S}
    ref = P["E1_hgb_lr005_l31"]
    mask = ((ref.split == "test_2026") & (ref.cohort == "concordant_ibrs")).to_numpy()
    y = ref.y_ref[mask].to_numpy().astype(float)
    cid = ref.collision_index[mask].to_numpy()
    for k in P:
        assert (P[k].row_id.to_numpy() == ref.row_id.to_numpy()).all()
    bs = bt.make_cluster_bootstrap(cid, B=1000, seed=20261128)
    bt.save_bootstrap(bs, f"{F}/boot_test_2026.npz",
                      extra_meta={"cell": "test_2026_concordant_ibrs", "rows": int(mask.sum())})
    W = list(bt.iter_weights(bs))
    out = {"n": int(mask.sum()), "pos_rate": float(y.mean()), "k_collisions": int(bs["k"]), "models": {}}
    for s in S:
        e = s["experiment_id"]
        p = P[e].p_ksi[mask].to_numpy()
        a = np.array([bt.ap_w(y, p, w) for w in W])
        out["models"][e] = {**{k: s[k] for k in METRICS},
                            "ap_lo": float(np.percentile(a, 2.5)), "ap_hi": float(np.percentile(a, 97.5))}
    hg = P["E1_hgb_lr005_l31"].p_ksi[mask].to_numpy()
    out["delta_vs_hgb"] = {}
    for e in COMPARED_WITH_HGB:
        out["delta_vs_hgb"][e] = bt.paired_delta(y, hg, P[e].p_ksi[mask].to_numpy(), bs, "ap")
    json.dump(out, open(f"{F}/final_test_analysis.json", "w", encoding="utf-8"), indent=1, default=float)
    print("n", out["n"], "KSI", round(out["pos_rate"], 4), "collisions", out["k_collisions"])
    for e, m in out["models"].items():
        print(f"{e:22s} AP {m['ap']:.4f} [{m['ap_lo']:.4f}-{m['ap_hi']:.4f}] Brier {m['brier']:.4f} "
              f"AUC {m['roc_auc']:.3f} P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f} "
              f"Acc {m['accuracy']:.3f} slope {m['cal_slope']:.2f} ece {m['ece']:.3f}")
    for e, d in out["delta_vs_hgb"].items():
        print("HGB -", e, {k: round(v, 4) for k, v in d.items()})


if __name__ == "__main__":
    main()
