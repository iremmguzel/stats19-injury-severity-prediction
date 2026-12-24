"""Bootstrap analysis of the E2 and E3 runs against the E1 reference HGB on 2024 validation concordant_ibrs.

E2 is a selection experiment (simplicity rule; order S0 -> S2 -> S1). E3 is not a selection experiment: ranking (AP)
and calibration (Brier) are reported separately as paired differences against natural sampling.

Usage: python scripts/missing_data_and_balancing/analyze.py <repository root> <output folder> \
    <reference HGB run folder> <boot_val.npz>
Output: <output folder>/e2_e3_results.json"""
import json
import sys

import pandas as pd

REF = "S0 / natural (E1 ref)"
E2_E3_RUNS = ["E2_hgb_S1", "E2_hgb_S2", "E3_hgb_undersample", "E3_hgb_class_weight"]
ZERO = {"delta": 0.0, "lo": 0.0, "hi": 0.0}


def undersampling_counts(ref_manifest, undersample_manifest):
    """Training class counts before and after random undersampling of the majority class to the minority count: after
    the resampling both classes have n_train_fit / 2 rows, the minority class is unchanged and the majority class had the
    rest of the reference run's training rows (the same training rows)."""
    minority = undersample_manifest["n_train_fit"] // 2
    assert 2 * minority == undersample_manifest["n_train_fit"]
    return {"before": {"0": ref_manifest["n_train_fit"] - minority, "1": minority},
            "after": {"0": minority, "1": minority}}


def main(repo, out, ref_dir, boot):
    sys.path.insert(0, repo)
    from sklearn.metrics import average_precision_score as aps
    from src.evaluation import bootstrap as bt
    P = {REF: (f"{ref_dir}/preds/E1_hgb_lr005_l31.csv", f"{ref_dir}/manifests/E1_hgb_lr005_l31.json")}
    for e in E2_E3_RUNS:
        P[e] = (f"{out}/preds/{e}.csv", f"{out}/manifests/{e}.json")
    pr = {k: pd.read_csv(v[0]) for k, v in P.items()}
    mf = {k: json.load(open(v[1], encoding="utf-8")) for k, v in P.items()}
    ref = pr[REF]
    for k in pr:
        assert (pr[k].row_id.values == ref.row_id.values).all() and (pr[k].y_ref.values == ref.y_ref.values).all()
    mask = (ref.split == "val") & (ref.cohort == "concordant_ibrs")
    y = ref[mask].y_ref.to_numpy()
    bs = bt.load_bootstrap(boot, ref[mask].collision_index.to_numpy(), production=True)
    p = {k: pr[k][mask].p_ksi.to_numpy() for k in pr}
    mni = (ref.split == "val") & (ref.cohort == "concordant_non_ibrs")
    yni = ref[mni].y_ref.to_numpy()

    def row(k):
        m = mf[k]
        v, tr = m["metrics"]["val"], m["metrics"]["train_eval"]
        return {"run": k, "config_hash": m["config_hash"], "val_AP": round(v["ap"], 4), "roc_auc": round(v["roc_auc"], 4),
                "brier": round(v["brier"], 4), "ece": round(v["ece"], 4), "cal_slope": round(v["cal_slope"], 3),
                "cal_intercept": round(v.get("cal_intercept", float("nan")), 3), "mean_pred": round(v["mean_pred"], 4),
                "obs_rate": round(v["obs_rate"], 4), "threshold": round(v["threshold"], 4),
                "precision": round(v["precision"], 4), "recall": round(v["recall"], 4), "F1": round(v["f1"], 4),
                "accuracy": round(v["accuracy"], 4), "tp": v["tp"], "fp": v["fp"], "fn": v["fn"], "tn": v["tn"],
                "train_AP": round(tr["ap"], 4), "gap_AP": round(m["metrics"]["overfit_gap"]["ap"], 4),
                "AP_non_ibrs_secondary": round(float(aps(yni, pr[k][mni].p_ksi)), 4),
                "n_train_fit": m["n_train_fit"], "fit_s": m["fit_seconds"], "model_sha256": m["model_sha256"],
                "preds_sha256": m["preds_sha256"], "fingerprint": m["train_fingerprint"]["fingerprint_sha256"],
                "n_fit_warnings": len(m["fit_warnings"])}

    # E2: simplicity rule, order S0 -> S2 -> S1
    e2_candidates = [{"id": REF, "simplicity_rank": 1, "order": 1},
                     {"id": "E2_hgb_S2", "simplicity_rank": 2, "order": 2},
                     {"id": "E2_hgb_S1", "simplicity_rank": 3, "order": 3}]
    e2_selection = bt.select_by_simplicity(y, p, e2_candidates, bs)
    e2 = [{**row(t["id"]), "dAP_vs_best": round(t["delta"], 4), "interval": [round(t["lo"], 4), round(t["hi"], 4)],
           "in_S": t["in_S"]} for t in e2_selection["table"]]
    # E3: natural vs balanced sampling; ranking (AP, paired difference to natural) and calibration reported separately
    e3 = []
    for k in [REF, "E3_hgb_undersample", "E3_hgb_class_weight"]:
        d = ZERO if k == REF else bt.paired_delta(y, p[k], p[REF], bs, "ap")
        db = ZERO if k == REF else bt.paired_delta(y, p[k], p[REF], bs, "brier")
        counts = undersampling_counts(mf[REF], mf[k]) if "undersample" in k else None
        e3.append({**row(k), "dAP_vs_natural": round(d["delta"], 4), "interval_AP": [round(d["lo"], 4), round(d["hi"], 4)],
                   "dBrier_vs_natural": round(db["delta"], 4),
                   "interval_Brier": [round(db["lo"], 4), round(db["hi"], 4)], "class_counts": counts})
    res = {"eval": {"split": "val 2024", "cohort": "concordant_ibrs", "n": int(mask.sum()),
                    "pos_rate": round(float(y.mean()), 4),
                    "secondary": {"cohort": "concordant_non_ibrs", "n": int(mni.sum()),
                                  "pos_rate": round(float(yni.mean()), 4)}},
           "bootstrap": {"file": "boot_val.npz", "B": 1000, "seed": 20261128},
           "E2": {"rule": "simplicity rule, order S0 -> S2 -> S1", "best_ap": e2_selection["best_ap"],
                  "selected": e2_selection["selected"], "rows": e2},
           "E3": {"rule": "not a selection experiment; ranking and calibration are reported separately", "rows": e3}}
    json.dump(res, open(f"{out}/e2_e3_results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    cols = ["run", "val_AP", "roc_auc", "brier", "ece", "cal_slope", "mean_pred", "obs_rate", "threshold", "precision",
            "recall", "F1", "accuracy", "train_AP", "gap_AP", "AP_non_ibrs_secondary", "n_train_fit", "fit_s"]
    print("E2 best", e2_selection["best_ap"], "selected", e2_selection["selected"])
    print(pd.DataFrame(e2)[cols + ["dAP_vs_best", "interval", "in_S"]].to_string(index=False))
    print(pd.DataFrame(e3)[cols + ["dAP_vs_natural", "interval_AP", "dBrier_vs_natural",
                                   "interval_Brier"]].to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:5])
