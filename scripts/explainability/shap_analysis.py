"""SHAP for the selected model only (E1_hgb_lr005_l31) on the 2024 explanation sample: 2,000 casualties drawn from the
20,000 rows of the permutation sample, a background of 200 training rows, interventional TreeExplainer on the log-odds.
Local examples (TP, FN, FP) are drawn with the evaluation seed, not chosen by hand.

Usage: python -m scripts.explainability.shap_analysis <development analytic table> <hgb joblib> <code_map.csv> \
    <output folder>
Output: shap_beeswarm.png, shap_bar.png, shap_waterfall_{TP,FN,FP}.png, shap_results.json"""
import hashlib
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from src.config import FEATURES, EVAL_COHORT, EVAL_SEED
from src.xai.permutation import sample_eval_rows

# Recorded F1-optimal validation threshold of E1_hgb_lr005_l31 (used to form the TP/FN/FP sets).
THR = 0.19389356530932056


def main(table_p, model_p, code_map_p, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    df = pd.read_parquet(table_p)
    val = df[(df.split == "val") & (df.cohort == EVAL_COHORT)]
    ex20 = sample_eval_rows(val).reset_index(drop=True)                       # the same 20,000 rows as permutation
    rng = np.random.default_rng(EVAL_SEED)
    ex = ex20.iloc[np.sort(rng.choice(len(ex20), 2000, replace=False))].reset_index(drop=True)
    tr = df[(df.split == "train") & (df.cohort == EVAL_COHORT)]
    bg = tr.iloc[np.sort(np.random.default_rng([EVAL_SEED, 1]).choice(len(tr), 200, replace=False))]
    f = joblib.load(model_p)
    pre, m = f["pre"], f["model"]
    names = [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]
    Xe, Xb = pre.transform(ex[FEATURES]), pre.transform(bg[FEATURES])
    expl = shap.TreeExplainer(m, data=shap.maskers.Independent(Xb, max_samples=len(Xb)),
                              feature_perturbation="interventional", model_output="raw")
    sv = expl.shap_values(Xe, check_additivity=False)
    raw = m.decision_function(Xe)
    ev = float(np.ravel(expl.expected_value)[0])
    add_err = float(np.max(np.abs(sv.sum(1) + ev - raw)))
    p = m.predict_proba(Xe)[:, 1]
    y = ex.y_raw.to_numpy()
    # raw codes and their labels (for display only)
    km = pd.read_csv(code_map_p)
    lab = {(r.feature, float(r.code)): r.label for r in km.itertuples()}
    raw_vals = ex[names].to_numpy()
    def disp(j, i):
        v = raw_vals[i, j]
        if pd.isna(v):
            return f"{names[j]} = missing"
        l = lab.get((names[j], float(v)))
        return f"{names[j]} = {int(v) if float(v).is_integer() else v}" + (f" ({str(l)[:28]})" if isinstance(l, str) and l else "")
    E = shap.Explanation(values=sv, base_values=np.full(len(sv), ev), data=raw_vals, feature_names=names)
    # global
    plt.figure(facecolor="white")
    shap.plots.beeswarm(E, max_display=15, show=False)
    plt.title("HGB: SHAP summary (2024 explanation sample, 2,000 casualties, log-odds)", loc="left", fontsize=10)
    plt.gcf().set_size_inches(8.5, 6.2)
    plt.tight_layout()
    plt.savefig(f"{out}/shap_beeswarm.png", dpi=200, facecolor="white")
    plt.close("all")
    plt.figure(facecolor="white")
    shap.plots.bar(E, max_display=15, show=False)
    plt.title("HGB: mean |SHAP| (top 15)", loc="left", fontsize=10)
    plt.gcf().set_size_inches(8, 5.6)
    plt.tight_layout()
    plt.savefig(f"{out}/shap_bar.png", dpi=200, facecolor="white")
    plt.close("all")
    mean_abs = pd.Series(np.abs(sv).mean(0), index=names).sort_values(ascending=False)
    # local examples: TP, FN, FP (drawn with the seed, not chosen by hand)
    pred = p >= THR
    sets = {"TP": np.where(pred & (y == 1))[0], "FN": np.where(~pred & (y == 1))[0],
            "FP": np.where(pred & (y == 0))[0]}
    r2 = np.random.default_rng([EVAL_SEED, 2])
    local = {}
    for k, idx in sets.items():
        i = int(r2.choice(idx))
        local[k] = i
        Ei = shap.Explanation(values=sv[i], base_values=ev, data=None, feature_names=[disp(j, i) for j in range(len(names))])
        plt.figure(facecolor="white")
        shap.plots.waterfall(Ei, max_display=10, show=False)
        title = {"TP": "KSI correctly flagged (TP)", "FN": "KSI missed (FN)", "FP": "False alarm (FP)"}[k]
        plt.title(f"{title} · p = {p[i]:.3f} · threshold {THR:.3f} · observed: {'KSI' if y[i] else 'slight'}",
                  loc="left", fontsize=10)
        plt.gcf().set_size_inches(9, 5.4)
        plt.tight_layout()
        plt.savefig(f"{out}/shap_waterfall_{k}.png", dpi=200, facecolor="white")
        plt.close("all")
        top = np.argsort(-np.abs(sv[i]))[:6]
        local[k] = {"row_id": str(ex.row_id.iloc[i]), "p": float(p[i]), "y": int(y[i]), "set_size": int(len(idx)),
                    "largest_contributions": [{"feature": disp(j, i), "shap": float(sv[i, j])} for j in top]}
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    perm = pd.read_csv(os.environ.get("PERM_SUMMARY", os.path.join(repo, "runs", "explainability", "permutation",
                                                                   "perm_summary.csv")))
    ph = perm[perm.model == "hgb"].set_index("group").mean_loss
    common = [n for n in names if n in ph.index]
    rho = float(mean_abs[common].rank().corr(ph[common].rank()))
    res = {"additivity_max_err": add_err, "expected_value_logodds": ev, "n_explain": len(ex), "n_background": len(bg),
           "threshold": THR, "set_sizes": {k: int(len(v)) for k, v in sets.items()}, "local": local,
           "mean_abs_shap_top15": mean_abs.head(15).round(4).to_dict(),
           "spearman_shap_vs_permutation_35_features": rho,
           "explained_row_ids_sha256": hashlib.sha256(",".join(ex.row_id.astype(str)).encode()).hexdigest(),
           "seconds": round(time.time() - t0, 1)}
    json.dump(res, open(f"{out}/shap_results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("additivity_max_err", "set_sizes", "spearman_shap_vs_permutation_35_features",
                                          "seconds")}))


if __name__ == "__main__":
    main(*sys.argv[1:5])
