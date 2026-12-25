"""PDP/ICE (supporting explanation) of the selected HGB-S0 model on the 2024 explanation sample (the same 2,000
casualties as SHAP). Nothing is trained.
speed_limit and age_of_casualty: PDP + ICE (200 casualties). casualty_type: PDP of an unordered category (bars), with the
share of casualty-vehicle combinations never seen in training.

Usage: python -m scripts.explainability.pdp_ice <development analytic table> <hgb joblib> <code_map.csv> <output folder>
Output: pdp_ice_speed_age.png, pdp_casualty_type.png, pdp_ice_results.json"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from src.config import FEATURES, EVAL_COHORT, EVAL_SEED
from src.xai.permutation import sample_eval_rows


def main(table_p, model_p, code_map_p, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    df = pd.read_parquet(table_p)
    val = df[(df.split == "val") & (df.cohort == EVAL_COHORT)]
    ex20 = sample_eval_rows(val).reset_index(drop=True)
    ex = ex20.iloc[np.sort(np.random.default_rng(EVAL_SEED).choice(len(ex20), 2000, replace=False))].reset_index(drop=True)
    tr = df[df.split == "train"]
    f = joblib.load(model_p)
    pre, m = f["pre"], f["model"]
    pr = lambda X: m.predict_proba(pre.transform(X[FEATURES]))[:, 1]
    ice_idx = np.random.default_rng([EVAL_SEED, 3]).choice(len(ex), 200, replace=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    res = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=200, facecolor="white")
    for ax, (col, grid, lab) in zip(axes, [("speed_limit", sorted(tr.speed_limit.dropna().unique()), "Speed limit (mph)"),
                                           ("age_of_casualty", list(range(0, 96, 5)), "Age of casualty")]):
        ice = []
        for v in grid:
            X = ex.copy()
            X[col] = v
            ice.append(pr(X))
        ice = np.array(ice).T
        pdp = ice.mean(0)
        for i in ice_idx:
            ax.plot(grid, ice[i], color="#c8c8c8", lw=0.6, alpha=0.6)
        ax.plot(grid, pdp, color="#257de0", lw=2.5, marker="o", ms=4, label="PDP (mean)")
        ax.set_xlabel(lab)
        ax.set_ylabel("Predicted KSI probability")
        ax.grid(color="#eeeeee")
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        res[col] = {"grid": [float(g) for g in grid], "pdp": [float(p) for p in pdp]}
    axes[0].plot([], [], color="#c8c8c8", label="ICE (200 casualties)")
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("HGB-S0: average (PDP) and individual (ICE) effect of speed limit and age on the prediction · 2024 "
                 "explanation sample", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(f"{out}/pdp_ice_speed_age.png", facecolor="white")
    plt.close(fig)
    # casualty_type: PDP of an unordered category + share of unseen combinations
    km = pd.read_csv(code_map_p)
    lab = {float(r.code): str(r.label) for r in km[km.feature == "casualty_type"].itertuples()}
    seen = set(map(tuple, tr[["casualty_type", "vehicle_type"]].dropna().drop_duplicates().to_numpy()))
    top = tr.casualty_type.value_counts().head(10).index.tolist()
    rows = []
    for v in top:
        X = ex.copy()
        X["casualty_type"] = v
        un = float(np.mean([(v, b) not in seen for b in X.vehicle_type.to_numpy()]))
        rows.append({"code": float(v), "label": lab.get(float(v), "other (code " + str(int(v)) + ")")[:34],
                     "pdp": float(pr(X).mean()), "unseen_combination_share": un})
    r = pd.DataFrame(rows).sort_values("pdp")
    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=200, facecolor="white")
    ax.barh(range(len(r)), r.pdp, color="#257de0", height=0.6)
    for i, (p, u) in enumerate(zip(r.pdp, r.unseen_combination_share)):
        ax.text(p + 0.004, i, f"{p:.2f}   (unseen {u*100:.0f}%)", va="center", fontsize=8.5, color="#333")
    ax.set_yticks(range(len(r))); ax.set_yticklabels([f"{int(c)} · {l}" for c, l in zip(r.code, r.label)], fontsize=8.5)
    ax.set_xlabel("Mean prediction (PDP) · the types have no order\nin brackets: share of casualty-vehicle combinations "
                  "never seen in training", fontsize=9)
    ax.set_xlim(0, max(r.pdp) * 1.45)
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title("HGB-S0: partial dependence on casualty type (10 most frequent types)", loc="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(f"{out}/pdp_casualty_type.png", facecolor="white")
    res["casualty_type"] = r.to_dict("records")
    json.dump(res, open(f"{out}/pdp_ice_results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: (v if k == "casualty_type" else {"min": min(v["pdp"]), "max": max(v["pdp"])})
                      for k, v in res.items()}, ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main(*sys.argv[1:5])
