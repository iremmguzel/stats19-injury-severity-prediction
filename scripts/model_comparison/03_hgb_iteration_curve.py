"""HGB iteration-AP curve (overfitting check): train 2021-2023 and validation 2024 AP of the selected and the baseline
HGB after every fifth tree. Recorded models only; nothing is trained. Paths in _paths.py.

Usage (from the repository root): python -m scripts.model_comparison.03_hgb_iteration_curve
Output: <HGB_RUNS_DIR>/hgb_iteration_curve.json and hgb_iteration_curve.png"""
import json

import joblib
import matplotlib
import numpy as np
import pandas as pd

from scripts.model_comparison._paths import ANALYTIC_TABLE, E1_RUNS_DIR, HGB_RUNS_DIR
from sklearn.metrics import average_precision_score as AP
from src.config import FEATURES

COLORS = {"hgb_lr005_l31": "#257de0", "hgb_baseline": "#f47230"}
NAMES = {"hgb_lr005_l31": "Selected (lr 0.05 · 31 leaves)", "hgb_baseline": "Baseline (lr 0.1 · 31 leaves · 100 it.)"}


def main():
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = pd.read_parquet(ANALYTIC_TABLE)
    ci = d.cohort == "concordant_ibrs"
    tr = d[(d.split == "train") & ci]
    va = d[(d.split == "val") & ci]
    curves = {}
    for k in ("hgb_lr005_l31", "hgb_baseline"):
        f = joblib.load(f"{E1_RUNS_DIR}/models/E1_{k}.joblib")
        pre, m = f["pre"], f["model"]
        Xt, Xv = pre.transform(tr[FEATURES]), pre.transform(va[FEATURES])
        its, a_t, a_v = [], [], []
        for i, (pt, pv) in enumerate(zip(m.staged_predict_proba(Xt), m.staged_predict_proba(Xv)), 1):
            if i % 5 == 0 or i == 1:
                its.append(i)
                a_t.append(AP(tr.y_raw, pt[:, 1]))
                a_v.append(AP(va.y_raw, pv[:, 1]))
        curves[k] = {"iter": its, "train_ap": a_t, "val_ap": a_v}
    json.dump(curves, open(f"{HGB_RUNS_DIR}/hgb_iteration_curve.json", "w", encoding="utf-8"), indent=0)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#8a8a8a",
                         "axes.labelcolor": "#333", "xtick.color": "#555", "ytick.color": "#555"})
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200, facecolor="white")
    ax.set_facecolor("white")
    for k, c in curves.items():
        ax.plot(c["iter"], c["train_ap"], color=COLORS[k], lw=2, ls=(0, (4, 2)), label=f"{NAMES[k]} · train 2021–23")
        ax.plot(c["iter"], c["val_ap"], color=COLORS[k], lw=2, label=f"{NAMES[k]} · validation 2024")
        ax.annotate(f"train {c['train_ap'][-1]:.3f}", (c["iter"][-1], c["train_ap"][-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color="#333")
        ax.annotate(f"val {c['val_ap'][-1]:.3f}", (c["iter"][-1], c["val_ap"][-1]),
                    xytext=(6, -6 if k == "hgb_baseline" else 4), textcoords="offset points", va="center",
                    fontsize=8.5, color="#333")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Iteration (number of trees)")
    ax.set_ylabel("Average Precision (AP)")
    ax.set_xlim(0, 345)
    ax.set_title("HGB: the train-validation gap grows with the number of iterations (concordant_ibrs)", loc="left",
                 fontsize=11, color="#111")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{HGB_RUNS_DIR}/hgb_iteration_curve.png", facecolor="white")
    v = curves["hgb_lr005_l31"]
    i_best = int(np.argmax(v["val_ap"]))
    print("selected: val max at", v["iter"][i_best], round(v["val_ap"][i_best], 4), "final", round(v["val_ap"][-1], 4),
          "train final", round(v["train_ap"][-1], 4))
    b = curves["hgb_baseline"]
    print("baseline final", round(b["val_ap"][-1], 4), round(b["train_ap"][-1], 4))


if __name__ == "__main__":
    main()
