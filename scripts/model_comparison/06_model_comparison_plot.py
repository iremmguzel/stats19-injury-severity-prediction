"""Validation AP of the four models and Dummy with 95% collision-cluster bootstrap intervals, from
family_selection.json. Paths in _paths.py.

Usage (from the repository root): python -m scripts.model_comparison.06_model_comparison_plot
Output: <MODEL_COMPARISON_DIR>/ap_ci.json and model_comparison_ap.png"""
import json

import matplotlib
import numpy as np
import pandas as pd

from scripts.model_comparison._paths import BOOTSTRAP_DIR, E1_RUNS_DIR, MODEL_COMPARISON_DIR
from src.evaluation import bootstrap as bt

LABELS = {"dummy": "Dummy (prior)", "dt": "Decision tree\ndt_d8_l50", "lr": "Logistic regression\nlr_baseline",
          "rf": "Random forest\nrf_ord_l20", "hgb": "HGB\nhgb_lr005_l31 ← selected"}
ORDER = ["dummy", "dt", "lr", "rf", "hgb"]


def main():
    G = json.load(open(f"{E1_RUNS_DIR}/family_selection.json", encoding="utf-8"))
    P = {k: pd.read_csv(v) for k, v in G["inputs"].items()}
    ref = P["hgb"]
    mask = ((ref.split == "val") & (ref.cohort == "concordant_ibrs")).to_numpy()
    y = ref.y_ref[mask].to_numpy().astype(float)
    bs = bt.load_bootstrap(f"{BOOTSTRAP_DIR}/boot_val.npz", ref.collision_index[mask].to_numpy(), production=True)
    W = list(bt.iter_weights(bs))
    ci = {}
    for f in P:
        p = P[f].p_ksi[mask].to_numpy()
        a = np.array([bt.ap_w(y, p, w) for w in W])
        ci[f] = (np.percentile(a, 2.5), np.percentile(a, 97.5))
    json.dump({f: list(map(float, v)) for f, v in ci.items()}, open(f"{MODEL_COMPARISON_DIR}/ap_ci.json", "w"),
              indent=1)
    plot_model_comparison(G["rows"], ci, f"{MODEL_COMPARISON_DIR}/model_comparison_ap.png")
    print({f: [round(x, 4) for x in v] for f, v in ci.items()})


def plot_model_comparison(family_rows, ci, path):
    """Draw the figure from the rows of family_selection.json and the 2.5/97.5 percentiles of ap_ci.json."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = {r["family"]: r for r in family_rows}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200, facecolor="white")
    for i, f in enumerate(ORDER):
        c = "#8a8a8a" if f == "dummy" else "#257de0"
        ap = rows[f]["ap"]
        ax.plot(ci[f], [i, i], color=c, lw=2, solid_capstyle="round")
        ax.scatter(ap, i, s=70, color=c, edgecolor="white", lw=2, zorder=3)
        ax.annotate(f"{ap:.3f}  [{ci[f][0]:.3f}–{ci[f][1]:.3f}]", (ci[f][1], i), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color="#333")
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([LABELS[f] for f in ORDER], fontsize=9)
    ax.set_xlim(0.2, 0.5)
    ax.set_xlabel("Validation 2024 AP (concordant_ibrs) · line = 95% collision-cluster bootstrap interval")
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title("Four models and Dummy: validation AP", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
