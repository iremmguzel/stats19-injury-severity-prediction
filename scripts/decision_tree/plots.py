"""Decision tree report: train vs validation AP, the first three levels of the selected tree as readable rules, and its
own feature importance (MDI). Nothing is trained; the runner outputs and candidate_selection_dt.json are read.

Usage: python scripts/decision_tree/plots.py <repository root> <output folder> <code_map.csv>
Output: dt_train_val_ap.png, dt_rules_first_3_levels.txt, dt_feature_importance_mdi.csv and .png"""
import json
import sys

import joblib
import matplotlib
import numpy as np
import pandas as pd

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
LABELS = {"dt_d8_l50": "max_depth=8\nleaf=50", "dt_d12_l50": "max_depth=12\nleaf=50",
          "dt_dNone_l50": "max_depth=None\nleaf=50", "dt_baseline": "Baseline\n(unlimited, leaf=1)"}


def main(repo, out, code_map):
    sys.path.insert(0, repo)
    from src.data.preprocessing import CATEGORICAL, NUMERIC
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": GRID, "savefig.dpi": 170,
                         "savefig.bbox": "tight", "axes.titleweight": "bold"})
    res = json.load(open(f"{out}/candidate_selection_dt.json", encoding="utf-8"))
    R = pd.DataFrame(res["rows"])

    # 1) Train vs validation AP (overfitting)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, r in enumerate(R.itertuples()):
        y = len(R) - 1 - i
        ax.plot([r.val_AP, r.train_AP], [y, y], color="#c8c8c8", lw=2.5, zorder=1)
        ax.scatter(r.val_AP, y, color=BLUE, s=55, zorder=2, label="Validation 2024" if i == 0 else None)
        ax.scatter(r.train_AP, y, color=ORANGE, s=55, zorder=2, label="Train 2021–23" if i == 0 else None)
        ax.text(r.val_AP - 0.012, y, f"{r.val_AP:.3f}", ha="right", va="center", fontsize=9, color=INK)
        ax.text(r.train_AP + 0.012, y, f"{r.train_AP:.3f}", ha="left", va="center", fontsize=9, color=INK)
        ax.text((r.val_AP + r.train_AP) / 2, y + 0.22, f"gap {r.gap_AP:.2f}", ha="center", fontsize=8.5, color=INK2)
    names = [LABELS[a] + ("  ← selected" if a == res["selected"] else "") for a in R.candidate]
    ax.set_yticks(range(len(R)), names[::-1])
    ax.set_xlim(0.15, 1.1)
    ax.set_ylim(-0.6, len(R) - 0.4)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel(f"Average Precision (AP), concordant_ibrs  ·  random model ≈ {res['eval']['pos_rate']:.2f}")
    ax.set_title("DT: depth and leaf limits reduce memorisation (overfitting)", loc="left")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 1.02))
    fig.savefig(f"{out}/dt_train_val_ap.png")
    plt.close(fig)

    # 2) Selected tree: first three levels as readable rules
    km = pd.read_csv(code_map)
    labels = {f: dict(zip(km[km.feature == f].code.astype(int), km[km.feature == f].label)) for f in km.feature.unique()}
    d = joblib.load(f"{out}/models/E1_{res['selected']}.joblib")
    pre, model = d["pre"], d["model"]
    enc = pre.named_transformers_["cat"].named_steps["ordinalencoder"]
    names_out = CATEGORICAL + NUMERIC
    t = model.tree_

    def cat_set(j, thr, left):
        cats = enc.categories_[j]
        k = int(np.floor(thr)) + 1
        s = [c for c in (cats[:k] if left else cats[k:]) if not (isinstance(c, float) and np.isnan(c))]
        f = CATEGORICAL[j]

        def nm(c):
            if c is None or (isinstance(c, float) and np.isnan(c)):
                return "NaN"
            c = int(c)
            if c == 900:
                return "900 rare"
            lab = str(labels.get(f, {}).get(c, ''))
            lab = lab if len(lab) <= 28 else lab[:26] + "…"
            return f"{c} {lab}".strip()
        txt = ", ".join(nm(c) for c in s[:4]) + (f", … (+{len(s) - 4})" if len(s) > 4 else "")
        return f"{f} ∈ {{{txt}}}"

    lines = []

    def walk(n, depth, cond):
        p = t.value[n][0]
        p1 = p[1] / p.sum() if p.sum() else 0
        nn = int(t.n_node_samples[n])
        indent = "    " * depth
        if cond:
            lines.append(f"{indent}{cond}  →  n={nn:,}  KSI={p1:.1%}")
        if depth == 3 or t.children_left[n] == -1:
            return
        j, thr = t.feature[n], t.threshold[n]
        f = names_out[j]
        if j < len(CATEGORICAL):
            cl, cr = cat_set(j, thr, True), cat_set(j, thr, False)
        else:
            cl, cr = f"{f} ≤ {thr:.1f}", f"{f} > {thr:.1f}"
        walk(t.children_left[n], depth + 1, cl)
        walk(t.children_right[n], depth + 1, cr)
    p = t.value[0][0]
    lines.append(f"ROOT: n={int(t.n_node_samples[0]):,}  KSI={p[1] / p.sum():.1%}")
    walk(0, 0, "")
    open(f"{out}/dt_rules_first_3_levels.txt", "w", encoding="utf-8").write(
        f"Selected DT ({res['selected']}): depth {model.get_depth()}, {model.get_n_leaves()} leaves. First 3 levels "
        "(train 2021–23, unweighted).\n"
        "Note: categorical codes are integer-encoded, so the splits are sets of codes. KSI = share of serious or fatal "
        "casualties in the node. Not causal.\n\n" + "\n".join(lines))

    # 3) Feature importance (MDI, the tree's own importance; based on training data, descriptive only)
    imp = pd.Series(model.feature_importances_, index=names_out).sort_values(ascending=False)
    imp.round(4).to_csv(f"{out}/dt_feature_importance_mdi.csv", header=["mdi"])
    top = imp.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(top.index, top.values, color=BLUE, height=0.6)
    for i, v in enumerate(top.values):
        ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, top.max() * 1.18)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title(f"Selected DT ({res['selected']}): in-tree importance (MDI), top 10", loc="left")
    ax.set_xlabel("MDI (based on training data; descriptive only; the common XAI method is permutation importance)")
    fig.savefig(f"{out}/dt_feature_importance_mdi.png")
    plt.close(fig)
    print("\n".join(lines[:40]))
    print(imp.head(10).round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:4])
