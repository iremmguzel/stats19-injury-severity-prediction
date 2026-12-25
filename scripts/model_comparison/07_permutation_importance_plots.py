"""Permutation importance figures from perm_summary.csv: the selected HGB (top 15 groups) and the four models on the
top 12 groups of HGB. Paths in _paths.py.

Usage (from the repository root): python -m scripts.model_comparison.07_permutation_importance_plots
Output: <PERMUTATION_DIR>/hgb_permutation_top15.png and four_model_permutation.png"""

import matplotlib
import pandas as pd

from scripts.model_comparison._paths import PERMUTATION_DIR

GROUP_LABELS = {"G-role": "G-role (casualty role, 5 features)", "G-road": "G-road (speed limit, road class…)",
                "G-junction": "G-junction (junction detail, control…)",
                "G-vehicle": "G-vehicle (vehicle type, engine capacity)"}
MODELS = {"hgb": ("#257de0", "o", "HGB"), "rf": ("#f47230", "s", "RF"), "lr": ("#00b894", "^", "LR"),
          "dt": ("#f2a600", "D", "DT")}


def main():
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = PERMUTATION_DIR
    s = pd.read_csv(f"{D}/perm_summary.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
    # 1) HGB, top 15
    h = s[s.model == "hgb"].sort_values("mean_loss", ascending=False).head(15)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=200, facecolor="white")
    ax.barh(range(len(h)), h.mean_loss, color="#257de0", height=0.62, xerr=h.sd,
            error_kw={"ecolor": "#555", "lw": 1, "capsize": 2})
    for i, (v, sd) in enumerate(zip(h.mean_loss, h.sd)):
        ax.text(v + sd + 0.002, i, f"{v:.3f}", va="center", fontsize=8.5, color="#333")
    ax.set_yticks(range(len(h)))
    ax.set_yticklabels([GROUP_LABELS.get(g, g) for g in h.group], fontsize=9)
    ax.set_xlabel("AP loss (how much AP drops when the group is shuffled)\nline = sd of 5 repeats, not a confidence "
                  "interval")
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_title("HGB (selected model): grouped permutation importance, top 15", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{D}/hgb_permutation_top15.png", facecolor="white")
    plt.close(fig)
    # 2) Four models on the top 12 groups of HGB
    top = s[s.model == "hgb"].sort_values("mean_loss", ascending=False).head(12).group.tolist()[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.4), dpi=200, facecolor="white")
    for k, (c, mk, nm) in MODELS.items():
        v = s[s.model == k].set_index("group").mean_loss.reindex(top)
        ax.scatter(v, range(len(top)), color=c, marker=mk, s=46, edgecolor="white", lw=1.5, zorder=3, label=nm)
    for i in range(len(top)):
        vals = s[(s.group == top[i])].mean_loss
        ax.plot([vals.min(), vals.max()], [i, i], color="#d6d6d6", lw=1.5, zorder=1)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([GROUP_LABELS.get(g, g) for g in top], fontsize=9)
    ax.set_xlabel("AP loss (2024 concordant_ibrs, 20,000 casualties, R = 5)")
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=9, title="Model", title_fontsize=9)
    ax.set_title("Four models: how important are the same feature groups?", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{D}/four_model_permutation.png", facecolor="white")


if __name__ == "__main__":
    main()
