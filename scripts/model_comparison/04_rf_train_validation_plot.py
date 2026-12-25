"""Train vs validation AP of the RF candidates (overfitting), from candidate_selection_rf.json. Paths in _paths.py.

Usage (from the repository root): python -m scripts.model_comparison.04_rf_train_validation_plot
Output: <RF_DUMMY_RUNS_DIR>/rf_train_val_ap.png"""
import json

import matplotlib

from scripts.model_comparison._paths import E1_RUNS_DIR, RF_DUMMY_RUNS_DIR

LABELS = {"rf_baseline": "Baseline\n(min_samples_leaf=1)", "rf_oh_l20": "One-hot\nleaf=20",
          "rf_ord_l20": "Integer codes\nleaf=20 ← selected", "rf_ord_l50": "Integer codes\nleaf=50"}


def main():
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = json.load(open(f"{E1_RUNS_DIR}/candidate_selection_rf.json", encoding="utf-8"))
    rows = sorted(r["rows"], key=lambda x: -x["simplicity_rank"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200, facecolor="white")
    for i, x in enumerate(rows):
        ax.plot([x["val_AP"], x["train_AP"]], [i, i], color="#c8c8c8", lw=2, zorder=1)
        ax.scatter(x["train_AP"], i, s=70, color="#f47230", edgecolor="white", lw=2, zorder=3,
                   label="Train 2021–23" if i == 0 else None)
        ax.scatter(x["val_AP"], i, s=70, color="#257de0", edgecolor="white", lw=2, zorder=3,
                   label="Validation 2024" if i == 0 else None)
        ax.annotate(f"gap {x['gap_AP']:.2f}", ((x["val_AP"] + x["train_AP"]) / 2, i), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8.5, color="#333")
        ax.annotate(f"{x['val_AP']:.3f}", (x["val_AP"], i), xytext=(-8, 0), textcoords="offset points", ha="right",
                    va="center", fontsize=8.5, color="#333")
        ax.annotate(f"{x['train_AP']:.3f}", (x["train_AP"], i), xytext=(8, 0), textcoords="offset points", ha="left",
                    va="center", fontsize=8.5, color="#333")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([LABELS[x["candidate"]] for x in rows], fontsize=9)
    ax.set_xlim(0.35, 1.06)
    ax.set_xlabel("Average Precision (AP), concordant_ibrs")
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title("RF: a minimum leaf size reduces memorisation (overfitting)", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(f"{RF_DUMMY_RUNS_DIR}/rf_train_val_ap.png", facecolor="white")


if __name__ == "__main__":
    main()
