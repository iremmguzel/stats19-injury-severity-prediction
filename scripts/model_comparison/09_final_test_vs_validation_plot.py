"""2024 validation vs 2026 test AP of the four models and Dummy, with 95% bootstrap intervals. Reads
final_test_analysis.json, ap_ci.json and family_selection.json; the KSI shares in the axis label are computed from the
2024 validation predictions and the 2026 analysis. Paths in _paths.py.

Usage (from the repository root): python -m scripts.model_comparison.09_final_test_vs_validation_plot
Output: <FINAL_TEST_DIR>/test2026_vs_val2024.png"""
import json

import matplotlib
import pandas as pd

from scripts.model_comparison._paths import FINAL_TEST_DIR, MODEL_COMPARISON_DIR

ORDER = [("dummy", "E1_dummy_prior", "Dummy (prior)"), ("dt", "E1_dt_d8_l50", "Decision tree"),
         ("lr", "E1_lr_baseline", "Logistic regression"), ("rf", "E1_rf_ord_l20", "Random forest"),
         ("hgb", "E1_hgb_lr005_l31", "HGB (main model)")]


def main():
    A = json.load(open(f"{FINAL_TEST_DIR}/final_test_analysis.json"))
    G = json.load(open(f"{MODEL_COMPARISON_DIR}/ap_ci.json"))
    sel = json.load(open(f"{MODEL_COMPARISON_DIR}/family_selection.json"))
    v = pd.read_csv(sel["inputs"]["hgb"], usecols=["split", "cohort", "y_ref"])
    ksi_2024 = v.loc[(v.split == "val") & (v.cohort == "concordant_ibrs"), "y_ref"].mean()
    plot_final_test_vs_validation(A, G, sel["rows"], ksi_2024, f"{FINAL_TEST_DIR}/test2026_vs_val2024.png")


def plot_final_test_vs_validation(A, G, family_rows, ksi_2024, path):
    """Draw the figure from final_test_analysis.json (A), ap_ci.json (G), the rows of family_selection.json and the
    2024 validation KSI share."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r24 = {x["family"]: x["ap"] for x in family_rows}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200, facecolor="white")
    for i, (f, e, lab) in enumerate(ORDER):
        m = A["models"][e]
        y0, y1 = i + 0.13, i - 0.13
        ax.plot(G[f], [y0, y0], color="#257de0", lw=2)
        ax.scatter(r24[f], y0, s=55, color="#257de0", edgecolor="white", lw=1.5, zorder=3,
                   label="Validation 2024" if i == 0 else None)
        ax.plot([m["ap_lo"], m["ap_hi"]], [y1, y1], color="#f47230", lw=2)
        ax.scatter(m["ap"], y1, s=55, color="#f47230", marker="s", edgecolor="white", lw=1.5, zorder=3,
                   label="Test 2026 (single run)" if i == 0 else None)
        ax.annotate(f"{r24[f]:.3f}", (G[f][1], y0), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color="#333")
        ax.annotate(f"{m['ap']:.3f}", (m["ap_hi"], y1), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color="#333")
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([o[2] for o in ORDER])
    ax.set_xlim(0.2, 0.5)
    ax.set_xlabel(f"AP (concordant_ibrs) · line = 95% bootstrap interval · KSI: 2024 {ksi_2024:.1%} · "
                  f"2026 {A['pos_rate']:.1%}")
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("2024 validation vs 2026 test: the ranking is kept", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
