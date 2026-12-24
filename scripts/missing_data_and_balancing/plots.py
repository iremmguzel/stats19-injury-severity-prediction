"""E2/E3 figures: validation AP and Brier of the five runs, and the reliability of the E3 runs, from e2_e3_results.json
and the run manifests. Nothing is computed beyond reading the recorded results.

Usage: python scripts/missing_data_and_balancing/plots.py <output folder> <reference HGB run folder>
Output: <output folder>/e2_e3_ap_brier.png and e3_calibration.png"""
import json
import sys

import matplotlib

BLUE, ORANGE, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#8c8c8c", "#191919", "#666666", "#e6e6e6"
REF = "S0 / natural (E1 ref)"
LABELS = {REF: "S0 · natural\n(E1 reference HGB)", "E2_hgb_S2": "E2 · S2 (native NaN)",
          "E2_hgb_S1": "E2 · S1 (S0 + missing indicators)", "E3_hgb_undersample": "E3 · undersampling",
          "E3_hgb_class_weight": "E3 · class_weight"}
ORDER = [REF, "E2_hgb_S2", "E2_hgb_S1", "E3_hgb_undersample", "E3_hgb_class_weight"]


def main(out, ref_dir):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": GRID, "savefig.dpi": 170,
                         "savefig.bbox": "tight", "axes.titleweight": "bold"})
    r = json.load(open(f"{out}/e2_e3_results.json", encoding="utf-8"))
    rows = {x["run"]: x for x in r["E2"]["rows"] + r["E3"]["rows"]}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True, gridspec_kw={"wspace": 0.08})
    for i, k in enumerate(ORDER):
        y = len(ORDER) - 1 - i
        x = rows[k]
        c = GRAY if k == REF else (BLUE if k.startswith("E2") else ORANGE)
        a1.scatter(x["val_AP"], y, color=c, s=60, zorder=2)
        a1.text(x["val_AP"] + 0.0012, y, f"{x['val_AP']:.3f}", va="center", fontsize=9, color=INK)
        a2.scatter(x["brier"], y, color=c, s=60, zorder=2)
        a2.text(x["brier"] + 0.0015, y, f"{x['brier']:.3f}", va="center", fontsize=9, color=INK)
    a1.axvline(rows[ORDER[0]]["val_AP"], color=GRAY, lw=1, ls=":")
    a2.axvline(rows[ORDER[0]]["brier"], color=GRAY, lw=1, ls=":")
    a1.set_yticks(range(len(ORDER)), [LABELS[k] + ("  ← selected" if k == r["E2"]["selected"] else "")
                                      for k in ORDER][::-1])
    a1.set_xlim(0.418, 0.455)
    a2.set_xlim(0.145, 0.215)
    for a in (a1, a2):
        a.grid(axis="x", color=GRID)
        a.set_axisbelow(True)
    a1.set_title("Ranking: validation AP (higher is better)", loc="left", fontsize=10.5)
    a2.set_title("Calibration: Brier (lower is better)", loc="left", fontsize=10.5)
    a1.set_xlabel("AP, 2024 concordant_ibrs")
    a2.set_xlabel("Brier, 2024 concordant_ibrs")
    fig.suptitle("E2 missing data and E3 balancing: the same HGB (hgb_lr005_l31), one setting changed at a time", x=0.02,
                 ha="left", fontweight="bold", fontsize=11.5, y=1.03)
    fig.savefig(f"{out}/e2_e3_ap_brier.png")
    plt.close(fig)
    # E3 reliability
    M = {REF: json.load(open(f"{ref_dir}/manifests/E1_hgb_lr005_l31.json", encoding="utf-8"))}
    for k in ["E3_hgb_undersample", "E3_hgb_class_weight"]:
        M[k] = json.load(open(f"{out}/manifests/{k}.json", encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.5, zorder=0)
    ax.text(0.83, 0.88, "perfect\ncalibration", fontsize=8.5, color=INK2, rotation=0)
    for k, c, mk in [(REF, GRAY, "o"), ("E3_hgb_undersample", ORANGE, "s"), ("E3_hgb_class_weight", BLUE, "D")]:
        rel = M[k]["metrics"]["val"]["reliability"]
        ax.plot(rel["mean_pred"], rel["obs_rate"], color=c, lw=2, marker=mk, ms=6, mec="white", mew=1.5,
                label=LABELS[k].replace("\n", " "))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("Mean predicted KSI probability (10 quantile bins)")
    ax.set_ylabel("Observed KSI rate")
    ax.set_title("E3: balancing shifts the predicted probabilities upwards", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.savefig(f"{out}/e3_calibration.png")
    plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:3])
