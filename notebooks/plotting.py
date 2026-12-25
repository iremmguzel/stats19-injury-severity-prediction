"""Charts of the research walkthrough notebook.

Each public function takes data prepared in the notebook and returns a Matplotlib figure. This module reads no files,
calculates no results and leaves the global Matplotlib settings unchanged. Colours are always paired with a marker
shape or a label. A hollow marker means that no interval was recorded.
"""
from functools import wraps

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAVY, TEAL, ORANGE, BLACK, GREY = "#1F3F77", "#0B7F7A", "#BF540A", "#111111", "#7A8798"          # marks
INK, MUTED, BAND, LINK = "#1A2433", "#4A5568", "#F3F6FA", "#B9C4D0"          # text, background band, connecting line

STYLE = {
    "figure.dpi": 105, "font.family": "DejaVu Sans", "font.size": 10.5, "legend.frameon": False,
    "legend.fontsize": 10.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 10.5, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": "#C3CCD8",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "x", "axes.axisbelow": True, "grid.color": "#E3E8EF",
    "xtick.major.size": 0, "ytick.major.size": 0}

FAMILY_NAMES = {"hgb": "Histogram gradient boosting (HGB)", "rf": "Random forest", "dt": "Decision tree",
                "lr": "Logistic regression", "dummy": "Constant"}
SETTING_NAMES = {
    "hgb_lr005_l31": "learning rate 0.05, 31 leaves", "hgb_lr005_l15": "learning rate 0.05, 15 leaves",
    "hgb_lr01_l15": "learning rate 0.1, 15 leaves", "hgb_baseline": "baseline",
    "rf_ord_l20": "min. leaf 20", "rf_oh_l20": "min. leaf 20, one-hot", "rf_ord_l50": "min. leaf 50",
    "rf_baseline": "baseline", "dt_baseline": "baseline, unconstrained", "dt_d8_l50": "depth 8, min. leaf 50",
    "dt_d12_l50": "depth 12, min. leaf 50", "dt_dNone_l50": "no depth limit, min. leaf 50",
    "lr_baseline": "C = 1 (baseline)", "lr_C1e-3": "C = 0.001", "lr_C1e-4": "C = 0.0001",
    "lr_C1e-5": "C = 0.00001", "dummy_prior": "training KSI share"}
GROUP_NAMES = {"G-role": "Casualty role (group)", "G-road": "Road (group)",
               "G-junction": "Junction (group)", "G-vehicle": "Vehicle (group)"}


# Shared helpers

def _chart(draw):
    """Apply the style only while the figure is drawn, and close it so that the notebook shows it once."""
    @wraps(draw)
    def styled(*args, **kwargs):
        with plt.rc_context(STYLE):
            fig = draw(*args, **kwargs)
            fig.draw_without_rendering()
            plt.close(fig)
        return fig
    return styled


def _headline(fig, title, subtitle):
    """Finding as the title, definition as the subtitle."""
    height = fig.get_figheight()
    fig.text(0.01, 1 - 0.10 / height, title, fontsize=13, fontweight="bold", va="top")
    fig.text(0.01, 1 - 0.40 / height, subtitle, color=MUTED, va="top")


def _legend(fig, handles, ncols=3):
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 1 - 0.62 / fig.get_figheight()), ncols=ncols)


def _mark(color, marker, label, **style):
    """Legend entry."""
    return plt.Line2D([], [], ls="", color=color, marker=marker, ms=8, label=label, **style)


def _minus(text):
    return text.replace("-", "−")


def _beside(ax, x, y, text, **style):
    """Text beside the panel: x in axes units, y in data units."""
    ax.text(x, y, text, **{"transform": ax.get_yaxis_transform(), "va": "center", **style})


def _estimate(ax, y, row, label, color, marker, number, bold=False):
    """One estimate with its 95% interval, repeated as numbers on the right."""
    recorded = pd.notna(row.lo)
    if recorded:
        ax.hlines(y, row.lo, row.hi, color=color, lw=2)
    ax.plot(row.value, y, marker, ms=6.5, mew=1.6, color=color, mfc=color if recorded else "white")
    weight = "bold" if bold else "normal"
    interval = _minus(f"[{row.lo:{number}}, {row.hi:{number}}]") if recorded else "No recorded interval"
    _beside(ax, -0.03, y, label, ha="right", fontweight=weight)
    _beside(ax, 1.17, y, _minus(f"{row.value:{number}}"), ha="right", fontweight=weight)
    _beside(ax, 1.21, y, interval, fontweight=weight)


def _forest_panel(ax, rows, title, number, xlim):
    """Differences with 95% intervals around a zero line. Rows need label, value, lo, hi, color, marker, final_test."""
    for y, row in zip(range(len(rows) - 1, -1, -1), rows.itertuples()):
        _estimate(ax, y, row, row.label, row.color, row.marker, number, bold=row.final_test)
    ax.axvline(0, color=INK, lw=1.3, zorder=1)
    ax.set(xlim=xlim, ylim=(-0.6, len(rows) - 0.4), yticks=[])
    ax.set_title(title, x=-0.36)


def _forest_columns(ax, y, value="Difference", interval="95% interval"):
    _beside(ax, 1.17, y, value, ha="right", va="baseline", color=MUTED)
    _beside(ax, 1.21, y, interval, va="baseline", color=MUTED)


def _direction(ax, left, right):
    """Say which side of zero favours what."""
    for text, dx, align in ((f"← {left}", -6, "right"), (f"{right} →", 6, "left")):
        ax.annotate(text, (0, 0), (dx, -30), xycoords=("data", "axes fraction"), textcoords="offset points", ha=align)


# Section 2

@_chart
def study_design(cohorts):
    """F1. Casualties by period and cohort. Columns: the three cohorts, role, evaluated."""
    parts = [("concordant_ibrs", NAVY, "Injury-based recording, confirmed"),
             ("concordant_non_ibrs", TEAL, "Earlier recording system, confirmed"),
             ("discordant", GREY, "Not confirmed")]
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    fig.subplots_adjust(left=0.27, right=0.82, top=0.71, bottom=0.14)
    _headline(fig, "Four periods with four different roles", "Casualties by period and severity recording")
    for y, row in zip(range(len(cohorts) - 1, -1, -1), cohorts.itertuples()):
        left = 0
        for name, color, _ in parts:
            width = getattr(row, name)
            if pd.notna(width):
                ax.barh(y, width, left=left, height=0.52, color=color, ec="white", lw=1.5)
                left += width
        _beside(ax, -0.02, y + 0.16, row.Index, ha="right", fontweight="bold")
        _beside(ax, -0.02, y - 0.20, row.role, ha="right", color=MUTED)
        _beside(ax, 1.27, y, row.evaluated, ha="right")
        if pd.isna(row.discordant):
            ax.text(left + 6_000, y, "other cohorts not published", va="center", color=MUTED)
    _beside(ax, 1.27, len(cohorts) - 0.35, "Main evaluation", ha="right", color=MUTED)
    ax.set(xlim=(0, 410_000), ylim=(-0.5, len(cohorts) - 0.5), yticks=[], xticks=range(0, 400_001, 100_000),
           xlabel="Casualties")
    ax.xaxis.set_major_formatter("{x:,.0f}")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=color, label=label) for _, color, label in parts],
               loc="upper left", bbox_to_anchor=(0, 1 - 0.62 / 3.9), ncols=3, handlelength=1.1, columnspacing=1.2)
    return fig


# Section 3

@_chart
def model_comparison(runs):
    """F2. Training and 2024 AP of every run. Columns: family, candidate_id, ap, ap_train, selected."""
    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    fig.subplots_adjust(left=0.44, right=0.90, top=0.862, bottom=0.075)
    _headline(fig, "Histogram gradient boosting ranked highest in 2024",
              "Average precision of 17 runs: training data against the 2024 validation year")
    y = -np.arange(len(runs))
    ax.hlines(y, runs["ap"], runs["ap_train"], color=LINK, lw=2)
    ax.plot(runs["ap_train"], y, "s", ms=6.5, color=TEAL)
    ax.plot(runs["ap"], y, "o", ms=8, color=NAVY)
    ring = {"mfc": "none", "mec": ORANGE, "mew": 2}
    ax.plot(runs["ap"].where(runs["selected"]), y, "o", ms=13, **ring)
    for number, (family, group) in enumerate(runs.groupby("family", sort=False)):
        top, bottom = -group.index[0] + 0.5, -group.index[-1] - 0.5
        if number % 2 == 0:
            ax.axhspan(bottom, top, xmin=-0.94, xmax=1.20, color=BAND, lw=0, clip_on=False, zorder=0)
        name = FAMILY_NAMES[family].replace(" ", "\n", 2 if family == "hgb" else 1)
        _beside(ax, -0.92, (top + bottom) / 2, name, fontweight="bold")
    for row in runs.itertuples():
        weight = "bold" if row.selected else "normal"
        _beside(ax, -0.03, -row.Index, SETTING_NAMES[row.candidate_id], ha="right", fontweight=weight)
        _beside(ax, 1.17, -row.Index, f"{row.ap:.3f}", ha="right", fontweight=weight)
    _beside(ax, 1.17, 0.75, "2024 AP", ha="right", va="baseline", color=MUTED)
    tree = runs.index[runs["candidate_id"] == "dt_baseline"][0]
    ax.text(0.955, -tree + 0.47, "nearly perfect on training data", ha="right", va="center")
    ax.set(xlim=(0.18, 1.03), ylim=(-16.5, 0.5), yticks=[], xticks=np.arange(0.2, 1.01, 0.2),
           xlabel="Average precision (AP)")
    _legend(fig, [_mark(TEAL, "s", "Training, 2021–2023"), _mark(NAVY, "o", "Validation, 2024"),
                  plt.Line2D([], [], ls="", marker="o", ms=11, label="Selected in its family", **ring)])
    return fig


# Section 4

@_chart
def missing_vs_recorded(fields):
    """F3. KSI share by field. Columns: field, missing_pct, ksi_missing, ksi_recorded, difference."""
    fig, ax = plt.subplots(figsize=(8.6, 5.3))
    fig.subplots_adjust(left=0.27, right=0.74, top=0.79, bottom=0.10)
    _headline(fig, "Missing fields often went with a lower KSI share",
              "KSI share of training casualties, 2021–2023, for the 12 largest differences")
    y = np.arange(len(fields))[::-1]
    ax.hlines(y, fields["ksi_missing"], fields["ksi_recorded"], color=LINK, lw=2)
    ax.plot(fields["ksi_recorded"], y, "o", ms=8, color=NAVY)
    ax.plot(fields["ksi_missing"], y, "s", ms=7, color=TEAL)
    for position, row in zip(y, fields.itertuples()):
        _beside(ax, -0.03, position, row.field, ha="right")
        _beside(ax, 1.22, position, _minus(f"{row.difference:+.1f}"), ha="right")
        _beside(ax, 1.47, position, f"{row.missing_pct:.1f}%", ha="right")
    for x, text in ((1.22, "Difference\n(points)"), (1.47, "Records\nmissing")):
        _beside(ax, x, len(fields) - 0.35, text, ha="right", va="bottom", color=MUTED)
    ax.set(xlim=(0, 33), ylim=(-0.6, len(fields) - 0.4), yticks=[], xticks=range(0, 31, 10), xlabel="KSI share")
    ax.xaxis.set_major_formatter("{x:.0f}%")
    _legend(fig, [_mark(TEAL, "s", "Field missing"), _mark(NAVY, "o", "Field recorded")])
    return fig


# Section 5

@_chart
def balancing_effect(changes):
    """F4. Change in AP and Brier score against natural sampling. Columns: metric, label, value, lo, hi."""
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 4.5))
    fig.subplots_adjust(left=0.20, right=0.65, top=0.77, bottom=0.15, hspace=1.15)
    _headline(fig, "Balancing lowered AP and raised the Brier score",
              "Change against training on the natural class shares, 2024 validation year")
    panels = {"AP": ("Average precision (higher is better)", (-0.0125, 0.0025), [-0.010, -0.005, 0]),
              "Brier": ("Brier score (lower is better)", (-0.01, 0.055), [0, 0.02, 0.04])}
    for ax, (metric, (title, xlim, ticks)) in zip(axes, panels.items()):
        rows = changes[changes["metric"] == metric].assign(color=NAVY, marker="o", final_test=False)
        _forest_panel(ax, rows, title, "+.4f", xlim)
        ax.set_xticks(ticks)
    _forest_columns(axes[0], 1.95, "Change")
    axes[0].set_xlabel("Change in AP")
    axes[1].set_xlabel("Change in Brier score")
    return fig


# Section 6

@_chart
def permutation_importance(repeats, ranks):
    """F5. Left: loss of AP in each repeat for HGB-S0. Right: mean loss under S0 and S2, with the ranks.

    repeats has the columns group and loss; ranks is indexed by group, in display order, with S0, S2, rank_S0, rank_S2.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.6, 5.4), sharey=True)
    fig.subplots_adjust(left=0.265, right=0.845, top=0.75, bottom=0.10, wspace=0.17)
    _headline(fig, "Casualty role and type mattered most to the model",
              "Loss of average precision when a feature or group is shuffled, 2024 sample")
    for y, row in zip(range(len(ranks) - 1, -1, -1), ranks.itertuples()):
        loss = repeats.loc[repeats["group"] == row.Index, "loss"]
        left.plot(loss, np.full(len(loss), y), "o", ms=4.5, color=GREY, alpha=0.75)
        left.plot(loss.mean(), y, "|", ms=15, mew=2.6, color=NAVY)
        right.hlines(y, row.S0, row.S2, color=LINK, lw=2)
        right.plot(row.S0, y, "o", ms=7.5, color=NAVY)
        right.plot(row.S2, y, "s", ms=6, color=TEAL)
        _beside(left, -0.04, y, GROUP_NAMES.get(row.Index, row.Index.replace("_", " ")), ha="right")
        moved = "bold" if abs(row.rank_S0 - row.rank_S2) >= 10 else "normal"
        _beside(right, 1.17, y, f"{row.rank_S0:.0f}", ha="right", fontweight=moved)
        _beside(right, 1.41, y, f"{row.rank_S2:.0f}", ha="right", fontweight=moved)
    top = len(ranks) - 0.35
    _beside(right, 1.17, top, "Rank\nS0", ha="right", va="bottom", color=MUTED)
    _beside(right, 1.41, top, "Rank\nS2", ha="right", va="bottom", color=MUTED)
    for ax, title in ((left, "Main model, HGB-S0"), (right, "HGB-S0 and HGB-S2")):
        ax.set(xlim=(-0.006, 0.155), ylim=(-0.6, len(ranks) - 0.4), yticks=[], xticks=[0, 0.05, 0.10, 0.15],
               xlabel="Loss of AP")
        ax.set_title(title, pad=10)
    _legend(fig, [_mark(GREY, ".", "One of five repeats"), _mark(NAVY, "|", "Mean", mew=2.6),
                  _mark(NAVY, "o", "Mean, S0"), _mark(TEAL, "s", "Mean, S2")], ncols=4)
    return fig


# Section 7

@_chart
def final_test_ap(scores):
    """F6. AP in 2024 and 2026. Columns: family, period, value, lo, hi; two rows per family in display order."""
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    fig.subplots_adjust(left=0.36, right=0.71, top=0.80, bottom=0.11)
    _headline(fig, "The model families kept their 2024 order in 2026",
              "Average precision with 95% intervals, selected model of each family")
    styles = {"2024": (NAVY, "o"), "2026, Jan–Jun": (TEAL, "s")}
    for number, (family, rows) in enumerate(scores.groupby("family", sort=False)):
        middle = -2 * number
        if number % 2 == 0:
            ax.axhspan(middle - 1, middle + 1, xmin=-1.03, xmax=1.83, color=BAND, lw=0, clip_on=False, zorder=0)
        name = FAMILY_NAMES[family].replace(" ", "\n", 2 if family == "hgb" else 1)
        _beside(ax, -1.01, middle, name, fontweight="bold")
        for y, row in zip((middle + 0.42, middle - 0.42), rows.itertuples()):
            _estimate(ax, y, row, row.period, *styles[row.period], ".3f", bold=row.period != "2024")
    _forest_columns(ax, 1.25, "AP")
    ax.set(xlim=(0.20, 0.48), ylim=(-9, 1), yticks=[], xticks=[0.2, 0.3, 0.4], xlabel="Average precision (AP)")
    return fig


# Section 8

@_chart
def missing_data_gain(gain):
    """F7. AP difference from S0 in both periods. Columns: strategy, label, value, lo, hi, final_test."""
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 4.4), sharex=True)
    fig.subplots_adjust(left=0.20, right=0.65, top=0.75, bottom=0.19, hspace=0.45)
    _headline(fig, "The gain seen in 2024 was much smaller in 2026",
              "Difference in average precision (AP) from simple imputation, S0")
    panels = {"S1": ("S1 − S0: imputation with missing-value indicators", NAVY, "o"),
              "S2": ("S2 − S0: missing values handled by the model", TEAL, "s")}
    for ax, (strategy, (title, color, marker)) in zip(axes, panels.items()):
        rows = gain[gain["strategy"] == strategy].assign(color=color, marker=marker)
        _forest_panel(ax, rows, title, "+.4f", (-0.002, 0.0145))
    _forest_columns(axes[0], 1.75)
    axes[1].set_xticks([0, 0.005, 0.010])
    axes[1].set_xlabel("Difference in AP", labelpad=26)
    _direction(axes[1], "S0 higher", "S1 or S2 higher")
    return fig


@_chart
def fixed_thresholds(rates):
    """F8. Rates at the thresholds fixed in 2024. Columns: strategy, period, threshold, flagged, recall, fpr."""
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 4.6), sharey=True)
    fig.subplots_adjust(left=0.035, right=0.965, top=0.66, bottom=0.09, wspace=0.16)
    _headline(fig, "Fixed thresholds flagged a larger share of casualties in 2026",
              "Rates at the threshold chosen on 2024 data; 2026 covers January to June")
    panels = {"flagged": "Flagged as KSI\n(share of all casualties)", "recall": "Recall\n(share of KSI casualties)",
              "fpr": "False positive rate\n(share of slight casualties)"}
    styles = {"S0": (NAVY, "o"), "S2": (TEAL, "s")}
    handles = []
    for strategy, rows in rates.groupby("strategy"):
        color, marker = styles[strategy]
        handles.append(_mark(color, marker, f"HGB-{strategy}, threshold {rows['threshold'].iloc[0]:.4f}"))
        for ax, name in zip(axes, panels):
            ax.plot([0, 1], 100 * rows[name], marker=marker, ms=8, lw=2, color=color)
            for x, value in enumerate(100 * rows[name]):
                ax.text(x + (0.08 if x else -0.08), value, f"{value:.1f}%", ha="left" if x else "right", va="center",
                        fontweight="bold" if x else "normal")
    for ax, title in zip(axes, panels.values()):
        ax.set(xlim=(-0.58, 1.58), ylim=(24, 86), xticks=[0, 1], xticklabels=["2024", "2026"], yticks=[])
        ax.set_title(title, linespacing=1.3)
    _legend(fig, handles)
    return fig


# Section 9

@_chart
def label_effect(effect):
    """F9. Brier(HARD) − Brier(SOFT), drawn × 1000.

    Columns: pair, label, value, lo, hi, includes_zero, final_test.
    """
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 6.1), sharex=True)
    fig.subplots_adjust(left=0.20, right=0.66, top=0.75, bottom=0.17, hspace=0.30)
    _headline(fig, "Recorded labels gave the lower Brier score in 2026",
              "Brier(HARD) − Brier(SOFT), × 1000, before calibration")
    effect = effect.assign(value=1000 * effect["value"], lo=1000 * effect["lo"], hi=1000 * effect["hi"])
    hard, soft, unclear = (NAVY, "o"), (TEAL, "s"), (BLACK, "D")
    styles = [unclear if row.includes_zero else soft if row.value > 0 else hard for row in effect.itertuples()]
    effect["color"], effect["marker"] = zip(*styles)
    panels = {"main": "Trained on all police forces (main comparison)",
              "met_excluded": "Metropolitan Police excluded from training"}
    for ax, (pair, title) in zip(axes, panels.items()):
        _forest_panel(ax, effect[effect["pair"] == pair], title, "+.2f", (-3.1, 1.1))
    _legend(fig, [_mark(*hard, "HARD lower"), _mark(*soft, "SOFT lower"), _mark(*unclear, "Interval includes zero")])
    _forest_columns(axes[0], 3.75, "Difference\n× 1000", "95% interval\n× 1000")
    axes[1].set_xticks([-3, -2, -1, 0, 1])
    axes[1].set_xlabel("Brier(HARD) − Brier(SOFT), × 1000", labelpad=26)
    _direction(axes[1], "HARD has the lower Brier score", "SOFT lower")
    fig.text(0.01, 0.012, "* Part of the 2025 full-year row, so the two rows overlap.", color=MUTED)
    return fig


@_chart
def calibration_map(curves):
    """F10. Platt transformation fitted on 2024. Index: original probability; columns: HARD, SOFT."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.6, 4.2))
    fig.subplots_adjust(left=0.075, right=0.970, top=0.70, bottom=0.14, wspace=0.24)
    _headline(fig, "The 2024 calibration raised low and middle probabilities",
              "Recorded Platt transformation of each model. This is not a reliability diagram")
    left.plot([0, 1], [0, 1], color=GREY, lw=1.3)
    right.axhline(0, color=GREY, lw=1.3)
    for name, color, line in (("HARD", NAVY, "-"), ("SOFT", TEAL, (0, (5, 1.5)))):
        left.plot(curves.index, curves[name], color=color, lw=2.2, ls=line)
        right.plot(curves.index, 100 * (curves[name] - curves.index), color=color, lw=2.2, ls=line)
    for ax, title in ((left, "Calibrated probability"), (right, "Change in probability (points)")):
        ax.grid(axis="y")
        ax.set(xlim=(0, 1), xticks=np.arange(0, 1.01, 0.25), xlabel="Original predicted probability")
        ax.set_title(title)
    left.set(ylim=(-0.05, 1.05), yticks=np.arange(0, 1.01, 0.25))
    right.yaxis.set_major_formatter(lambda value, _: _minus(f"{value:+.0f}") if value else "0")
    fig.legend(handles=[plt.Line2D([], [], color=NAVY, lw=2.2, label="HARD"),
                        plt.Line2D([], [], color=TEAL, lw=2.2, ls=(0, (5, 1.5)), label="SOFT"),
                        plt.Line2D([], [], color=GREY, lw=1.3, label="No change")],
               loc="upper left", bbox_to_anchor=(0, 1 - 0.62 / 4.2), ncols=3)
    return fig
