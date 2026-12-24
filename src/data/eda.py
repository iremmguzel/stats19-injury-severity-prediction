"""Exploratory figures of the analytic table. Training rows 2021-2023 ONLY; from 2024 only feature completeness is
used (the target is not read).

Usage:
    python -m src.data.eda <analytic_table_dev.parquet> <code_map.csv> <cramers_v_train.csv> <output folder>

Output: eda1...eda6 PNG files + eda_summary.json (the numbers behind the figures)
"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"     # validated categorical order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COHORTS = ["concordant_ibrs", "concordant_non_ibrs", "discordant"]


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main(argv=None):
    TAB, KM, CV, OUT = (sys.argv[1:] if argv is None else argv)[:4]
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 11.5, "axes.titleweight": "bold",
                         "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "savefig.dpi": 170, "savefig.bbox": "tight"})
    t = pd.read_parquet(TAB)
    tr = t[t.split == "train"].copy()
    va = t[t.split == "val"]
    year = tr.collision_index.str[:4].astype(int)
    km = pd.read_csv(KM)
    lab = lambda f: {int(c): l for c, l in zip(km[km.feature == f].code, km[km.feature == f].label)}
    FEATS = [c for c in t.columns[9:]]
    overall = tr.y_raw.mean()
    S = {"source": "training rows 2021-2023 only (y_raw); 2024 feature completeness only", "train_n": len(tr),
         "train_ksi_rate": round(overall, 4)}

    # 1) KSI rate by year + class balance
    r = tr.groupby(year).y_raw.agg(["mean", "size", "sum"])
    cnt = tr.y_raw.value_counts().sort_index()
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.2, 1]})
    a.bar(r.index.astype(str), 100 * r["mean"], color=BLUE, width=0.55)
    for x, v in zip(r.index.astype(str), 100 * r["mean"]):
        a.text(x, v + 0.3, f"{v:.1f}%", ha="center", color=INK, fontsize=10)
    a.set_ylim(0, 26)
    a.set_ylabel("KSI rate (%)")
    a.set_title("KSI rate by year (training)")
    grid(a)
    b.barh(["Slight (0)", "KSI (1)"], cnt.values, color=[BLUE, ORANGE], height=0.5)
    for i, v in enumerate(cnt.values):
        b.text(v + 4000, i, f"{v:,}" + f"  ({100 * v / cnt.sum():.1f}%)", va="center", color=INK)
    b.set_xlim(0, cnt.max() * 1.45)
    b.set_title(f"Class balance (training, {len(tr):,})")
    b.set_xticks([])
    b.spines["bottom"].set_visible(False)
    fig.savefig(os.path.join(OUT, "eda1_ksi_rate_and_class_balance.png"))
    plt.close(fig)
    S["eda1"] = {"ksi_rate_by_year_%": {int(k): round(100 * v, 2) for k, v in r["mean"].items()},
                 "class_counts": {"slight": int(cnt[0]), "ksi": int(cnt[1])}}

    # 2) Missingness by cohort (training) + 2024 completeness
    miss = pd.DataFrame({c: 100 * tr[tr.cohort == c][FEATS].isna().mean() for c in COHORTS})
    miss["2024 (validation, all)"] = 100 * va[FEATS].isna().mean()
    show = miss[(miss.iloc[:, :3].max(axis=1) >= 0.5)].sort_values("concordant_ibrs")
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(show) + 1.3))
    y = np.arange(len(show))
    h = 0.26
    for i, (c, col) in enumerate(zip(COHORTS, [BLUE, ORANGE, AQUA])):
        ax.barh(y - (i - 1) * h, show[c], height=h - 0.03, color=col, label=c)
    for yi, f in zip(y, show.index):
        ax.text(show.loc[f].iloc[:3].max() + 0.6, yi, f"2024: {show.loc[f, '2024 (validation, all)']:.1f}%", va="center",
                color=INK2, fontsize=8.5)
    ax.set_yticks(y, show.index)
    ax.set_xlabel("Missing share (%), training 2021-2023")
    grid(ax, "x")
    ax.set_title("Missingness per feature by cohort (features with >= 0.5%)")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.savefig(os.path.join(OUT, "eda2_missingness_by_cohort.png"))
    plt.close(fig)
    S["eda2"] = miss.round(2).to_dict(orient="index")

    # 3) KSI rate per category
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.8))

    def ksi_bar(ax, s, title, labels=None, top=None, min_n=500):
        g = tr.groupby(s).y_raw.agg(["mean", "size"])
        g = g[g["size"] >= min_n]
        if top:
            g = g.sort_values("size", ascending=False).head(top)
        names = [labels.get(int(k), str(k)) if labels else str(k) for k in g.index]
        names = [n.replace(" rider or passenger", "").replace(" occupant", "") for n in names]
        names = [n if len(n) <= 34 else n[:32] + "..." for n in names]
        ax.barh(names, 100 * g["mean"], color=BLUE, height=0.6)
        ax.axvline(100 * overall, color=INK2, ls="--", lw=1)
        for i, (v, n) in enumerate(zip(100 * g["mean"], g["size"])):
            ax.text(v + 0.6, i, f"{v:.1f}%", va="center", fontsize=8.5, color=INK)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("KSI rate (%); dashed line: training mean")
        grid(ax, "x")
        return {str(k): {"ksi_%": round(100 * m, 2), "n": int(n)} for k, m, n in zip(g.index, g["mean"], g["size"])}

    S["eda3"] = {
        "speed_limit": ksi_bar(axs[0, 0], tr.speed_limit.astype("Int64"), "Speed limit (mph)"),
        "casualty_type": ksi_bar(axs[0, 1], tr.casualty_type.astype("Int64"), "Casualty type (8 most frequent)",
                                 lab("casualty_type"), top=8),
        "age_band": ksi_bar(axs[1, 0], pd.cut(tr.age_of_casualty, [-1, 15, 24, 39, 59, 74, 120],
                                              labels=["0–15", "16–24", "25–39", "40–59", "60–74", "75+"]).astype(str).replace("nan", np.nan),
                            "Casualty age (band)"),
        "light_conditions": ksi_bar(axs[1, 1], tr.light_conditions.astype("Int64"), "Light conditions", lab("light_conditions")),
    }
    fig.suptitle("KSI rate per category (training 2021-2023, levels with >= 500 rows)", fontweight="bold", color=INK, y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "eda3_ksi_rate_by_category.png"))
    plt.close(fig)

    # 4) Age histograms
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=False)
    for ax, f, ttl in ((axs[0], "age_of_casualty", "Casualty age"), (axs[1], "age_of_driver", "Driver age")):
        v = tr[f].dropna()
        ax.hist(v, bins=np.arange(0, 101, 2), color=BLUE, edgecolor="white", linewidth=0.6)
        ax.axvline(v.median(), color=INK2, ls="--", lw=1)
        ax.text(v.median() + 1.5, ax.get_ylim()[1] * 0.9, f"median {v.median():.0f}", color=INK2)
        ax.set_title(f"{ttl} (training; missing {100 * tr[f].isna().mean():.1f}%)")
        ax.set_xlabel("age")
        grid(ax)
    fig.savefig(os.path.join(OUT, "eda4_age_histograms.png"))
    plt.close(fig)
    S["eda4"] = {f: {"median": float(tr[f].median()), "missing_%": round(100 * tr[f].isna().mean(), 2)}
                 for f in ("age_of_casualty", "age_of_driver")}

    # 5) Association heatmap (Cramér's V matrix, training rows)
    cv = pd.read_csv(CV, index_col=0).loc[FEATS, FEATS]
    mask = np.triu(np.ones_like(cv, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(10.5, 9))
    im = ax.imshow(np.ma.masked_where(mask, cv.values), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(FEATS)), FEATS, rotation=90, fontsize=7.5)
    ax.set_yticks(range(len(FEATS)), FEATS, fontsize=7.5)
    for i in range(len(FEATS)):
        for j in range(i):
            if cv.values[i, j] >= 0.4:
                ax.text(j, i, f"{cv.values[i, j]:.2f}".replace("0.", ".")[:3], ha="center", va="center", fontsize=6,
                        color="white" if cv.values[i, j] > 0.6 else INK)
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.6, label="Cramér's V (bias-corrected)")
    ax.set_title("Association between features (training 2021-2023; values >= 0.40 shown)")
    fig.savefig(os.path.join(OUT, "eda5_association_heatmap.png"))
    plt.close(fig)
    pairs = [(FEATS[i], FEATS[j], round(float(cv.values[i, j]), 3)) for i in range(len(FEATS)) for j in range(i)
             if cv.values[i, j] >= 0.4]
    S["eda5_v_ge_0.40"] = sorted(pairs, key=lambda x: -x[2])

    # 6) Class counts before and after balancing (random undersampling, training rows only)
    pos, neg = int(cnt[1]), int(cnt[0])
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(2)
    w = 0.36
    ax.bar(x - w / 2, [neg, pos], w - 0.03, color=BLUE, label="Slight (0)")
    ax.bar(x + w / 2, [pos, pos], w - 0.03, color=ORANGE, label="KSI (1)")
    for xi, v in zip([0 - w / 2, 1 - w / 2, 0 + w / 2, 1 + w / 2], [neg, pos, pos, pos]):
        ax.text(xi, v + 5000, f"{v:,}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, ["Natural training set", "Random undersampling\n(seed 42)"])
    ax.set_ylabel("rows")
    grid(ax)
    ax.set_ylim(0, neg * 1.15)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.set_title(f"Before and after balancing (training only; {neg - pos:,} slight rows are not used)")
    fig.savefig(os.path.join(OUT, "eda6_class_balance_before_after_undersampling.png"))
    plt.close(fig)
    S["eda6"] = {"natural": {"slight": neg, "ksi": pos}, "undersampling": {"slight": pos, "ksi": pos},
                 "unused_slight": neg - pos}

    json.dump(S, open(os.path.join(OUT, "eda_summary.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: S[k] for k in ("train_n", "train_ksi_rate", "eda1", "eda4", "eda6")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
