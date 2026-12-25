"""Grouped, level-aware permutation importance on raw features.

- Values are shuffled in the raw columns, before the preprocessing pipeline, so one-hot columns and S1 missingness
  indicators change together with their source feature.
- Each feature is shuffled at its own level (`config.LEVEL`): collision-level features once per collision,
  vehicle-level features once per vehicle and casualty-level features once per casualty row.
- The extra feature groups (`config.XAI_GROUPS`) are shuffled as one unit at their own level.
- The permutation indices (group x repeat) are generated once from seed 20261128 and saved as .npz plus a JSON
  manifest; every model and every arm uses the same indices. The random stream of a group depends on its position in
  `permutation_order`, not on its display name.
- If the time budget is exceeded, R = 3 is used for ALL models in that comparison, taking the first three repeats of the
  same file.
- Unrealistic combinations: after shuffling, the share of cross-level value pairs that never occur in the training data.
"""
import hashlib, json
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from ..config import EVAL_SEED, LEVEL, XAI_GROUP_ORDER, XAI_GROUPS, XAI_R, XAI_N_ROWS


def unit_ids(df):
    """Per-row unit codes (0..n-1) for the collision, vehicle and casualty levels, keyed by the `LEVEL` names."""
    veh = df["collision_index"].astype(str) + "|" + df["vehicle_reference"].astype(str)
    return {"collision": pd.factorize(df["collision_index"])[0], "vehicle": pd.factorize(veh)[0],
            "casualty": np.arange(len(df))}


def permutation_order(groups):
    """Return the group names in permutation order: extra groups first (in `XAI_GROUP_ORDER`), then single features
    alphabetically.

    The position of a group in this list is its seed index `gi`, counted over the groups that are present, so a
    partial feature set keeps the relative order of the groups it contains. The order equals the sorted order of the
    group names used in the study, whose extra-group names sorted before every feature name.
    """
    def key(name):
        return (0, XAI_GROUP_ORDER.index(name)) if name in XAI_GROUP_ORDER else (1, name)
    return sorted(groups, key=key)


def define_groups(features):
    g = {f: (LEVEL[f], [f]) for f in features}
    g.update({k: v for k, v in XAI_GROUPS.items() if all(c in features for c in v[1])})
    return g


def sample_eval_rows(df, n=XAI_N_ROWS, seed=EVAL_SEED):
    """Collision-clustered sample of the evaluation rows (2024 concordant_ibrs).

    Collisions are added in random order until about n casualty rows are reached; whole collisions are kept.
    """
    rng = np.random.default_rng(seed)
    cols = np.sort(np.asarray(df["collision_index"].unique().tolist(), dtype=object))   # sorted: backend-independent
    cols = cols[rng.permutation(len(cols))]
    sizes = df.groupby("collision_index").size().reindex(cols).to_numpy()
    keep = set(cols[: int(np.searchsorted(np.cumsum(sizes), n)) + 1])
    return df[df["collision_index"].isin(keep)]


def make_perm_indices(df, groups, R=XAI_R, seed=EVAL_SEED):
    u = unit_ids(df)
    out = {}
    for gi, g in enumerate(permutation_order(groups)):
        n = int(u[groups[g][0]].max() + 1)
        for r in range(R):
            out[f"{g}__r{r}"] = np.random.default_rng([seed, gi, r]).permutation(n)
    meta = {"seed": seed, "R": R, "groups": {g: [groups[g][0], groups[g][1]] for g in permutation_order(groups)},
            "sample_row_hash": hashlib.sha256(df["row_id"].astype(str).str.cat(sep=",").encode()).hexdigest()}
    return out, meta


def save_perm_indices(idx, meta, path):
    np.savez_compressed(path, **idx)
    json.dump(meta, open(str(path) + ".json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def load_perm_indices(path, df):
    meta = json.load(open(str(path) + ".json", encoding="utf-8"))
    if meta["sample_row_hash"] != hashlib.sha256(df["row_id"].astype(str).str.cat(sep=",").encode()).hexdigest():
        raise ValueError("the permutation file does not belong to this explanation sample")
    return dict(np.load(path)), meta


def apply_perm(X, cols, units, perm):
    first = pd.Series(np.arange(len(X))).groupby(units).first().to_numpy()
    src = first[perm[units]]
    Xp = X.copy()
    for c in cols:
        Xp[c] = X[c].to_numpy()[src]
    return Xp


def grouped_importance(predict_proba, df, features, y, idx, meta, R=None, score="ap", extra_score=None):
    """Importance of each feature or group as the score loss after permutation.

    predict_proba maps raw X to probabilities (preprocessing + model). R is the number of repeats to use
    (at most meta["R"]; R = 3 is the time-budget fallback).
    """
    R = meta["R"] if R is None else R
    groups = {g: tuple(v) for g, v in meta["groups"].items()}
    u = unit_ids(df)
    X = df[features]
    sf = {"ap": average_precision_score, "brier": lambda yy, pp: -np.mean((pp - yy) ** 2)}[score]
    base = sf(y, predict_proba(X))
    rows = []
    for g in permutation_order(groups):
        lvl, cols = groups[g]
        for r in range(R):
            pp = predict_proba(apply_perm(X, cols, u[lvl], idx[f"{g}__r{r}"]))
            rows.append({"group": g, "level": lvl, "repeat": r, "metric": score, "base_score": base, "perm_score": sf(y, pp),
                         "loss": base - sf(y, pp)})
    raw = pd.DataFrame(rows)
    summ = raw.groupby(["group", "level"]).loss.agg(mean_loss="mean", sd="std").reset_index()
    summ["rank"] = summ.mean_loss.rank(ascending=False, method="min").astype(int)
    return raw, summ.sort_values("rank")


def train_support_violations(train_df, perm_df, pairs):
    """Share of (a, b) value combinations in the permuted data that never occur in the training data.

    pairs: [(a, b), ...] cross-level feature pairs.
    """
    out = []
    for a, b in pairs:
        seen = set(map(tuple, train_df[[a, b]].astype(str).drop_duplicates().to_numpy()))
        combos = map(tuple, perm_df[[a, b]].astype(str).to_numpy())
        out.append({"pair": f"{a}~{b}", "unseen_share": float(np.mean([c not in seen for c in combos]))})
    return pd.DataFrame(out)


def rank_compare(summ_a, summ_b, k=10):
    """Compare two importance rankings: Spearman correlation and top-k overlap (descriptive only)."""
    m = summ_a[["group", "mean_loss"]].merge(summ_b[["group", "mean_loss"]], on="group", suffixes=("_a", "_b"))
    rho = m["mean_loss_a"].rank().corr(m["mean_loss_b"].rank())
    ta = set(summ_a.nsmallest(k, "rank").group)
    tb = set(summ_b.nsmallest(k, "rank").group)
    return {"spearman": float(rho), f"top{k}_overlap": len(ta & tb) / k}
