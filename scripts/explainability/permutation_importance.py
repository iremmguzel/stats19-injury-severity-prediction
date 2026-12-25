"""Grouped permutation importance of the four models selected in E1, by raw feature group and consistent with the
level (collision, vehicle, casualty) of each group. SHAP is in shap_analysis.py. No 2026 data are used and nothing is
trained; only the recorded models are loaded.

Usage: python -m scripts.explainability.permutation_importance <analytic table> <output folder> \
    lr=<joblib> dt=<joblib> rf=<joblib> hgb=<joblib>
Output: perm_indices.npz (+ .json), perm_raw.csv, perm_summary.csv, xai_unrealistic_combinations.csv,
perm_rank_compare.csv, permutation_manifest.json"""
import json
import os
import sys
import time

import joblib
import pandas as pd
from src.config import FEATURES, EVAL_COHORT, LEVEL, XAI_GROUPS
from src.runner import sha256_file
from src.xai import permutation as px

# Feature pairs across levels (casualty, vehicle, collision) used to measure how many shuffled rows form combinations
# never seen in training
PAIRS = [("casualty_type", "vehicle_type"), ("casualty_class", "vehicle_type"), ("pedestrian_location", "junction_detail"),
         ("vehicle_type", "speed_limit"), ("vehicle_type", "urban_or_rural_area"), ("age_of_driver", "age_of_casualty"),
         ("junction_location", "junction_detail"), ("casualty_type", "speed_limit")]


def main(table_p, out, **models):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    df = pd.read_parquet(table_p)
    val = df[(df.split == "val") & (df.cohort == EVAL_COHORT)]
    ex = px.sample_eval_rows(val).reset_index(drop=True)
    groups = px.define_groups(FEATURES)
    idx, meta = px.make_perm_indices(ex, groups)
    px.save_perm_indices(idx, meta, os.path.join(out, "perm_indices.npz"))
    idx, meta = px.load_perm_indices(os.path.join(out, "perm_indices.npz"), ex)
    y = ex.y_raw.to_numpy()
    summ_all = {}
    raw_all = []
    info = {"n_rows": len(ex), "n_collisions": int(ex.collision_index.nunique()), "pos_rate": float(y.mean()),
            "R": meta["R"], "groups": len(groups), "models": {}}
    for fam, path in models.items():
        f = joblib.load(path)
        pre, m = f["pre"], f["model"]
        t = time.time()
        pp = lambda X: m.predict_proba(pre.transform(X[FEATURES]))[:, 1]
        raw, summ = px.grouped_importance(pp, ex, FEATURES, y, idx, meta)
        raw["model"] = fam
        summ["model"] = fam
        raw_all.append(raw)
        summ_all[fam] = summ
        info["models"][fam] = {"model_sha256": sha256_file(path), "base_ap": float(raw.base_score.iloc[0]), "seconds": round(time.time() - t, 1)}
        print(fam, info["models"][fam], flush=True)
    raw = pd.concat(raw_all)
    raw.to_csv(os.path.join(out, "perm_raw.csv"), index=False)
    summ = pd.concat(summ_all.values())
    summ.to_csv(os.path.join(out, "perm_summary.csv"), index=False)
    # Unrealistic combinations: for the pairs that cross the shuffled columns of a group, the share of rows of its first
    # repeat whose combination has no support in training
    tr = df[df.split == "train"]
    u = px.unit_ids(ex)
    g_rows = []
    for g, (lvl, cols) in sorted(groups.items()):
        pairs = [p for p in PAIRS if set(p) <= set(FEATURES) and (p[0] in cols) != (p[1] in cols)]
        if not pairs:
            continue
        Xp = px.apply_perm(ex[FEATURES], cols, u[lvl], idx[f"{g}__r0"])
        v = px.train_support_violations(tr, Xp, pairs)
        base = px.train_support_violations(tr, ex[FEATURES], pairs)
        v["group"] = g
        v["unseen_share_original"] = base.unseen_share.to_numpy()
        g_rows.append(v)
    pd.concat(g_rows).to_csv(os.path.join(out, "xai_unrealistic_combinations.csv"), index=False)
    # Rank comparison between models (descriptive only)
    fams = list(summ_all)
    comp = []
    for i, a in enumerate(fams):
        for b in fams[i + 1:]:
            comp.append({"a": a, "b": b, **px.rank_compare(summ_all[a], summ_all[b])})
    pd.DataFrame(comp).to_csv(os.path.join(out, "perm_rank_compare.csv"), index=False)
    info["seconds_total"] = round(time.time() - t0, 1)
    info["perm_meta_sample_hash"] = meta["sample_row_hash"]
    json.dump(info, open(os.path.join(out, "permutation_manifest.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(info, ensure_ascii=False)[:600])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], **dict(a.split("=", 1) for a in sys.argv[3:]))
