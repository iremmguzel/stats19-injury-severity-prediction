"""Permutation importance of the E4 HARD/SOFT pair. No fit: the two recorded models are loaded.

The method is the one of the main XAI analysis: permutation importance grouped by raw feature and kept consistent across
encoding levels, on 20,000 casualties sampled by collision from 2024 `concordant_ibrs`, R = 5, seed 20261128, with the
shared index file `runs/explainability/permutation/perm_indices.npz`. Two scores are used for E4: loss of AP and
increase of Brier score, both against `y_raw` on the same sample (the evaluation label of both arms). The model SHA-256
values must match the manifests. Spearman correlation and top-10 overlap are descriptive only; the standard deviation is
not a confidence interval, and nothing here is causal. The rate of implausible feature combinations depends only on the
data and the permutations, so the value of the main XAI analysis applies unchanged.

Usage: python -m src.label_sensitivity.explainability <hard_manifest> <soft_manifest> --dest runs/e4/xai
"""
import argparse
import json
import os
import sys

import joblib
import pandas as pd

from ..config import EVAL_COHORT, FEATURES
from ..runner import sha256_file
from ..xai import permutation as px

TABLE = os.path.join("data", "processed", "analytic", "analytic_table_dev.parquet")
PERM = os.path.join("runs", "explainability", "permutation", "perm_indices.npz")


def _predictor(manifest, model_path=None):
    path = model_path or manifest["model_path"]
    if sha256_file(path) != manifest["model_sha256"]:
        raise ValueError(f"{path}: model SHA-256 does not match the manifest")
    f = joblib.load(path)
    pre, m = f["pre"], f["model"]
    return (lambda X: m.predict_proba(pre.transform(X[FEATURES]))[:, 1]), path


def run_pair(hard_manifest, soft_manifest, hard_model=None, soft_model=None, table=TABLE, perm=PERM):
    df = pd.read_parquet(table) if str(table).endswith(".parquet") else pd.read_csv(table)
    val = df[(df.split == "val") & (df.cohort == EVAL_COHORT)]
    ex = px.sample_eval_rows(val).reset_index(drop=True)
    idx, meta = px.load_perm_indices(perm, ex)                       # sample hash must match the shared index file
    y = ex.y_raw.to_numpy()
    raws, summs, info = [], {}, {"n_rows": int(len(ex)), "sample_hash": meta["sample_row_hash"], "R": meta["R"], "models": {}}
    for arm, man, mp in (("hard", hard_manifest, hard_model), ("soft", soft_manifest, soft_model)):
        pp, path = _predictor(man, mp)
        info["models"][arm] = {"experiment_id": man["experiment_id"], "model_sha256": man["model_sha256"], "path": path}
        for score in ("ap", "brier"):
            raw, summ = px.grouped_importance(pp, ex, FEATURES, y, idx, meta, score=score)
            raw["arm"] = arm
            summ["arm"] = arm
            summ["metric"] = score
            raws.append(raw)
            summs[(arm, score)] = summ
    comp = [{"metric": s, **px.rank_compare(summs[("hard", s)], summs[("soft", s)])} for s in ("ap", "brier")]
    return pd.concat(raws), pd.concat(summs.values()), pd.DataFrame(comp), info


def main(argv=None):
    ap = argparse.ArgumentParser(description="E4 HARD/SOFT permutation importance")
    ap.add_argument("hard_manifest")
    ap.add_argument("soft_manifest")
    ap.add_argument("--dest", required=True)
    ap.add_argument("--hard-model")
    ap.add_argument("--soft-model")
    ap.add_argument("--data", default=TABLE)
    a = ap.parse_args(argv)
    hm = json.load(open(a.hard_manifest, encoding="utf-8"))
    sm = json.load(open(a.soft_manifest, encoding="utf-8"))
    raw, summ, comp, info = run_pair(hm, sm, a.hard_model, a.soft_model, a.data)
    os.makedirs(a.dest, exist_ok=True)
    raw.to_csv(os.path.join(a.dest, "e4_perm_raw.csv"), index=False)
    summ.to_csv(os.path.join(a.dest, "e4_perm_summary.csv"), index=False)
    comp.to_csv(os.path.join(a.dest, "e4_perm_rank_compare.csv"), index=False)
    with open(os.path.join(a.dest, "e4_xai_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)
    print(json.dumps({"n": info["n_rows"], "rank_compare": comp.to_dict("records")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
