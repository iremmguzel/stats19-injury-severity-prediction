"""Within-family selection of the logistic regression candidate by the simplicity rule.

Inputs are the output folder of an LR run (`src.analysis.run_logistic_regression`: run log, manifests, predictions)
and a collision-cluster bootstrap file of the evaluation set (2024 validation rows of the `concordant_ibrs` cohort;
in production mode B = 1000 and seed 20261128). The rule itself is the shared
`src.evaluation.bootstrap.select_by_simplicity`; this module only checks its inputs and writes the result.

Input checks:
  - the run summary lists nothing that needs attention, and exactly one run is reported per candidate;
  - the manifest of each reported run belongs to that run (experiment_id and candidate);
  - predictions are read only from `<output_dir>/preds/<experiment_id>.csv`, never from the manifest's
    `preds_path`, so a moved or copied output folder is always read from its own files; the file's SHA-256
    must equal the manifest's `preds_sha256`;
  - every row of the prediction file, before any filtering, carries the reported experiment_id (for a
    technical fallback run, `<experiment_id>__fallback_lbfgs`), so a file cannot stand in for another run
    even when its hash was recorded for that run;
  - the evaluation rows (validation split, evaluation cohort) are not empty and are the same rows with the
    same reference labels for every candidate, and every predicted probability is finite;
  - in production mode the bootstrap file must match the evaluation collisions and use the fixed B and seed.
Rows of other splits are checked only for their experiment_id; their labels and probabilities are not used.

Usage: python -m src.analysis.select_logistic_regression_candidate <output_dir> <bootstrap_file> [--dest DIR]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

from ..config import EVAL_COHORT
from ..evaluation import bootstrap as bt
from ..models import lr
from ..runner import sha256_file
from .run_logistic_regression import summarize

SPLIT = "val"
SELECTION_JSON = "lr_selection.json"
SELECTION_MD = "lr_selection.md"
RULE = ("simplicity rule: the simplest candidate whose AP is not clearly lower than the highest AP "
        "(paired collision-cluster bootstrap; a candidate is kept when the 95% percentile interval of "
        "AP(highest) - AP(candidate) contains 0); a practical preference rule, not a test of equivalence")
PRED_COLUMNS = ["experiment_id", "row_id", "collision_index", "split", "cohort", "y_ref", "p_ksi"]


def _read_preds(out_dir, eid, expected_sha256):
    """Read the prediction file of one reported run from the output folder and check its identity."""
    rel = f"preds/{eid}.csv"
    path = os.path.join(out_dir, "preds", f"{eid}.csv")
    if not os.path.isfile(path):
        raise ValueError(f"{eid}: prediction file not found: {rel} (predictions are read only from the output "
                         f"folder, not from the manifest's preds_path)")
    if expected_sha256 != sha256_file(path):
        raise ValueError(f"{eid}: prediction file {rel} does not match the manifest's preds_sha256")
    try:
        d = pd.read_csv(path, usecols=lambda c: c in PRED_COLUMNS,
                        dtype={"experiment_id": str, "row_id": str, "collision_index": str})
    except pd.errors.EmptyDataError:
        raise ValueError(f"{eid}: prediction file {rel} is empty") from None
    missing = [c for c in PRED_COLUMNS if c not in d.columns]
    if missing:
        raise ValueError(f"{eid}: prediction file {rel} lacks the columns {missing}")
    if d.empty:
        raise ValueError(f"{eid}: prediction file {rel} has no rows")
    # Check the run identity on every row before the split/cohort filter, so that rows outside the
    # evaluation set cannot hide a file that belongs to another run.
    if d["experiment_id"].isna().any():
        raise ValueError(f"{eid}: prediction file {rel} has rows without an experiment_id")
    found = sorted(d["experiment_id"].unique())
    if len(found) > 1:
        raise ValueError(f"{eid}: prediction file {rel} mixes experiment_id values {found}")
    if found[0] != eid:
        raise ValueError(f"{eid}: prediction file {rel} has experiment_id '{found[0]}', expected '{eid}'")
    return d.drop(columns="experiment_id"), rel


def load_val_preds(out_dir):
    """Validation predictions of the reported runs on the evaluation cohort.

    Returns (y, collision_index, {candidate_id: p}, sources), where sources records the experiment id,
    role, prediction file, prediction hash and model hash behind each candidate.
    """
    df, _, checks = summarize(out_dir)
    if checks["attention"]:
        raise ValueError(f"the run summary needs attention: {checks['attention']}")
    rep = df[df["reported"]]
    ids = [c["id"] for c in lr.CANDIDATES]
    if sorted(rep["candidate_id"]) != sorted(ids):
        raise ValueError(f"reported candidates {sorted(rep['candidate_id'])}, expected {sorted(ids)}")
    preds, base, sources = {}, None, {}
    for _, r in rep.iterrows():
        m = json.load(open(os.path.join(out_dir, "manifests", f"{r.experiment_id}.json"), encoding="utf-8"))
        if m.get("experiment_id") != r.experiment_id or (m.get("candidate") or {}).get("id") != r.candidate_id:
            raise ValueError(f"{r.experiment_id}: manifest does not belong to candidate {r.candidate_id}")
        d, rel = _read_preds(out_dir, r.experiment_id, m.get("preds_sha256"))
        d = d[(d.split == SPLIT) & (d.cohort == EVAL_COHORT)].sort_values("row_id").reset_index(drop=True)
        if d.empty:
            raise ValueError(f"{r.experiment_id}: no evaluation rows ({SPLIT} split, {EVAL_COHORT} cohort) in {rel}")
        if base is None:
            base = d[["row_id", "collision_index", "y_ref"]]
        elif not d[["row_id", "collision_index", "y_ref"]].equals(base):
            raise ValueError(f"{r.experiment_id}: evaluation rows or labels differ from the other candidates")
        if not np.isfinite(d.p_ksi).all():
            raise ValueError(f"{r.experiment_id}: non-finite probability")
        preds[r.candidate_id] = d.p_ksi.to_numpy(float)
        sources[r.candidate_id] = {"experiment_id": r.experiment_id, "role": r.role, "preds_file": rel,
                                   "preds_sha256": m["preds_sha256"], "model_sha256": m.get("model_sha256")}
    return base.y_ref.to_numpy(float), base.collision_index.to_numpy(), preds, sources


def select(out_dir, boot_path, production=True):
    y, coll, preds, sources = load_val_preds(out_dir)
    bs = bt.load_bootstrap(boot_path, coll, production=production)
    cands = [{k: c[k] for k in ("id", "simplicity_rank", "order")} for c in lr.CANDIDATES]
    r = bt.select_by_simplicity(y, preds, cands, bs)
    return {"family": "lr", "rule": RULE,
            "evaluation": {"split": SPLIT, "cohort": EVAL_COHORT, "n": int(len(y)), "pos_rate": float(y.mean()),
                           "n_collisions": int(bs["k"])},
            "bootstrap": {"file": str(boot_path), "file_sha256": sha256_file(boot_path), "B": bs["B"], "seed": bs["seed"],
                          "clusters_sha256": bs["clusters_sha256"], "production_mode": production},
            "best_ap": r["best_ap"], "selected": r["selected"], "table": r["table"], "sources": sources}


def write(res, dest):
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, SELECTION_JSON), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    ev, b = res["evaluation"], res["bootstrap"]
    lines = ["# Logistic regression: within-family selection by the simplicity rule", "",
             f"Evaluation: {ev['split']} / {ev['cohort']}, n = {ev['n']}, KSI rate {ev['pos_rate']:.4f}, "
             f"collisions {ev['n_collisions']}",
             f"Bootstrap: collision clusters, B = {b['B']}, seed {b['seed']}, production mode {b['production_mode']}", "",
             "delta = AP(highest AP) - AP(candidate); a candidate whose 95% percentile interval contains 0 is in the "
             "set S. The simplest candidate in S is selected.", "",
             "| Candidate | Simplicity rank | AP | delta | 95% lower | 95% upper | In S |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for t in sorted(res["table"], key=lambda t: t["simplicity_rank"]):
        lines.append(f"| {t['id']} | {t['simplicity_rank']} | {t['ap']:.4f} | {t['delta']:.4f} | {t['lo']:.4f} | "
                     f"{t['hi']:.4f} | {'yes' if t['in_S'] else 'no'} |")
    lines += ["", f"Highest AP: **{res['best_ap']}**; selected by the simplicity rule: **{res['selected']}**"]
    with open(os.path.join(dest, SELECTION_MD), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Select the logistic regression candidate by the simplicity rule.")
    parser.add_argument("output_dir", help="output folder of the LR run (run log, manifests, preds/)")
    parser.add_argument("bootstrap_file", help="collision-cluster bootstrap file of the evaluation set (.npz)")
    parser.add_argument("--dest", help=f"folder for {SELECTION_JSON} and {SELECTION_MD} (default: output_dir)")
    args = parser.parse_args(argv)
    res = select(args.output_dir, args.bootstrap_file)
    write(res, args.dest or args.output_dir)
    print(json.dumps({k: res[k] for k in ("best_ap", "selected")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
