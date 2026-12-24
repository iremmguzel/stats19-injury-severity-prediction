"""E4 run: every HARD/SOFT evaluation cell of the label experiment with one command, from recorded predictions.

No model is trained. For each (arm pair x cell) `analysis.analyze_label_sensitivity` is called and its outputs are
written with `write_outputs` and `plot_reliability`; then the summary tables, the summary plot, the run manifest and the
acceptance block are produced.

Arm pairs (plan field `pairs`):
  - `main`         : HARD (the reused missing-data experiment run) and SOFT (training on the DfT adjustment
                     probability). Required for a run.
  - `met_excluded` : HARD and SOFT trained without the Metropolitan Police training rows. Optional for a run, required
                     for acceptance. Only the training rows exclude Met: the evaluation population is the full
                     concordant_ibrs set, with the same bootstrap files as the main pair. The rows are selected by
                     canonical membership and checked against the canonical set; `load_bootstrap` checks the collision
                     set (independent of the file's row order).
Cells (plan field `cells`; default DEFAULT_CELLS, never 2026). Secondary-population cells (ibrs_flag, all) are run and
reported in full (both arms' metrics and the differences) but are descriptive: they are not used for any selection
and are not interpreted for or against SOFT.
test_2026 is refused here; the acceptance check never opens the 2026 data either.

Acceptance criteria have three states: passed, failed (checked and failed) and missing_evidence (the evidence needed for
the check is missing). Reporting scope: the main pair needs the three main-population cells and the four secondary
cells (REQUIRED_MAIN, REQUIRED_SECONDARY), the Met-excluded pair the three main-population cells; cells may be listed in
any order. Training fingerprints: when the plan gives `hard_manifest` / `soft_manifest`, the runner manifests'
`train_fingerprint` fields are compared (FP_EQUAL / FP_EXPECTED / FP_FIXED / FP_OTHER). A manifest without
`preds_sha256` cannot be tied to its prediction file, so the result is missing_evidence. Across the two pairs
(`check_pair_roles`) the four arms must be four different runs and the Met-excluded runs must show a different, smaller
training row set from a different data table than the main runs (fields 1_n_fit_rows, 5_pre_fit_rows_sha256,
9_data_sha256). The fingerprints cannot show which rows were removed. The Met table manifest written by
`exclude_metropolitan_police_from_training` (not read here) supports file and count consistency: source and output
SHA-256, training rows before, removed and after. It does not by itself prove that the removed rows are exactly the
Metropolitan Police training rows; that needs a row-level comparison with the source table.

Bootstrap: for each cell `<bootstrap_dir>/boot_<eval_tag>.npz` (+ `.json`), B = 1000, seed = 20261128. If a file is
missing the run stops; `--make-bootstrap` generates the missing files with the shared API (`make_cluster_bootstrap`)
from the evaluation rows of the main HARD file and never overwrites an existing file. Before any calibration or metric,
every file is checked against the evaluation rows of every pair that uses it, one file in memory at a time
(`verify_bootstraps`); the analysis repeats the check in every cell. Integrity means the counts equal the counts
regenerated from the declared B and seed (`check_bootstrap`), whoever produced the file.

Incomplete runs: outputs are written to `<out_dir>.tmp` and moved to `<out_dir>` only when every cell and check
passed; the manifest then has `status: completed`. On an error the temporary folder becomes
`<out_dir>.incomplete-<time>` with `RUN_STATUS.json` (`status: failed`). `--overwrite` does not delete an earlier
result; it is moved to `<out_dir>.previous-<time>`.

Usage (from the project root):
    python -m src.label_sensitivity.run configs/run_plans/label_sensitivity_plan.json [--make-bootstrap] [--overwrite]
    python -m src.label_sensitivity.run configs/run_plans/label_sensitivity_plan.json --acceptance-check
`--acceptance-check`: every criterion that needs no result must be passed before the run, otherwise nothing is
computed. The technical criteria are added after the run; the exit code is 1 if the run is not accepted. This flag is
not the final-test mode. `--synthetic` is for tests only (outputs marked SYNTHETIC, acceptance failed).
"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import textwrap
import traceback

import numpy as np
import pandas as pd

from ..config import EVAL_COHORT, EVAL_SEED, N_BOOT, SPLIT_TEST
from ..evaluation.bootstrap import make_cluster_bootstrap, save_bootstrap
from . import analysis as e4

PAIRS = ("main", "met_excluded")
PAIR_NOTE = {
    "main": "Main E4 pair: HARD = the selected missing-data experiment run (E2_hgb_S2, reused), SOFT = training on the "
            "DfT severity adjustment probability",
    "met_excluded": "Met-excluded sensitivity: both arms trained without Metropolitan Police training rows; evaluation "
                    "population all concordant_ibrs rows",
}
DEFAULT_CELLS = [
    {"split": "val"},
    {"split": "seen_2025"},
    {"split": "seen_2025", "h1": True},
    {"split": "val", "population": "ibrs_flag"},
    {"split": "val", "population": "all"},
    {"split": "seen_2025", "population": "ibrs_flag"},
    {"split": "seen_2025", "population": "all"},
]
REQUIRED_MAIN = ("val", "seen_2025", "seen_2025_h1")      # main-population cells (both pairs, for acceptance)
REQUIRED_SECONDARY = ("val_ibrs_flag", "val_all", "seen_2025_ibrs_flag", "seen_2025_all")   # main pair only
ARM_ORDER = ("hard", "soft", "hard_platt", "soft_platt", "hard_intercept")
ARM_COLS = ("n", "pos_rate", "mean_pred", "brier", "ap", "roc_auc", "ece", "murphy_rel", "murphy_res",
            "cal_intercept", "cal_slope", "threshold", "precision", "recall", "f1")
COMP_ORDER = ("primary_dbrier_uncal", "support_dbrier_platt", "control_dbrier_intercept", "desc_dap_uncal")
PERIOD_SHORT = {"val": "2024, in-sample, SOFT indirect leakage risk",
                "seen_2025": "2025, seen in the pilot study, SOFT indirect leakage risk"}
SECONDARY_STATUS = "secondary: descriptive (not used for selection; not interpreted for or against SOFT)"

# Training fingerprint of the runner manifest (fields 1-9). In SOFT `1_fit_rows_sha256` is the row list after the
# two-row expansion, so it never equals HARD; the ORIGINAL training rows of the two arms are compared with
# `5_pre_fit_rows_sha256`. In HARD the fit rows are the original rows themselves (no filter or balancing):
# `1_fit_rows_sha256 == 5_pre_fit_rows_sha256`.
FP_EQUAL = ("3_features", "4_preprocessor", "5_pre_fit_rows_sha256", "5_pre_fit_matrix_sha256", "6_model_class",
            "6_model_params", "7_seeds", "8_early_stopping", "8_sampling", "9_data_sha256", "9_versions")
FP_EXPECTED = {"hard": {"2_target": "y_raw", "2_weight_scheme": "none"},
               "soft": {"2_target": "y_soft", "2_weight_scheme": "two_row_soft"}}
FP_FIXED = {"8_early_stopping": False, "8_sampling": "natural"}
FP_OTHER = ("1_fit_rows_sha256", "1_n_fit_rows", "fingerprint_sha256")


def fingerprint_digest(fp):
    """The runner's digest rule: SHA-256 of the sorted JSON of the dictionary without the digest field."""
    body = {k: v for k, v in fp.items() if k != "fingerprint_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


S_OK, S_FAIL, S_NOEV = "passed", "failed", "missing_evidence"


class LabelExperimentValidationError(RuntimeError):
    """The E4 acceptance check failed before the run; nothing was computed."""


# --- plan --------------------------------------------------------------------------------------------------------------

def _norm_cell(c):
    c = {"split": c["split"], "population": c.get("population", EVAL_COHORT), "h1": bool(c.get("h1", False))}
    if c["split"] == SPLIT_TEST:
        raise e4.LockError("a test_2026 cell is not run by this script; 2026 is evaluated separately with the final-test "
                           "lock")
    if c["split"] not in ("val", "seen_2025"):
        raise ValueError(f"E4 cell split must be val or seen_2025: {c}")
    if c["population"] not in e4.POPULATIONS:
        raise ValueError(f"unknown population in an E4 cell: {c} (allowed: {e4.POPULATIONS})")
    if c["h1"] and c["split"] != "seen_2025":
        raise ValueError(f"the H1 subset is only for seen_2025: {c}")
    return c


def eval_tag(cell):
    return cell["split"] + ("_h1" if cell["h1"] else "") + ("" if cell["population"] == EVAL_COHORT else f"_{cell['population']}")


def is_secondary(cell):
    return cell["population"] != EVAL_COHORT


def load_plan(path):
    """Read and validate the plan file. Relative paths are relative to the project root (working directory)."""
    with open(path, encoding="utf-8") as f:
        plan = json.load(f)
    if plan.get("status") == "template":
        raise ValueError("the plan file is a template; fill in the prediction paths and remove the `status` field")
    pairs = plan.get("pairs") or {}
    if "main" not in pairs:
        raise ValueError("the plan requires `pairs.main` (main HARD/SOFT pair)")
    unknown = set(pairs) - set(PAIRS)
    if unknown:
        raise ValueError(f"unknown arm pair: {unknown} (allowed: {PAIRS})")
    for name, p in pairs.items():
        for k in ("hard_dev", "soft_dev"):
            if not p.get(k):
                raise ValueError(f"pairs.{name}.{k} missing")
        if any(k in p for k in ("hard_eval", "soft_eval", "hard_final", "soft_final")):
            raise e4.LockError(f"pairs.{name}: separate evaluation files are only for 2026 and are used with the "
                               "final-test lock")
    cells = [_norm_cell(c) for c in plan.get("cells", DEFAULT_CELLS)]
    tags = [eval_tag(c) for c in cells]
    if len(set(tags)) != len(tags):
        raise ValueError("repeated cell in the plan")
    met_cells = plan.get("met_excluded_cells")
    met_cells = [c for c in cells if not is_secondary(c)] if met_cells is None else [_norm_cell(c) for c in met_cells]
    met_tags = [eval_tag(c) for c in met_cells]
    if len(set(met_tags)) != len(met_tags):
        raise ValueError("repeated cell in met_excluded_cells")
    if any(is_secondary(c) for c in met_cells):
        raise ValueError("met_excluded_cells may only contain concordant_ibrs cells: the Met-excluded pair is evaluated "
                         "on the main population only")
    for k in ("out_dir", "bootstrap_dir"):
        if not plan.get(k):
            raise ValueError(f"the plan requires `{k}`")
    out, bdir = os.path.abspath(plan["out_dir"]), os.path.abspath(plan["bootstrap_dir"])
    if bdir == out or bdir.startswith(out + os.sep):
        raise ValueError("bootstrap_dir cannot be inside out_dir (the output folder is moved at the end of the run)")
    return {"label": plan.get("label", "E4"), "canonical": plan.get("canonical"), "out_dir": plan["out_dir"],
            "bootstrap_dir": plan["bootstrap_dir"], "pairs": pairs, "cells": cells,
            "cells_by_pair": {"main": cells, "met_excluded": met_cells}}


def bootstrap_path(plan, cell):
    return os.path.join(plan["bootstrap_dir"], f"boot_{eval_tag(cell)}.npz")


# --- training fingerprints ---------------------------------------------------------------------------------------------

def _crit(status, detail):
    return {"status": status, "detail": detail}


def check_fingerprints(pair_name, pair, role):
    """Compare the training fingerprints of the two arms. role 'reuse' (main pair: the HARD run is reused) or 'met'
    (two separate Met-excluded fits). Missing evidence is kept apart from a failed check."""
    paths = {"hard": pair.get("hard_manifest"), "soft": pair.get("soft_manifest")}
    if not all(paths.values()):
        return _crit(S_NOEV, f"{pair_name}: hard_manifest/soft_manifest missing from the plan (runner manifests)")
    absent = [v for v in paths.values() if not os.path.exists(v)]
    if absent:
        return _crit(S_NOEV, f"{pair_name}: manifest file not found: {absent}")
    man = {k: json.load(open(v, encoding="utf-8")) for k, v in paths.items()}
    preds = {"hard": pair["hard_dev"], "soft": pair["soft_dev"]}
    fails, gaps = [], []
    for arm in ("hard", "soft"):
        m = man[arm]
        try:
            eid = e4.read_preds(preds[arm])["experiment_id"].iat[0]
        except ValueError as exc:
            fails.append(f"{arm}: prediction file rejected ({exc})")
            continue
        if m.get("experiment_id") != eid:
            fails.append(f"{arm}: manifest experiment_id {m.get('experiment_id')} != predictions {eid}")
        if not m.get("preds_sha256"):
            gaps.append(f"{arm}: preds_sha256")
        elif m["preds_sha256"] != e4._sha256(preds[arm]):
            fails.append(f"{arm}: prediction file SHA-256 differs from the manifest")
        fp = m.get("train_fingerprint")
        if not isinstance(fp, dict):
            gaps.append(f"{arm}: train_fingerprint")
            continue
        need = list(FP_EQUAL) + list(FP_EXPECTED[arm]) + list(FP_OTHER)
        gaps += [f"{arm}: train_fingerprint.{k}" for k in need if k not in fp]
        if "fingerprint_sha256" in fp and fp["fingerprint_sha256"] != fingerprint_digest(fp):
            fails.append(f"{arm}: fingerprint_sha256 does not match the content (manifest changed)")
        for k, v in {**FP_EXPECTED[arm], **FP_FIXED}.items():
            if k in fp and fp[k] != v:
                fails.append(f"{arm}: {k} = {fp[k]!r}, expected {v!r}")
        if (arm == "hard" and "1_fit_rows_sha256" in fp and "5_pre_fit_rows_sha256" in fp
                and fp["1_fit_rows_sha256"] != fp["5_pre_fit_rows_sha256"]):
            fails.append("hard: 1_fit_rows_sha256 != 5_pre_fit_rows_sha256 (fit rows filtered or balanced)")
    fh, fs = man["hard"].get("train_fingerprint"), man["soft"].get("train_fingerprint")
    if isinstance(fh, dict) and isinstance(fs, dict):
        fails += [f"{k} differs between the arms" for k in FP_EQUAL if k in fh and k in fs and fh[k] != fs[k]]
    what = "HARD reuse (the selected E2 run is the E4 HARD arm)" if role == "reuse" else "Met pair: only the target differs"
    if fails:
        return _crit(S_FAIL, f"{pair_name} {what}: " + "; ".join(fails))
    if gaps:
        return _crit(S_NOEV, f"{pair_name} {what}: missing field: " + ", ".join(gaps))
    return _crit(S_OK, f"{pair_name} {what}: all train_fingerprint fields match")


ARM_SLOTS = tuple((pair, arm) for pair in PAIRS for arm in ("hard", "soft"))
PAIR_FIELDS = ("1_n_fit_rows", "5_pre_fit_rows_sha256", "9_data_sha256", "fingerprint_sha256")


def check_pair_roles(plan):
    """Main and Met-excluded pairs: four different runs in their registered roles.

    Content, not paths or names, is compared: the four prediction files, the four manifests, their experiment ids and
    fingerprint digests must all differ. The Met-excluded runs must have been trained on a different, smaller row set
    from a different data table (HARD 1_n_fit_rows, which equals the original training rows in HARD;
    5_pre_fit_rows_sha256; 9_data_sha256). A copied pair, an arm reused in another slot and swapped pairs fail. The
    fingerprints cannot show that exactly the Metropolitan Police rows were removed."""
    pairs = plan["pairs"]
    slots = [f"{p}/{a}" for p, a in ARM_SLOTS]
    paths = {f"{p}/{a}": pairs[p].get(f"{a}_manifest") for p, a in ARM_SLOTS}
    if not all(v and os.path.exists(v) for v in paths.values()):
        return _crit(S_NOEV, "runner manifests of all four arms are needed: "
                             + ", ".join(s for s in slots if not (paths[s] and os.path.exists(paths[s]))))
    preds_sha = {f"{p}/{a}": e4._sha256(pairs[p][f"{a}_dev"]) for p, a in ARM_SLOTS}
    man_sha = {s: e4._sha256(paths[s]) for s in slots}
    man = {s: json.load(open(paths[s], encoding="utf-8")) for s in slots}
    fp = {s: man[s].get("train_fingerprint") if isinstance(man[s].get("train_fingerprint"), dict) else {} for s in slots}
    fails = []
    for what, vals in (("prediction file content", preds_sha), ("manifest content", man_sha),
                       ("experiment_id", {s: man[s].get("experiment_id") for s in slots}),
                       ("fingerprint_sha256", {s: fp[s].get("fingerprint_sha256") for s in slots})):
        seen = {}
        for s in slots:
            if vals[s] is not None:
                seen.setdefault(vals[s], []).append(s)
        fails += [f"same {what} in {' and '.join(v)}" for v in seen.values() if len(v) > 1]
    gaps = [f"{s}: train_fingerprint.{k}" for s in slots for k in PAIR_FIELDS if k not in fp[s]]
    mh, xh = fp["main/hard"], fp["met_excluded/hard"]
    for k in ("5_pre_fit_rows_sha256", "9_data_sha256"):
        if k in mh and k in xh and mh[k] == xh[k]:
            fails.append(f"{k} is the same in the main and the Met-excluded pair (Met rows not removed)")
    if "1_n_fit_rows" in mh and "1_n_fit_rows" in xh and not xh["1_n_fit_rows"] < mh["1_n_fit_rows"]:
        fails.append(f"Met-excluded HARD has {xh['1_n_fit_rows']} training rows, main HARD {mh['1_n_fit_rows']}: the "
                     "Met-excluded run must have fewer (pairs swapped or Met rows not removed)")
    if fails:
        return _crit(S_FAIL, "pair roles: " + "; ".join(fails))
    if gaps:
        return _crit(S_NOEV, "pair roles: missing field: " + ", ".join(gaps))
    return _crit(S_OK, "four different runs; the Met-excluded runs use a different, smaller training row set from a "
                       "different data table (which rows were removed is not shown by the fingerprints)")


# --- acceptance criteria -----------------------------------------------------------------------------------------------

def precheck(plan, synthetic):
    """Acceptance criteria that need no result. No prediction value is used for a metric."""
    k = {}
    k["not_synthetic"] = _crit(S_FAIL if synthetic else S_OK,
                               "synthetic mode cannot be accepted" if synthetic else "production mode")
    main_tags = {eval_tag(c) for c in plan["cells_by_pair"]["main"]}
    miss = [t for t in REQUIRED_MAIN if t not in main_tags]
    k["main_cells"] = _crit(S_NOEV if miss else S_OK, f"missing main cell: {miss}" if miss else "val, seen_2025, seen_2025_h1")
    miss = [t for t in REQUIRED_SECONDARY if t not in main_tags]
    extra = sorted(main_tags - set(REQUIRED_MAIN) - set(REQUIRED_SECONDARY))
    k["secondary_cells"] = (_crit(S_FAIL, f"cells outside the registered reporting scope: {extra}") if extra else
                            _crit(S_NOEV, f"missing secondary cell of the main pair: {miss}") if miss else
                            _crit(S_OK, ", ".join(REQUIRED_SECONDARY) + " (descriptive)"))
    if "met_excluded" not in plan["pairs"]:
        k["met_excluded_pair"] = _crit(S_NOEV, "Met-excluded pair missing from the plan (required sensitivity analysis)")
    else:
        mt = {eval_tag(c) for c in plan["cells_by_pair"]["met_excluded"]}
        mm = [t for t in REQUIRED_MAIN if t not in mt]
        k["met_excluded_pair"] = _crit(S_NOEV if mm else S_OK,
                                       f"Met pair is missing cells: {mm}" if mm else "3 concordant_ibrs cells")
    k["fingerprints_main"] = check_fingerprints("main", plan["pairs"]["main"], "reuse")
    if "met_excluded" in plan["pairs"]:
        k["fingerprints_met_excluded"] = check_fingerprints("met_excluded", plan["pairs"]["met_excluded"], "met")
        k["pair_roles"] = check_pair_roles(plan)
    return k


def overall(criteria):
    bad = {n: c for n, c in criteria.items() if c["status"] != S_OK}
    return {"result": "ACCEPTED" if not bad else "NOT ACCEPTED",
            "blocking": {n: c["status"] for n, c in bad.items()}}


def bootstrap_criterion(boot_status, cells_done):
    """Shared bootstrap files: in every cell the counts must equal the counts regenerated from the declared B and seed
    (check_bootstrap), whoever produced the file."""
    made = [t for t, v in boot_status.items() if v != "existing"]
    ok = bool(cells_done) and all(c["bootstrap_check"]["regenerated_equal"] for c in cells_done)
    detail = ("counts regenerated from the declared B and seed and equal in every cell" if ok
              else "counts not verified by regeneration in every cell")
    if made:
        detail += f"; generated in this run with the shared API: {made}"
    return _crit(S_OK if ok else S_FAIL, detail)


# --- bootstrap -----------------------------------------------------------------------------------------------------------

def ensure_bootstraps(plan, cells_by_pair, make=False):
    """Shared bootstrap file of every cell. If missing: make=False stops; make=True generates it with the shared API.
    Row order: the main HARD prediction file (`analysis.select_rows`, canonical membership)."""
    cells = {eval_tag(c): c for cs in cells_by_pair.values() for c in cs}
    missing = [t for t, c in cells.items() if not os.path.exists(bootstrap_path(plan, c))]
    status = {t: "existing" for t in cells if t not in missing}
    if missing and not make:
        raise FileNotFoundError("shared bootstrap file missing: " + ", ".join(missing) +
                                " (--make-bootstrap generates it with the shared API)")
    if missing:
        os.makedirs(plan["bootstrap_dir"], exist_ok=True)
        canon = e4.load_canonical(plan["canonical"]) if plan["canonical"] is not None else None
        hard = e4.read_preds(plan["pairs"]["main"]["hard_dev"])
        for t in missing:
            c = cells[t]
            rows = e4.select_rows(hard, canon, c["split"], c["population"], c["h1"])
            if len(rows) == 0:
                raise ValueError(f"{t}: no evaluation rows for the bootstrap")
            save_bootstrap(make_cluster_bootstrap(rows["collision_index"].to_numpy(), B=N_BOOT, seed=EVAL_SEED),
                           bootstrap_path(plan, c))
            status[t] = f"generated with the shared API (B={N_BOOT}, seed={EVAL_SEED})"
    return status


def verify_bootstraps(plan, cells_by_pair, synthetic=False):
    """Check every bootstrap file against the evaluation rows of every pair that uses it, before any calibration or
    metric. The rows are first checked against the canonical set of the cell, as in the analysis. One file is loaded at
    a time; a file already checked against the same collision set is not loaded again. Raises the error of
    check_canonical / load_bootstrap / check_bootstrap (the analysis repeats these checks in every cell)."""
    if plan["canonical"] is None and not synthetic:
        raise ValueError("the canonical label table (canonical) is required in production mode")
    canon = e4.load_canonical(plan["canonical"]) if plan["canonical"] is not None else None
    checked = set()
    for pair, cells in cells_by_pair.items():
        hard = e4.read_preds(plan["pairs"][pair]["hard_dev"])
        for c in cells:
            if canon is None and (is_secondary(c) or c["h1"]):
                raise ValueError("secondary population and H1 membership come from the canonical table; canonical is "
                                 "required")
            rows = e4.select_rows(hard, canon, c["split"], c["population"], c["h1"])
            if len(rows) == 0:
                raise ValueError(f"{pair}/{eval_tag(c)}: no evaluation rows")
            if canon is not None:
                e4.check_canonical(rows, canon, c["split"], c["population"], c["h1"])
            ids = rows["collision_index"].to_numpy()
            key = (eval_tag(c), hashlib.sha256("\n".join(np.sort(ids.astype(str))).encode()).hexdigest())
            if key in checked:
                continue
            bs = e4.load_bootstrap(bootstrap_path(plan, c), ids, production=not synthetic)
            e4.check_bootstrap(bs, ids, synthetic=synthetic)
            del bs
            checked.add(key)
    return len(checked)


# --- summary tables ------------------------------------------------------------------------------------------------------

def cell_status(pair, cell):
    """Reporting status of a row: main population or descriptive secondary population; Met pair marked."""
    parts = [SECONDARY_STATUS if is_secondary(cell) else "main population"]
    if pair == "met_excluded":
        parts.append("Met excluded from the training rows only")
    return " | ".join(parts)


def arm_rows(summary, pair, cell):
    rows, tag = [], eval_tag(cell)
    for arm in ARM_ORDER:
        a = summary["arms"][arm]
        rows.append({"pair": pair, "cell": tag, "split": summary["eval_split"], "population": summary["population"],
                     "h1": summary["h1"], "arm": arm, **{k: a.get(k) for k in ARM_COLS},
                     "status": cell_status(pair, cell), "period_status": summary["period_status"],
                     "leakage_tag": e4.HARD_LEAKAGE if arm.startswith("hard") else summary["leakage_tag"],
                     "calibration_in_sample": summary["calibration_in_sample"], "synthetic": summary["synthetic"]})
    return rows


def comp_rows(summary, pair, cell):
    rows, tag = [], eval_tag(cell)
    for c in summary["comparisons"]:
        rows.append({"pair": pair, "cell": tag, "split": summary["eval_split"], "population": summary["population"],
                     "h1": summary["h1"], "id": c["id"], "role": c["role"], "metric": c["metric"],
                     "definition": c["definition"], "delta": c["delta"], "lo": c["lo"], "hi": c["hi"],
                     "ci_excludes_zero": c["ci_excludes_zero"], "n_eval": summary["n_eval"],
                     "n_collisions": summary["n_clusters"], "status": cell_status(pair, cell),
                     "period_status": summary["period_status"], "leakage_tag": summary["leakage_tag"],
                     "calibration_in_sample": summary["calibration_in_sample"],
                     "population_note": summary.get("population_note") or "", "h1_note": summary.get("h1_note") or "",
                     "pair_note": PAIR_NOTE[pair], "synthetic": summary["synthetic"]})
    return rows


def calibration_consistency(cal_by_cell):
    """The calibration parameters of an arm must be the same in every cell (fitted only on 2024 val concordant_ibrs)."""
    ref = {}
    for tag, cal in cal_by_cell:
        for key, v in cal.items():
            sig = (v["a"], v["b"], v["n"], v["source_sha256"], v["fit_population"])
            if v["fit_population"] != "val/concordant_ibrs/y_raw":
                raise RuntimeError(f"{key}: calibration population {v['fit_population']} ({tag})")
            if key in ref and ref[key][0] != sig:
                raise RuntimeError(f"{key}: calibration parameters differ between cells ({ref[key][1]} != {tag})")
            ref.setdefault(key, (sig, tag))
    return {k: {"a": s[0], "b": s[1], "n": s[2], "source_sha256": s[3], "fit_population": s[4]} for k, (s, _) in ref.items()}


def forest_footnote(comp_df):
    """Footnote of the summary plot: status of every period shown and the SOFT leakage tag."""
    parts = ["Primary E4 evidence comes only from 2026."]
    for sp in ("val", "seen_2025"):
        if (comp_df["split"] == sp).any():
            parts.append(f"{sp}: {e4.PERIOD_STATUS[sp]}; SOFT arm: {e4.LEAKAGE_TAG[sp]}.")
    if (comp_df["h1"] == True).any():   # noqa: E712
        parts.append(e4.H1_NOTE + ".")
    if comp_df["status"].str.startswith("secondary").any():
        parts.append("Secondary population rows: reference y_raw; descriptive, not interpreted for or against SOFT.")
    foot = " ".join(parts)
    return (e4.SYNTHETIC_NOTE + ". " + foot) if comp_df["synthetic"].any() else foot


def plot_forest(comp_df, path, title):
    """Small multiples of the four comparisons: delta and 95% collision-bootstrap interval per cell; pairs by colour
    and marker."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    style = {"main": ("#257de0", "o", "Main pair"), "met_excluded": ("#f47230", "s", "Met excluded")}
    names = {"primary_dbrier_uncal": "Primary: dBrier, before calibration",
             "support_dbrier_platt": "Supporting: dBrier, Platt in both arms",
             "control_dbrier_intercept": "Control: dBrier, HARD+intercept - SOFT",
             "desc_dap_uncal": "Descriptive: dAP = AP(SOFT) - AP(HARD)"}
    tags = list(dict.fromkeys(comp_df["cell"]))
    pairs = [p for p in PAIRS if p in set(comp_df["pair"])]
    off = {p: (i - (len(pairs) - 1) / 2) * 0.22 for i, p in enumerate(pairs)}
    fig, axes = plt.subplots(2, 2, figsize=(10, 2.2 + 0.42 * len(tags) * 2), sharey=True)
    for ax, cid in zip(axes.ravel(), COMP_ORDER):
        d = comp_df[comp_df["id"] == cid]
        ax.axvline(0, color="#999999", lw=1, zorder=0)
        for p in pairs:
            color, marker, _ = style[p]
            for _, r in d[d["pair"] == p].iterrows():
                y = tags.index(r["cell"]) + off[p]
                ax.plot([r["lo"], r["hi"]], [y, y], color=color, lw=2, solid_capstyle="round")
                ax.plot(r["delta"], y, marker=marker, ms=8, color=color, mec="white", mew=2)
        ax.set_title(names[cid], fontsize=9, loc="left", color="#191919")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))   # readable tick labels
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=8)
    axes[0, 0].set_yticks(range(len(tags)))
    axes[0, 0].set_yticklabels(tags, fontsize=8)
    axes[0, 0].invert_yaxis()
    for ax in axes[1]:
        ax.set_xlabel("delta (positive = in favour of SOFT)", fontsize=8, color="#666666")
    handles = [plt.Line2D([], [], color=style[p][0], marker=style[p][1], ms=8, lw=2, mec="white", label=style[p][2])
               for p in pairs]
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=8, ncol=len(pairs))
    foot = forest_footnote(comp_df)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color="#191919")
    n_lines = len(textwrap.wrap(foot, 160))
    fig.text(0.01, 0.005, textwrap.fill(foot, 160), fontsize=6.5, color="#666666", va="bottom")
    fig.tight_layout(rect=(0, 0.02 + 0.018 * n_lines, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _fmt(v, nd=4):
    return f"{v:+.{nd}f}"


def _md_table(g_iter):
    head = "| Pair | Cell | Period | n | " + " | ".join(
        {"primary_dbrier_uncal": "Primary dBrier", "support_dbrier_platt": "Platt dBrier",
         "control_dbrier_intercept": "Control dBrier", "desc_dap_uncal": "dAP"}[c] for c in COMP_ORDER) + " |"
    lines = [head, "|" + "---|" * (4 + len(COMP_ORDER))]
    for (pair, tag), g in g_iter:
        cells = []
        for cid in COMP_ORDER:
            r = g[g["id"] == cid].iloc[0]
            cells.append(f"{_fmt(r['delta'])} [{_fmt(r['lo'])}, {_fmt(r['hi'])}]")
        lines.append(f"| {pair} | {tag} | {PERIOD_SHORT[g['split'].iat[0]]} | {int(g['n_eval'].iat[0]):,} | " + " | ".join(cells) + " |")
    return lines


def write_markdown(comp_df, plan, path, synthetic, acceptance):
    lines = [f"# {plan['label']} summary", ""]
    if synthetic:
        lines += [f"**{e4.SYNTHETIC_NOTE}.**", ""]
    lines += [f"**E4 acceptance: {acceptance['result']}**"
              + (f" - blocking: {acceptance['blocking']}" if acceptance["blocking"] else ""), "",
              "Sign: positive delta = in favour of SOFT. Interval: paired collision-cluster bootstrap, 95% percentile.",
              "Primary E4 evidence comes only from 2026; the periods in this table are descriptive.", ""]
    main = comp_df[~comp_df["status"].str.startswith("secondary")]
    sec = comp_df[comp_df["status"].str.startswith("secondary")]
    lines += ["## Main population (concordant_ibrs)", ""] + _md_table(main.groupby(["pair", "cell"], sort=False)) + [""]
    if len(sec):
        lines += ["## Secondary populations - " + sec["status"].iat[0], ""]
        lines += _md_table(sec.groupby(["pair", "cell"], sort=False)) + [""]
    lines += ["## Notes", ""]
    notes = list(dict.fromkeys(list(comp_df["period_status"]) + ["SOFT arm: " + s for s in comp_df["leakage_tag"]]
                               + [s for s in comp_df["population_note"] if s] + [s for s in comp_df["h1_note"] if s]
                               + list(comp_df["pair_note"])))
    lines += [f"- {n}" for n in notes]
    lines += [""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


# --- run -------------------------------------------------------------------------------------------------------------------

def _stamp():
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")


def run_plan(plan, make_bootstrap=False, overwrite=False, synthetic=False, acceptance=False):
    """Run every cell. acceptance=True (--acceptance-check): if the pre-run criteria do not pass, nothing is computed and
    LabelExperimentValidationError is raised. Every bootstrap file is verified before the first calibration or metric
    (all modes). If a cell or check fails the run is marked incomplete and never becomes the result folder."""
    if acceptance and synthetic:
        raise ValueError("the E4 acceptance check cannot be run in synthetic mode")
    pre = precheck(plan, synthetic)
    if acceptance and overall(pre)["blocking"]:
        raise LabelExperimentValidationError("E4 acceptance check failed before the run (nothing was computed): "
                                             + json.dumps({n: c for n, c in pre.items() if c["status"] != S_OK},
                                                          ensure_ascii=False))
    out = plan["out_dir"].rstrip("/\\")
    if os.path.isdir(out) and os.listdir(out) and not overwrite:
        raise FileExistsError(f"output folder is not empty: {out} (use --overwrite; the earlier result is moved, not "
                              "deleted)")
    run_cells = {pair: plan["cells_by_pair"][pair] for pair in plan["pairs"]}
    boot_status = ensure_bootstraps(plan, run_cells, make=make_bootstrap)
    verify_bootstraps(plan, run_cells, synthetic)              # before any calibration, metric or output
    tmp = out + ".tmp"
    if os.path.exists(tmp):
        os.replace(tmp, f"{out}.incomplete-{_stamp()}-earlier")
    os.makedirs(tmp)
    try:
        manifest = _run_cells(plan, tmp, run_cells, pre, boot_status, synthetic)
    except BaseException as exc:
        with open(os.path.join(tmp, "RUN_STATUS.json"), "w", encoding="utf-8") as f:
            json.dump({"status": "failed", "error": repr(exc), "traceback": traceback.format_exc(),
                       "time": datetime.datetime.now().isoformat(timespec="seconds")}, f, indent=1, ensure_ascii=False)
        os.replace(tmp, f"{out}.incomplete-{_stamp()}")
        raise
    if os.path.exists(out):
        os.replace(out, f"{out}.previous-{_stamp()}")
    os.replace(tmp, out)
    return manifest


def _run_cells(plan, out, run_cells, pre, boot_status, synthetic):
    arms, comps, cells_done, cal_by_cell = [], [], [], []
    for pair, p in plan["pairs"].items():
        pair_dir = os.path.join(out, pair)
        os.makedirs(os.path.join(pair_dir, "plots"), exist_ok=True)
        for c in run_cells[pair]:
            tag = eval_tag(c)
            s, cal = e4.analyze_label_sensitivity(p["hard_dev"], p["soft_dev"], bootstrap_path(plan, c), c["split"],
                                                  label=f"{plan['label']}_{pair}", canonical=plan["canonical"],
                                                  synthetic=synthetic, population=c["population"], h1=c["h1"])
            s["notes"].append(PAIR_NOTE[pair])
            s["status"] = cell_status(pair, c)
            stem = e4.write_outputs(s, cal, pair_dir)
            e4.plot_reliability(s, os.path.join(pair_dir, "plots", f"{stem}_reliability.png"))
            arms += arm_rows(s, pair, c)
            comps += comp_rows(s, pair, c)
            cal_by_cell.append((f"{pair}/{tag}", {f"{s['experiment_ids']['hard' if k.startswith('hard') else 'soft']}/{k}": v
                                                  for k, v in s["calibration"].items()}))
            cells_done.append({"pair": pair, "cell": tag, "stem": stem, "n_eval": s["n_eval"], "status": s["status"],
                               "experiment_ids": s["experiment_ids"], "bootstrap": s["bootstrap"],
                               "bootstrap_check": s["bootstrap_check"], "inputs": s["inputs"],
                               "canonical_check": s["canonical_check"]})
    cal = calibration_consistency(cal_by_cell)
    criteria = dict(pre)
    criteria["bootstrap"] = bootstrap_criterion(boot_status, cells_done)
    criteria["technical"] = _crit(S_OK, f"{len(cells_done)} cells completed; bootstrap counts equal after "
                                        "regeneration; calibration parameters constant across cells")
    acceptance = {**overall(criteria), "criteria": criteria}
    comp_df, arm_df = pd.DataFrame(comps), pd.DataFrame(arms)
    lab = plan["label"]
    comp_df.to_csv(os.path.join(out, f"{lab}_summary_comparisons.csv"), index=False)
    arm_df.to_csv(os.path.join(out, f"{lab}_summary_arms.csv"), index=False)
    write_markdown(comp_df, plan, os.path.join(out, f"{lab}_summary.md"), synthetic, acceptance)
    plot_forest(comp_df, os.path.join(out, f"{lab}_summary_comparisons.png"), f"{lab}: HARD-SOFT differences (cell x pair)")
    manifest = {"label": lab, "status": "completed", "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                "synthetic": bool(synthetic), "canonical": plan["canonical"],
                "canonical_sha256": e4._sha256(plan["canonical"]) if isinstance(plan["canonical"], str) else None,
                "acceptance": acceptance, "bootstrap_status": boot_status, "calibration": cal,
                "pair_notes": {k: PAIR_NOTE[k] for k in plan["pairs"]}, "cells": cells_done,
                "test_2026": "out of scope (evaluated separately with the final-test lock)"}
    with open(os.path.join(out, f"{lab}_run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False, default=float)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description="E4 run: every HARD/SOFT cell (no training, no 2026 data)")
    ap.add_argument("plan")
    ap.add_argument("--make-bootstrap", action="store_true",
                    help="generate missing shared bootstrap files with the shared API")
    ap.add_argument("--overwrite", action="store_true", help="move the earlier result to .previous-<time> and run again")
    ap.add_argument("--acceptance-check", dest="acceptance", action="store_true",
                    help="E4 acceptance check (not the final-test mode; 2026 is never opened)")
    ap.add_argument("--synthetic", action="store_true", help="tests only: no canonical check, never accepted")
    a = ap.parse_args(argv)
    plan = load_plan(a.plan)
    m = run_plan(plan, a.make_bootstrap, a.overwrite, a.synthetic, a.acceptance)
    print(f"{len(m['cells'])} cells written -> {plan['out_dir']} | E4 acceptance: {m['acceptance']['result']}")
    for n, c in m["acceptance"]["criteria"].items():
        print(f"  {n:<26} {c['status']:<17} {c['detail']}")
    return 0 if (m["acceptance"]["result"] == "ACCEPTED" or not a.acceptance) else 1


if __name__ == "__main__":
    sys.exit(main())
