"""HARD/SOFT label comparison (E4): analysis of recorded predictions.

No model is trained. Inputs are the prediction files written by the experiment runner (columns experiment_id, row_id,
collision_index, split, cohort, y_ref, p_ksi) and the shared collision-level bootstrap file of the evaluation cell
(src/evaluation/bootstrap.py; generated once and used by every comparison).

Comparisons (sign: positive = in favour of SOFT):
  1. primary      ΔBrier = Brier(HARD) - Brier(SOFT), before calibration
  2. supporting   ΔBrier after the same Platt rule in both arms (parameters fitted only on the 2024 validation
                  concordant_ibrs rows)
  3. control      ΔBrier = Brier(HARD + intercept-only recalibration) - Brier(SOFT, uncalibrated)
  4. descriptive  ΔAP = AP(SOFT) - AP(HARD), before calibration
Each arm gets evaluate() (Brier, Murphy decomposition, ECE, calibration intercept/slope, reliability bins with
collision-bootstrap intervals) and the metrics at the F1-optimal threshold chosen on 2024; recalibrated predictions get
their own threshold on their own probability scale.

Evaluation population: concordant_ibrs; reference label y_ref (= y_raw; in this cohort y_soft = y_raw).
Hold-out rule: rows of the 2026 test split (`test_2026`) are read only through the release integrity record (B) and a
sealed reproduction record (D), in a fixed order:
  1. metadata: only `split` and `experiment_id` are read from the four prediction files. A development file with
     test_2026 rows is refused; a final-test file must contain only test_2026.
  2. records: B is valid, the final-test code equals B, D is sealed and every derived file still has its hash; the pair
     has verified development evidence in B (a pair with a missing arm stops here, before any access); the
     development prediction files have B's `dev_preds_sha256`; the bootstrap file is D's.
  3. provenance of each arm: a completed runner final-test run under the same B and D. The manifest's config hash is
     recomputed and is in B's scope under the arm's experiment_id; its test table is D's; its model equals B's model
     and the development model; the manifest and prediction files have the hashes of the runner's completion line.
  4. access log: a separate E4 log (`e4_2026_access.log`); an access line with a new analysis id is written under the
     folder lock before any value is read. It stays even if the analysis fails later.
  5. values: the predictions and D's 2026 canonical table are read only after that; the bootstrap file must be D's.

This module does not check the reuse of the HARD run; run.check_fingerprints compares the training fingerprints of
the runner manifests. The Met-excluded sensitivity analysis calls the same function for a second pair of arms; its
evaluation rows are the rows of the prediction files passed by the caller.

Production mode (default, `synthetic=False`) and synthetic mode (tests only):
  - Canonical rows: calibration (2024 validation) and evaluation rows are checked against the canonical label table:
    the same `row_id` set, the same `collision_index`, `y_ref == y_raw`. `canonical` is required in production. The
    label table has no 2026 rows; the 2026 canonical table is D's (setup step S8) and is read only after the access
    line.
  - Bootstrap: `load_bootstrap` checks the array shapes, row totals, the NPZ-JSON hash, the collision set and, in
    production, B = N_BOOT and seed = EVAL_SEED (independent of the file's row order). `check_bootstrap` checks them
    again and regenerates the counts from the declared B and seed, so the metadata file is not trusted.
  - Synthetic outputs carry a SYNTHETIC warning.
Bootstrap weights are not held in memory together: each arm regenerates them from the stored file (same result).
The period status, the leakage tag and the in-sample warning are carried in the summary, the comparison CSV, the
recalibrated prediction CSVs and the plot.
Populations: `population` (secondary populations ibrs_flag and all) and `h1` (2025 January-June). Membership comes from
the canonical table (src/label_sensitivity/populations.py) and the reference label is y_raw (prediction schema);
calibration and thresholds stay the same and there is no extra fit.
"""
import datetime
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd

from ..calibration.recalibration import apply_recalibration, fit_for_arm
from ..config import EVAL_COHORT, EVAL_SEED, N_BOOT, SPLIT_TEST, SPLITS_DEV
from ..evaluation.bootstrap import iter_weights, load_bootstrap, make_cluster_bootstrap, paired_delta
from ..evaluation.metrics import evaluate, f1_optimal_threshold
from ..runner import config_hash as runner_config_hash
from .populations import POPULATIONS, membership

PRED_COLS = ["experiment_id", "row_id", "collision_index", "split", "cohort", "y_ref", "p_ksi"]
CANON_COLS = ["row_id", "collision_index", "split", "cohort", "y_raw"]   # canonical label table (labels.parquet)
CANON_OPT = ["ibrs_flag", "first_half"]                                  # secondary populations and H1 (populations)
VAL_SPLIT = "val"

# Secondary populations and the 2025 January-June subset: same predictions, no extra fit; calibration and thresholds
# stay those of 2024 concordant_ibrs
POPULATION_NOTE = {
    "ibrs_flag": "Secondary population ibrs_flag: reference y_raw; outside IBRS y_soft may differ from y_raw and label "
                 "quality is lower than in the main cohort; not main E4 evidence",
    "all": "Secondary population all records: reference y_raw; in non-IBRS and discordant rows y_soft differs from "
           "y_raw and the HARD arm is measured against its own training target; not main E4 evidence",
}
H1_NOTE = ("2025 January-June subset: covers the same calendar months as 2026 January-June (the record composition is not "
           "the same); it does not equalise provisional data, unit transitions or system changes")

# Evidence status of each period (carried in every exported output)
PERIOD_STATUS = {
    "val": "2024: used for model and threshold selection; calibration parameters fitted on the same rows (in-sample); "
           "not independent performance evidence",
    "seen_2025": "2025: period evaluation outside selection; seen in the pilot study",
    SPLIT_TEST: "2026-H1: final temporal test; not used for any selection",
}
EVIDENCE_NOTE = {
    "val": "the role column gives the type of comparison; primary E4 evidence comes only from 2026",
    "seen_2025": "the role column gives the type of comparison; primary E4 evidence comes only from 2026",
    SPLIT_TEST: "primary E4 evidence period; the SOFT probabilities come from a model fitted on 2004-2025 data (DfT "
                "written confirmation)",
}
HARD_LEAKAGE = "none: the HARD arm does not use the DfT probability (indirect leakage concerns only the SOFT arm)"
SYNTHETIC_NOTE = "SYNTHETIC MODE: canonical rows and production bootstrap not checked; not usable as a result"

# Indirect leakage tag: the DfT adjustment model has seen the period; concerns only the SOFT arm, and every comparison
# carries it
LEAKAGE_TAG = {
    "val": "indirect leakage risk (the DfT model has seen 2024)",
    "seen_2025": "indirect leakage risk (the DfT model has seen 2025) + seen in the pilot study",
    SPLIT_TEST: "conditional in the original analysis until DfT confirmed that its adjustment model contains no 2026 "
                "data; DfT later confirmed in writing that the model was fitted on 2004-2025 data",
}


class LockError(RuntimeError):
    """Violation of the 2026 hold-out rule (2026 rows in a development file, or a value read without access)."""


def _sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _read_any(path, usecols=None):
    if str(path).endswith(".parquet"):
        return pd.read_parquet(path, columns=usecols)
    return pd.read_csv(path, usecols=usecols)


class TestAccess:
    """Permission to read 2026 values: B, D, the provenance of both arms and the E4 access line (made only by
    open_test_access)."""

    def __init__(self, record, run_root, d_data, d_sha256, provenance, access_log, entry):
        self.record_b, self.run_root, self.d_data, self.d_sha256 = record, run_root, d_data, d_sha256
        self.provenance = provenance
        self.access_log, self.entry = access_log, entry

    def record(self):
        return {"integrity_record_sha256": self.record_b.sha256, "reproduction_record_sha256": self.d_sha256,
                "analysis_id": self.entry["analysis_id"], "pair": self.entry["pair"], "provenance": self.provenance,
                "access_log": str(self.access_log), "access_time": self.entry["time"]}


def check_final_run(arm, manifest_path, preds_path, eid, record, d_data, d_sha):
    """Provenance of one arm: a completed runner final-test run under this B and D (called before any value is read)."""
    from ..final_test import access, integrity as I
    if not manifest_path or not os.path.isfile(manifest_path):
        raise I.FinalTestIntegrityError(f"{arm}: final-test manifest not found: {manifest_path}")
    m, m_sha = I.load_strict_json(manifest_path, f"{arm} final-test manifest")
    if m.get("mode") != "final_test" or m.get("experiment_id") != eid:
        raise I.FinalTestIntegrityError(f"{arm}: the manifest is not the final-test run of {eid}")
    chash = m.get("config_hash")
    if not isinstance(m.get("config"), dict) or runner_config_hash(m["config"]) != chash:
        raise I.FinalTestIntegrityError(f"{arm}: the config hash of the manifest differs from the hash of its config")
    if I.scope_entry(record, chash)["experiment_id"] != eid:
        raise I.FinalTestIntegrityError(f"{arm}: config {chash} is not recorded for {eid}")
    if m.get("data_sha256") != d_data["derived_files"]["test_table"]["sha256"]:
        raise I.FinalTestIntegrityError(f"{arm}: the run did not use the 2026 test table of the reproduction record")
    if m.get("model_sha256") != record.scope[chash]["model_sha256"]:
        raise I.FinalTestIntegrityError(f"{arm}: the model of the run is not the recorded model")
    if (m.get("integrity_record_sha256"), m.get("reproduction_record_sha256")) != (record.sha256, d_sha):
        raise I.FinalTestIntegrityError(f"{arm}: the run was made under another integrity or reproduction record")
    preds_sha = _sha256(preds_path)
    if m.get("preds_sha256") != preds_sha:
        raise I.FinalTestIntegrityError(f"{arm}: the prediction file differs from the manifest's preds_sha256")
    log = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(manifest_path))), access.RUNNER_LOG)
    states = access.runner_states(access.read_log(log, access.RUNNER_EVENTS), log, record.sha256, d_sha)
    st = states.get(chash)
    if st is None or st["state"] != "completed":
        raise I.FinalTestIntegrityError(f"{arm}: the runner log has no completed run of config {chash} "
                                        f"(state: {None if st is None else st['state']})")
    if (st["end"].get("manifest_sha256"), st["end"].get("preds_sha256")) != (m_sha, preds_sha):
        raise I.FinalTestIntegrityError(f"{arm}: manifest or predictions differ from the files of the completed run")
    return {"arm": arm, "experiment_id": eid, "config_hash": chash, "model_sha256": m["model_sha256"],
            "manifest_sha256": m_sha, "preds_sha256": preds_sha}


_ANALYSIS_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


def open_test_access(integrity_record, run_root, pair, eval_paths, eids, final_manifests, dev_paths, bootstrap_path,
                     access_log, analysis_id, label="E4"):
    """Steps 2-4 of the hold-out rule: B, D, development evidence and provenance, then the E4 access line, all before
    any value is read. Returns TestAccess."""
    from ..final_test import access, integrity as I
    from ..runner import REPO_ROOT
    if not integrity_record or not run_root:
        raise I.FinalTestIntegrityError("test_2026 needs the release integrity record and a sealed run root")
    record = I.load_integrity_record(integrity_record)
    I.verify_code(record, REPO_ROOT, I.FINAL_TEST_CODE)
    d_data, d_sha = I.verify_reproduction_record(run_root, record, REPO_ROOT)
    dev = I.e4_pair_development_inputs(record, pair)                      # a pair with a missing arm stops here
    if eids != I.E4_PAIRS[pair]:
        raise I.FinalTestIntegrityError(f"pair {pair!r} is {I.E4_PAIRS[pair]}, the prediction files are {eids}")
    for arm in ("hard", "soft"):
        if _sha256(dev_paths[arm]) != dev[arm]["dev_preds_sha256"]:
            raise I.FinalTestIntegrityError(f"{arm}: the development prediction file is not the recorded one")
    if _sha256(bootstrap_path) != d_data["derived_files"]["test_bootstrap_npz"]["sha256"]:
        raise I.FinalTestIntegrityError("the 2026 bootstrap file is not the one of the reproduction record")
    if not final_manifests or set(final_manifests) != {"hard", "soft"}:
        raise I.FinalTestIntegrityError("test_2026 needs the final-test manifest of both arms (hard, soft)")
    prov = {arm: check_final_run(arm, final_manifests[arm], eval_paths[arm], eids[arm], record, d_data, d_sha)
            for arm in ("hard", "soft")}
    for arm in ("hard", "soft"):
        if prov[arm]["model_sha256"] != dev[arm]["dev_model_sha256"]:
            raise I.FinalTestIntegrityError(f"{arm}: the final-test model is not the development model")
    if not access_log or os.path.basename(str(access_log)) != access.E4_LOG:
        raise I.FinalTestIntegrityError(f"test_2026 needs its own E4 access log named {access.E4_LOG}")
    if not isinstance(analysis_id, str) or not _ANALYSIS_ID.fullmatch(analysis_id):
        raise I.FinalTestIntegrityError("test_2026 needs an analysis id (letters, digits, '_', '.', '-')")
    entry = {"event": "access", "analysis_id": analysis_id, "pair": pair, "label": label,
             "integrity_record_sha256": record.sha256, "reproduction_record_sha256": d_sha,
             "config_hashes": {a: p["config_hash"] for a, p in prov.items()}, "experiment_ids": dict(eids)}
    folder = os.path.dirname(os.path.abspath(access_log))
    with access.folder_lock(folder):
        states = access.e4_states(access.read_log(access_log, access.E4_EVENTS), access_log, record.sha256, d_sha)
        if analysis_id in states:
            raise I.FinalTestIntegrityError(f"analysis id {analysis_id} is already in {access_log} (state: "
                                            f"{states[analysis_id]['state']}); use a new analysis id")
        entry["time"] = access.now()
        access.append_line(access_log, entry)                             # before any value is read
    return TestAccess(record, run_root, d_data, d_sha, prov, access_log, entry)


def _meta(path):
    """Only the metadata columns (split, experiment_id); targets and probabilities are not read."""
    d = _read_any(path, usecols=["split", "experiment_id"])
    eids = d["experiment_id"].unique()
    return {"splits": set(d["split"].unique()), "eid": eids[0] if len(eids) == 1 else None}


def read_preds(path, access=None):
    """Read a runner prediction file. Only the `split` column is read first; test_2026 rows are read only with the
    permission object returned by open_test_access (TestAccess), otherwise the function stops before reading values."""
    splits = set(_read_any(path, usecols=["split"])["split"].unique())
    if SPLIT_TEST in splits and not isinstance(access, TestAccess):
        raise LockError("test_2026 predictions are read only after the integrity, reproduction and provenance checks "
                        "and the access line")
    unknown = splits - set(SPLITS_DEV) - {SPLIT_TEST}
    if unknown:
        raise ValueError(f"unknown split: {unknown}")
    df = _read_any(path)
    missing = [c for c in PRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"prediction file schema is missing columns: {missing}")
    # Every row must carry the run's identifier: nunique() alone skips missing values, so a blank cell would pass.
    eid = df["experiment_id"]
    if eid.isna().any() or (eid.astype(str).str.strip() == "").any():
        raise ValueError("experiment_id is missing or blank in at least one row of the prediction file")
    if eid.nunique(dropna=False) != 1:
        raise ValueError("a prediction file must contain a single experiment_id")
    if df["row_id"].duplicated().any():
        raise ValueError("duplicate row_id: the predictions may have been made on expanded (two-row) training rows")
    p = df["p_ksi"].to_numpy(float)
    if np.isnan(p).any() or (p < 0).any() or (p > 1).any():
        raise ValueError("p_ksi outside [0, 1] or NaN")
    return df


def eval_rows(df, split):
    """Evaluation rows: the given split and concordant_ibrs, in file order (the bootstrap order matches it)."""
    return df[(df["split"] == split) & (df["cohort"] == EVAL_COHORT)].reset_index(drop=True)


def align_arms(hard, soft):
    """Check that both arms have the same rows; return SOFT in the row order of HARD."""
    if set(hard["row_id"]) != set(soft["row_id"]):
        raise ValueError("HARD and SOFT evaluation rows differ (row_id sets do not match)")
    s = soft.set_index("row_id").loc[hard["row_id"]].reset_index()
    for c in ("collision_index", "split", "cohort"):
        if not (hard[c].to_numpy() == s[c].to_numpy()).all():
            raise ValueError(f"HARD and SOFT differ in {c}")
    if not np.array_equal(hard["y_ref"].to_numpy(float), s["y_ref"].to_numpy(float)):
        raise ValueError("HARD and SOFT differ in y_ref (both arms must be measured against the same label)")
    if not np.isin(hard["y_ref"].to_numpy(), [0, 1]).all():
        raise ValueError("y_ref is not binary")
    return s


def _available_cols(path):
    if str(path).endswith(".parquet"):
        import pyarrow.parquet as pq
        return list(pq.read_schema(path).names)
    return list(pd.read_csv(path, nrows=0).columns)


def load_canonical(src):
    """Canonical table (path or DataFrame): the label table `labels.parquet` or the output of `populations`
    (`e4_canonical_populations.parquet`). CANON_COLS are required; CANON_OPT are taken when present (secondary
    populations and H1). It cannot contain 2026 rows: only `split` is read first, and with test_2026 rows the function
    stops before reading any label."""
    if isinstance(src, pd.DataFrame):
        if SPLIT_TEST in set(src["split"].unique()):
            raise LockError("canonical table contains test_2026 rows; the 2026 canonical table is built separately")
        cols = list(src.columns)
    else:
        if SPLIT_TEST in set(_read_any(src, usecols=["split"])["split"].unique()):
            raise LockError("canonical table contains test_2026 rows; the 2026 canonical table is built separately")
        cols = _available_cols(src)
    missing = [c for c in CANON_COLS if c not in cols]
    if missing:
        raise ValueError(f"canonical table schema is missing columns: {missing}")
    use = CANON_COLS + [c for c in CANON_OPT if c in cols]
    return src[use].copy() if isinstance(src, pd.DataFrame) else _read_any(src, usecols=use)


def load_canonical_test(access):
    """D's 2026 canonical table, read only with TestAccess; it must still have D's hash and contain only test_2026.
    Returns (table, sha256)."""
    from ..final_test import integrity as I
    if not isinstance(access, TestAccess):
        raise LockError("the 2026 canonical table is read only after the access line")
    path = I.derived_path(access.run_root, "test_canonical")
    sha = _sha256(path)
    if sha != access.d_data["derived_files"]["test_canonical"]["sha256"]:
        raise I.FinalTestIntegrityError("the 2026 canonical table changed after setup")
    splits = set(_read_any(path, usecols=["split"])["split"].unique())
    if splits != {SPLIT_TEST}:
        raise LockError(f"the 2026 canonical table must contain only {SPLIT_TEST} (found {sorted(splits)})")
    use = CANON_COLS + [c for c in CANON_OPT if c in _available_cols(path)]
    return _read_any(path, usecols=use), sha


def _cell_label(split, population=EVAL_COHORT, h1=False):
    return split + ("-H1" if h1 else "") + ("" if population == EVAL_COHORT else f"/{population}")


def check_canonical(rows, canon, split, population=EVAL_COHORT, h1=False):
    """Evaluation or calibration rows = the canonical (split, population, H1) set; same collisions; y_ref == y_raw.
    align_arms ties both arms to the same rows, so checking the HARD rows covers both arms."""
    lab = _cell_label(split, population, h1)
    ref = membership(canon, split, population, h1)
    if len(ref) == 0:
        raise ValueError(f"canonical table has no {lab} rows")
    got, want = set(rows["row_id"]), set(ref["row_id"])
    if got != want:
        raise ValueError(f"{lab} rows differ from the canonical label set (predictions {len(got)}, canonical "
                         f"{len(want)}, missing {len(want - got)}, extra {len(got - want)})")
    r = ref.set_index("row_id").loc[rows["row_id"]]
    if not (r["collision_index"].astype(str).to_numpy() == rows["collision_index"].astype(str).to_numpy()).all():
        raise ValueError(f"{lab} collision_index does not match the canonical table")
    if "cohort" in rows and not (r["cohort"].to_numpy() == rows["cohort"].to_numpy()).all():
        raise ValueError(f"{lab} cohort in the prediction file does not match the canonical cohort")
    if not np.array_equal(r["y_raw"].to_numpy(float), rows["y_ref"].to_numpy(float)):
        raise ValueError(f"{lab} y_ref differs from the canonical y_raw (the evaluation reference must be y_raw)")
    return {"split": split, "population": population, "h1": bool(h1), "n": int(len(want)), "ok": True}


def select_rows(df, canon, split, population=EVAL_COHORT, h1=False):
    """Evaluation rows by canonical membership, in file order (the bootstrap order matches it).
    Without a canonical table (synthetic mode, main population only) the cohort column of the prediction file is
    used."""
    if canon is None:
        return eval_rows(df, split)
    ids = set(membership(canon, split, population, h1)["row_id"])
    return df[(df["split"] == split) & df["row_id"].isin(ids)].reset_index(drop=True)


def check_bootstrap(bs, collision_ids, synthetic=False):
    """Second integrity check of a loaded bootstrap file (load_bootstrap checks it first). ValueError on any problem."""
    ids = np.asarray(collision_ids).astype(str)
    counts, inv = bs["counts"], np.asarray(bs["inv"])
    clusters = np.asarray(bs["clusters"]).astype(str)
    B, k, n = int(bs["B"]), len(clusters), len(ids)
    if not synthetic and (B != N_BOOT or int(bs["seed"]) != EVAL_SEED):
        raise ValueError(f"bootstrap does not use the production settings (B={B}, seed={bs['seed']}; "
                         f"expected B={N_BOOT}, seed={EVAL_SEED})")
    if counts.ndim != 2 or counts.shape != (B, k):
        raise ValueError(f"bootstrap counts shape {counts.shape}, expected ({B}, {k})")
    if not (counts.sum(axis=1, dtype=np.int64) == k).all():
        raise ValueError("in at least one bootstrap replicate the number of drawn collisions is not k")
    if len(inv) != n:
        raise ValueError(f"bootstrap inv length {len(inv)}, evaluation rows {n}")
    if n and (inv.min() < 0 or inv.max() >= k or len(np.unique(inv)) != k):
        raise ValueError("bootstrap inv collision indices are invalid or a collision is unused")
    if not np.array_equal(clusters[inv], ids):
        raise ValueError("NPZ collisions do not match the collision_index values of the evaluation rows")
    # The collision order must be canonical (np.unique) and the counts must be the stream of the declared (B, seed);
    # the metadata file is not trusted.
    raw = np.asarray(collision_ids)
    if not (np.array_equal(clusters, np.unique(raw).astype(str)) or np.array_equal(clusters, np.unique(ids))):
        raise ValueError("NPZ collision order is not the canonical order of make_cluster_bootstrap (np.unique)")
    ref = make_cluster_bootstrap(raw, B=B, seed=int(bs["seed"]))
    if not np.array_equal(ref["counts"], counts):
        raise ValueError(f"bootstrap counts differ from the counts regenerated with the declared B={B}, "
                         f"seed={bs['seed']}")
    return {"B": B, "seed": int(bs["seed"]), "k": k, "n": n, "production": not synthetic, "regenerated_equal": True}


def _cal_params(dev_df, arm, method, src_sha):
    return fit_for_arm(eval_rows(dev_df, VAL_SPLIT), method, src_sha, arm)


def _arm_block(y, p, p_val, y_val, bs):
    """evaluate() with the F1-optimal threshold of 2024 (on this probability scale); weights are generated in one pass."""
    thr = f1_optimal_threshold(y_val, p_val)
    return evaluate(y, p, threshold=thr, boot_weights=iter_weights(bs))


def analyze_label_sensitivity(hard_dev, soft_dev, bootstrap_path, eval_split, hard_eval=None, soft_eval=None,
                              label="E4", canonical=None, synthetic=False, population=EVAL_COHORT, h1=False,
                              integrity_record=None, run_root=None, pair=None, final_manifests=None, access_log=None,
                              analysis_id=None):
    """HARD/SOFT comparison of one evaluation cell.
    hard_dev / soft_dev: prediction files of the development runs (their 2024 validation rows give the calibration
    parameters and thresholds).
    hard_eval / soft_eval: prediction files of the evaluation split (default: the development files; for test_2026 the
    final-test output).
    bootstrap_path: shared bootstrap file of the evaluation cell (split, population, H1), rows in HARD file order.
    canonical: label table `labels.parquet` or `e4_canonical_populations.parquet` (path or DataFrame); required in
    production.
    population: concordant_ibrs (main) | ibrs_flag | all (secondary; the canonical table is required in every mode).
    h1: 2025 January-June subset, only for seen_2025 (the canonical table needs first_half).
    Calibration parameters and thresholds always come from 2024 validation concordant_ibrs, whatever the population.
    synthetic: tests only; the canonical table is optional, a small B or another seed is accepted, outputs are marked
    SYNTHETIC.
    test_2026 only (order in the module docstring): integrity_record (B), run_root (sealed D; its 2026 canonical table
    and bootstrap are used), pair (main | met_excluded), final_manifests {"hard", "soft"} (runner final-test
    manifests), access_log (the separate E4 log `e4_2026_access.log`), analysis_id (new for every analysis).
    Returns the summary dictionary and the recalibrated prediction tables."""
    if eval_split not in (*SPLITS_DEV, SPLIT_TEST) or eval_split == "train":
        raise ValueError(f"E4 evaluation split must be val, seen_2025 or {SPLIT_TEST}")
    is_test = eval_split == SPLIT_TEST
    test_args = (integrity_record, run_root, pair, final_manifests, access_log, analysis_id)
    if not is_test and any(x is not None for x in test_args):
        raise ValueError(f"integrity record, run root, pair, manifests, access log and analysis id are given only for "
                         f"{SPLIT_TEST}")
    if population not in POPULATIONS:
        raise ValueError(f"unknown population: {population} (allowed: {POPULATIONS})")
    if h1 and eval_split != "seen_2025":
        raise ValueError("the H1 subset is only for seen_2025; 2026 already covers January-June")
    if canonical is None and not synthetic:
        raise ValueError("the canonical label table (canonical) is required in production mode")
    if canonical is None and (population != EVAL_COHORT or h1):
        raise ValueError("secondary population and H1 membership come from the canonical table; canonical is required")
    cell = _cell_label(eval_split, population, h1)
    canon = None if canonical is None else load_canonical(canonical)
    hard_eval = hard_eval or hard_dev
    soft_eval = soft_eval or soft_dev
    paths = {"hard_dev": hard_dev, "soft_dev": soft_dev, "hard_eval": hard_eval, "soft_eval": soft_eval}

    # 1. metadata: only split and experiment_id; hashes and values later
    meta = {k: _meta(v) for k, v in paths.items()}
    for k in ("hard_dev", "soft_dev"):
        if SPLIT_TEST in meta[k]["splits"]:
            raise LockError(f"{k}: the development prediction file contains {SPLIT_TEST} rows; a development file cannot "
                            "contain 2026 rows")
    access = None
    if is_test:
        if hard_eval == hard_dev or soft_eval == soft_dev:
            raise ValueError(f"{SPLIT_TEST} needs the final-test prediction files of both arms (hard_eval, soft_eval)")
        for k in ("hard_eval", "soft_eval"):
            if meta[k]["splits"] != {SPLIT_TEST}:
                raise LockError(f"{k}: a final-test prediction file must contain only {SPLIT_TEST} "
                                f"(found {sorted(meta[k]['splits'])})")
        # 2-4. records, provenance and the access line; values are read only after this
        access = open_test_access(integrity_record, run_root, pair, {"hard": hard_eval, "soft": soft_eval},
                                  {"hard": meta["hard_eval"]["eid"], "soft": meta["soft_eval"]["eid"]},
                                  final_manifests, {"hard": hard_dev, "soft": soft_dev}, bootstrap_path, access_log,
                                  analysis_id, label)
    else:
        for k in ("hard_eval", "soft_eval"):
            if SPLIT_TEST in meta[k]["splits"]:
                raise LockError(f"{k}: in the {eval_split} evaluation a file with {SPLIT_TEST} rows cannot be used")
    sha = {k: _sha256(v) for k, v in paths.items()}

    hd, sd = read_preds(hard_dev), read_preds(soft_dev)
    he = hd if hard_eval == hard_dev else read_preds(hard_eval, access)
    se = sd if soft_eval == soft_dev else read_preds(soft_eval, access)
    canon_eval, canon_test_sha = canon, None
    if is_test:
        canon_eval, canon_test_sha = load_canonical_test(access)
    ids = {"hard": hd["experiment_id"].iat[0], "soft": sd["experiment_id"].iat[0]}
    if ids["hard"] == ids["soft"]:
        raise ValueError("HARD and SOFT have the same experiment_id")
    for name, d, ref in (("hard_eval", he, ids["hard"]), ("soft_eval", se, ids["soft"])):
        if d["experiment_id"].iat[0] != ref:
            raise ValueError(f"{name} does not have the experiment_id of the development run")

    # 2024 validation: calibration parameters and thresholds (both arms on the same rows)
    hv, sv = eval_rows(hd, VAL_SPLIT), eval_rows(sd, VAL_SPLIT)
    if len(hv) == 0:
        raise ValueError("the development predictions have no 2024 val concordant_ibrs rows")
    sv = align_arms(hv, sv)
    canon_check = {}
    if canon is not None:
        canon_check[VAL_SPLIT] = check_canonical(hv, canon, VAL_SPLIT)
    y_val = hv["y_ref"].to_numpy(float)
    cal = {"hard_platt": _cal_params(hd, ids["hard"], "platt", sha["hard_dev"]),
           "soft_platt": _cal_params(sd, ids["soft"], "platt", sha["soft_dev"]),
           "hard_intercept": _cal_params(hd, ids["hard"], "intercept", sha["hard_dev"])}
    pv = {"hard": hv["p_ksi"].to_numpy(float), "soft": sv["p_ksi"].to_numpy(float)}
    pv["hard_platt"] = apply_recalibration(cal["hard_platt"], pv["hard"])
    pv["soft_platt"] = apply_recalibration(cal["soft_platt"], pv["soft"])
    pv["hard_intercept"] = apply_recalibration(cal["hard_intercept"], pv["hard"])

    # evaluation rows
    h = select_rows(he, canon_eval, eval_split, population, h1)
    s = select_rows(se, canon_eval, eval_split, population, h1)
    if len(h) == 0:
        raise ValueError(f"no evaluation rows in {cell}")
    s = align_arms(h, s)
    if canon_eval is not None:   # canonical rows of the evaluation cell (for test_2026: canonical_test)
        canon_check[cell] = check_canonical(h, canon_eval, eval_split, population, h1)
    y = h["y_ref"].to_numpy(float)
    # load_bootstrap checks the collision set, the array shapes, the NPZ-JSON hash and, in production, B and seed,
    # independently of the file's row order; check_bootstrap also regenerates the counts.
    bs = load_bootstrap(bootstrap_path, h["collision_index"].to_numpy(), production=not synthetic)
    bs_check = check_bootstrap(bs, h["collision_index"].to_numpy(), synthetic=synthetic)
    pe = {"hard": h["p_ksi"].to_numpy(float), "soft": s["p_ksi"].to_numpy(float)}
    pe["hard_platt"] = apply_recalibration(cal["hard_platt"], pe["hard"])
    pe["soft_platt"] = apply_recalibration(cal["soft_platt"], pe["soft"])
    pe["hard_intercept"] = apply_recalibration(cal["hard_intercept"], pe["hard"])

    arms = {k: _arm_block(y, pe[k], pv[k], y_val, bs) for k in pe}

    comps = [
        {"id": "primary_dbrier_uncal", "role": "primary", "metric": "brier", "a": "hard", "b": "soft",
         "definition": "Brier(HARD) - Brier(SOFT), before calibration"},
        {"id": "support_dbrier_platt", "role": "supporting", "metric": "brier", "a": "hard_platt", "b": "soft_platt",
         "definition": "Brier(HARD+Platt) - Brier(SOFT+Platt)"},
        {"id": "control_dbrier_intercept", "role": "control", "metric": "brier", "a": "hard_intercept", "b": "soft",
         "definition": "Brier(HARD+intercept) - Brier(SOFT uncalibrated)"},
        {"id": "desc_dap_uncal", "role": "descriptive", "metric": "ap", "a": "soft", "b": "hard",
         "definition": "AP(SOFT) - AP(HARD), before calibration"},
    ]
    for c in comps:
        c.update(paired_delta(y, pe[c["a"]], pe[c["b"]], bs, c["metric"]))
        c["ci_excludes_zero"] = bool(c["lo"] > 0 or c["hi"] < 0)

    summary = {
        "label": label, "eval_split": eval_split, "eval_cohort": population, "population": population, "h1": bool(h1),
        "eval_tag": eval_split + ("_h1" if h1 else "") + ("" if population == EVAL_COHORT else f"_{population}"),
        "n_eval": int(len(y)),
        "n_clusters": int(len(bs["clusters"])), "pos_rate": float(y.mean()),
        "experiment_ids": ids, "inputs": {k: {"path": str(v), "sha256": sha[k]} for k, v in paths.items()},
        "bootstrap": {"path": str(bootstrap_path), "seed": bs["seed"], "B": bs["B"], "k": bs["k"],
                      "clusters_sha256": bs["clusters_sha256"], "cell": bs.get("cell")},
        "bootstrap_check": bs_check,
        "leakage_tag": LEAKAGE_TAG[eval_split],
        "calibration_in_sample": eval_split == VAL_SPLIT,
        "period_status": PERIOD_STATUS[eval_split], "evidence_note": EVIDENCE_NOTE[eval_split],
        "population_note": POPULATION_NOTE.get(population), "h1_note": H1_NOTE if h1 else None,
        "synthetic": bool(synthetic),
        "canonical_check": canon_check or "not performed (synthetic mode)",
        "calibration": cal, "arms": arms, "comparisons": comps,
        "hard_reuse_check": "not checked here: run.check_fingerprints compares the train_fingerprint of the runner "
                            "manifests",
        "final_test": None if access is None else {**access.record(), "canonical_test_sha256": canon_test_sha},
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    summary["notes"] = output_notes(summary)
    cal_preds = {k: pd.DataFrame({"experiment_id": ids["hard" if k.startswith("hard") else "soft"],
                                  "row_id": h["row_id"], "collision_index": h["collision_index"], "split": h["split"],
                                  "cohort": h["cohort"], "y_ref": h["y_ref"], "p_ksi": pe[k],
                                  "cal_in_sample": summary["calibration_in_sample"], "synthetic": bool(synthetic),
                                  "period_status": summary["period_status"],
                                  "leakage_tag": HARD_LEAKAGE if k.startswith("hard") else summary["leakage_tag"]})
                 for k in ("hard_platt", "soft_platt", "hard_intercept")}
    return summary, cal_preds


def output_notes(summary):
    """Warnings carried in every exported output (fixed order)."""
    notes = [summary["period_status"]]
    for k in ("h1_note", "population_note"):
        if summary.get(k):
            notes.append(summary[k])
    notes += ["SOFT arm: " + summary["leakage_tag"], summary["evidence_note"]]
    if summary["calibration_in_sample"]:
        notes.append("Recalibrated arms are in-sample: the parameters were fitted on the same 2024 rows")
    if summary["synthetic"]:
        notes.insert(0, SYNTHETIC_NOTE)
    return notes


def write_outputs(summary, cal_preds, out_dir):
    """Outputs: <label>_<tag>_summary.json, <label>_<tag>_comparisons.csv, preds_cal/<id>_<method>_<tag>.csv,
    cal/<id>_<method>.json. A test_2026 summary must carry its access record; the E4 log's end line (accepted or
    not) is written by final_test after the post-checks."""
    if summary["eval_split"] == SPLIT_TEST and not (summary.get("final_test") or {}).get("access_log"):
        raise LockError("a test_2026 summary without its access record is not written")
    os.makedirs(os.path.join(out_dir, "preds_cal"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "cal"), exist_ok=True)
    tag = summary.get("eval_tag", summary["eval_split"])
    stem = f"{summary['label']}_{tag}"
    for k, df in cal_preds.items():
        eid = df["experiment_id"].iat[0]
        method = k.split("_", 1)[1]
        df.to_csv(os.path.join(out_dir, "preds_cal", f"{eid}_{method}_{tag}.csv"), index=False)
        with open(os.path.join(out_dir, "cal", f"{eid}_{method}.json"), "w", encoding="utf-8") as f:
            json.dump(summary["calibration"][k], f, indent=2, sort_keys=True)
    cmp_df = pd.DataFrame(summary["comparisons"]).assign(
        eval_split=summary["eval_split"], population=summary.get("population", EVAL_COHORT), h1=summary.get("h1", False),
        population_note=summary.get("population_note") or "", h1_note=summary.get("h1_note") or "",
        period_status=summary["period_status"], leakage_tag=summary["leakage_tag"],
        calibration_in_sample=summary["calibration_in_sample"], evidence_note=summary["evidence_note"],
        synthetic=summary["synthetic"])
    cmp_df.to_csv(os.path.join(out_dir, f"{stem}_comparisons.csv"), index=False)
    with open(os.path.join(out_dir, f"{stem}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False, default=float)
    return stem


def plot_reliability(summary, path, arms=("hard", "soft", "hard_platt", "soft_platt")):
    """Reliability diagram (10 quantile bins, 95% collision-bootstrap interval)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"hard": "HARD", "soft": "SOFT", "hard_platt": "HARD + Platt", "soft_platt": "SOFT + Platt",
             "hard_intercept": "HARD + intercept"}
    import textwrap
    notes = summary.get("notes") or output_notes(summary)
    foot = "\n".join(textwrap.fill(n, 95) for n in notes)
    n_lines = foot.count("\n") + 1
    fig, ax = plt.subplots(figsize=(5.6, 5 + 0.13 * n_lines))
    hi = max(max(summary["arms"][a]["reliability"]["mean_pred"] + summary["arms"][a]["reliability"]["obs_rate"]) for a in arms)
    hi = min(1.0, hi * 1.08)
    ax.plot([0, hi], [0, hi], color="0.6", lw=1, ls="--", label="perfect calibration")
    for a in arms:
        r = summary["arms"][a]["reliability"]
        x, o = np.array(r["mean_pred"]), np.array(r["obs_rate"])
        line, = ax.plot(x, o, marker="o", ms=3.5, lw=1.4, label=f"{names[a]} (Brier {summary['arms'][a]['brier']:.4f})")
        if "obs_lo" in r:
            ax.fill_between(x, r["obs_lo"], r["obs_hi"], color=line.get_color(), alpha=0.15, lw=0)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("Mean prediction (bin)")
    ax.set_ylabel("Observed KSI rate (bin)")
    split_lab = summary["eval_split"] + ("-H1" if summary.get("h1") else "")
    ax.set_title(f"{summary['label']} · {split_lab} · {summary['eval_cohort']}", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left", frameon=False)
    bottom = (0.13 * n_lines + 0.15) / (5 + 0.13 * n_lines)
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.text(0.01, 0.01, foot, fontsize=5.6, va="bottom", ha="left", color="0.25")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
