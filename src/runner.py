"""Shared experiment runner: one config is one run (one fit), and every model is trained and evaluated the same way.

Input table contract (the analytic development table):
  row_id, collision_index, vehicle_reference, split in {train, val, seen_2025}, cohort, ibrs_flag, y_raw, y_soft,
  y_soft_valid and the 35 features. The 2026 table is a separate file and is opened only in final_test mode.

Behaviour:
- The default preprocessing is `build_preprocessor` from `src.data.preprocessing`.
- Logistic regression may use a technical solver fallback only through the config entry
  `technical_fallback: {"solver": "lbfgs", "reason": ...}`; the entry is part of the config hash.
- The fit warnings of every model are written to the manifest; for logistic regression also its convergence record.
- `target == "y_soft"` selects the soft-label (E4 SOFT) path: rows with an invalid soft probability are dropped, the
  preprocessing is fitted on the original rows, and each row with a fractional probability is then expanded into two
  weighted rows (`expand_two_row`). Resampling and class weights are not allowed on this path, and predictions are
  made on the original rows (each row_id once).
- The manifest records a training fingerprint (nine fields and a summary hash) and the model file hash, so that a HARD
  run can be checked before it is reused as the comparison arm of a SOFT run. final_test runs record the model hash too.
- final_test runs only under the release integrity record (B) and a run root with a sealed reproduction record (D):
  the config must be in B's final-test scope, the threshold within 1e-12 of B, the model file and the test table equal
  to the hashes in B and D, and each config runs once. The access line is written before any 2026 value is read
  (src/final_test/access.py).
"""
import hashlib, json, os, platform, sys, time, datetime, csv, warnings
import numpy as np, pandas as pd, sklearn
from .config import EVAL_COHORT, FEATURES, MODEL_SEED, SPLIT_TEST, SPLITS_DEV, forbidden_columns
from .models import FAMILIES, get_candidate
from .evaluation.metrics import evaluate, f1_optimal_threshold
from .data.preprocessing import build_preprocessor as _default_pre

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TECHNICAL_FALLBACK_FAMILIES = {"lr"}


class LockError(RuntimeError):
    """Violation of the 2026 test lock or of the forbidden-feature list."""


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _sha(obj):
    if isinstance(obj, np.ndarray):
        return hashlib.sha256(np.ascontiguousarray(obj).tobytes()).hexdigest()
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


# Machine- and run-specific final_test fields; they are not part of the experiment identity hash.
FINAL_RUNTIME_KEYS = ("model_path", "frozen_threshold")

# Columns of the run table `runs.csv`, in order. A run is appended only to a file with exactly this header.
RUNS_COLUMNS = ("experiment_id", "mode", "family", "candidate_id", "encoding", "strategy", "target", "sampling",
                "technical_fallback", "config_hash", "data_sha256", "model_sha256", "fingerprint", "seed",
                "n_train_fit", "fit_seconds", "n_iter", "n_fit_warnings", "eval_n", "pos_rate", "ap", "roc_auc",
                "brier", "ece", "threshold", "f1", "overfit_gap_ap", "timestamp")


def config_hash(cfg):
    """Experiment identity hash (16 hex characters).

    The final_test-only fields `model_path` and `frozen_threshold` are excluded, so the hash recorded in the lock
    equals the hash of the development run.
    """
    c = {k: v for k, v in cfg.items() if k not in FINAL_RUNTIME_KEYS}
    return hashlib.sha256(json.dumps(c, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def _read(path):
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)


def _check_features(cols):
    bad = forbidden_columns(cols)
    if bad:
        raise LockError(f"forbidden feature columns in X: {bad}")


def _jsonable_params(est):
    return {k: (v if isinstance(v, (int, float, str, bool, type(None))) else repr(v)) for k, v in est.get_params().items()}


def run_experiment(cfg, data_path, out_dir, mode="dev", integrity_record=None, run_root=None, preprocessor_factory=None):
    """Train (dev) or load (final_test) one experiment and write its predictions, model and manifest to `out_dir`.

    Example config: {"experiment_id": "E1_hgb_lr005_l15", "family": "hgb", "candidate_id": "hgb_lr005_l15",
    "strategy": "S0", "target": "y_raw", "sampling": "natural"}. A logistic regression technical fallback is given as
    "technical_fallback": {"solver": ..., "reason": ...}.
    final_test needs `integrity_record` (B) and `run_root` (sealed D; `data_path` must be its 2026 test table). A
    failure after the access line is recorded in the access log as `failed`; the access line itself stays.
    """
    state = {}
    try:
        return _run_experiment(cfg, data_path, out_dir, mode, integrity_record, run_root, preprocessor_factory, state)
    except BaseException as e:
        if state.get("gate"):
            _record_final_test_failure(state["gate"], e)
        raise


def _run_experiment(cfg, data_path, out_dir, mode, integrity_record, run_root, preprocessor_factory, state):
    t0 = time.time()
    cfg = {"strategy": "S0", "target": "y_raw", "sampling": "natural", **cfg}
    feats = list(cfg.get("features") or FEATURES)
    _check_features(feats)
    fam = FAMILIES[cfg["family"]]
    cand = get_candidate(cfg["family"], cfg["candidate_id"])
    encoding = cand.get("encoding", fam.ENCODING_DEFAULT)
    params = dict(cand["params"])
    tf = cfg.get("technical_fallback")
    if tf is not None:
        if cfg["family"] not in TECHNICAL_FALLBACK_FAMILIES:
            raise ValueError("technical_fallback is only supported for logistic regression (family 'lr')")
        params.update(solver=tf["solver"], fallback_reason=tf["reason"])
    soft = cfg["target"] == "y_soft"
    if soft and cfg["sampling"] != "natural":
        raise ValueError("the soft-label (E4 SOFT) arm uses natural sampling only: no resampling and no class_weight")
    chash = config_hash(cfg)
    factory = preprocessor_factory or _default_pre
    os.makedirs(out_dir, exist_ok=True)
    # An existing run table with another layout stops the run before any data is read, any model or manifest is
    # written and before the final-test access log.
    _check_runs_table(out_dir)

    # The 2026 test file may be opened only in final_test mode.
    name = os.path.basename(str(data_path)).lower()
    if mode == "dev":
        if "2026" in name:
            raise LockError("a file with '2026' in its name cannot be opened in dev mode")
    elif mode == "final_test":
        gate = state["gate"] = _final_test_gate(cfg, chash, data_path, out_dir, integrity_record, run_root)
    else:
        raise ValueError(mode)

    df = _read(data_path)
    splits = set(df["split"].unique())
    if mode == "dev" and SPLIT_TEST in splits:
        raise LockError("the table contains test_2026 rows, which are not allowed in dev mode")
    if mode == "dev" and not splits <= set(SPLITS_DEV):
        raise LockError(f"unknown split values: {splits - set(SPLITS_DEV)}")

    model_path = model_sha = None
    fit_warn = []
    fingerprint = None
    fit_s = 0.0
    if mode == "dev":
        tr = df[df["split"] == "train"]
        if soft and "y_soft_valid" in tr:                                     # drop rows with an invalid soft probability
            tr = tr[tr["y_soft_valid"].astype(bool)]
        Xtr = tr[feats]
        pre = factory(encoding=encoding, strategy=cfg["strategy"])
        Xt = pre.fit_transform(Xtr)  # fitted on the original training rows, before any expansion or resampling
        fit_rows = tr["row_id"].to_numpy()
        if soft:
            # A row with a fractional soft probability p becomes two rows: y = 1 weighted p and y = 0 weighted 1 - p.
            from .labels.sample_weights import expand_two_row
            e = expand_two_row(tr["row_id"], tr["collision_index"], tr["y_soft"])
            idx = e.src_pos.to_numpy()
            Xt = Xt[idx]
            ytr, w = e.y_train.to_numpy(), e.sample_weight.to_numpy()
            fit_rows = e.row_id.to_numpy()
            weight_scheme = "two_row_soft"
        else:
            ytr = tr[cfg["target"]].to_numpy()
            w = tr["sample_weight"].to_numpy() if "sample_weight" in tr else None
            weight_scheme = "input_sample_weight" if w is not None else "none"
        if w is not None and np.any(w <= 0):
            raise ValueError("rows with a zero or negative sample weight must be removed before training")
        under_seed = None
        if cfg["sampling"] == "undersample":
            from imblearn.under_sampling import RandomUnderSampler
            pos = np.arange(len(ytr)).reshape(-1, 1)
            pos_r, ytr = RandomUnderSampler(random_state=MODEL_SEED).fit_resample(pos, ytr)
            Xt = Xt[pos_r.ravel()]
            fit_rows = fit_rows[pos_r.ravel()]
            w = None if w is None else w[pos_r.ravel()]
            under_seed = MODEL_SEED
        model = fam.build_model(params, sampling=cfg["sampling"])
        t1 = time.time()
        with warnings.catch_warnings(record=True) as caught:                  # fit warnings go to the manifest
            warnings.simplefilter("always")
            model.fit(Xt, ytr, **({"sample_weight": w} if w is not None else {}))
        fit_s = time.time() - t1
        fit_warn = [{"category": x.category.__name__, "message": str(x.message)[:300]} for x in caught]
        mp = _jsonable_params(model)
        # Training fingerprint: checked before a HARD run is reused as the comparison arm of a SOFT run.
        fingerprint = {
            "1_fit_rows_sha256": _sha(list(map(str, fit_rows))), "1_n_fit_rows": int(len(fit_rows)),
            "2_target": cfg["target"], "2_weight_scheme": weight_scheme,
            "3_features": feats,
            "4_preprocessor": {"factory": f"{factory.__module__}.{factory.__name__}", "encoding": encoding,
                               "strategy": cfg["strategy"], "repr_sha256": _sha(repr(pre))},
            "5_pre_fit_rows_sha256": _sha(list(map(str, tr["row_id"]))),
            "5_pre_fit_matrix_sha256": _sha(np.nan_to_num(Xtr.to_numpy(dtype=float), nan=-9.99e99)),
            "6_model_class": type(model).__name__, "6_model_params": mp,
            "7_seeds": {"model_random_state": mp.get("random_state"), "undersample": under_seed},
            "8_early_stopping": mp.get("early_stopping"), "8_sampling": cfg["sampling"],
            "9_data_sha256": sha256_file(data_path),
            "9_versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__}}
        fingerprint["fingerprint_sha256"] = _sha(fingerprint)
        import joblib
        os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)
        # Every model is saved, the large RF baseline compressed; a model that is not saved could not be evaluated on the
        # final test if it were selected.
        model_path = os.path.join(out_dir, "models", f"{cfg['experiment_id']}.joblib")
        big = cfg["family"] == "rf" and cand["id"] == "rf_baseline"
        joblib.dump({"pre": pre, "model": model}, model_path, compress=3 if big else 0)
        model_sha = sha256_file(model_path)
        pred_df = df[df["split"].isin(["train", "val", "seen_2025"])]
    else:
        import joblib
        model_sha = sha256_file(cfg["model_path"])
        if model_sha != gate["model_sha256"]:                                 # checked again after the access line
            raise LockError("the model file changed after the final-test gate")
        fitted = joblib.load(cfg["model_path"])
        pre, model = fitted["pre"], fitted["model"]
        model_path = cfg["model_path"]
        pred_df = df

    p = model.predict_proba(pre.transform(pred_df[feats]))[:, 1]             # predictions on the original rows
    preds = pd.DataFrame({"experiment_id": cfg["experiment_id"], "row_id": pred_df["row_id"].to_numpy(),
                          "collision_index": pred_df["collision_index"].to_numpy(), "split": pred_df["split"].to_numpy(),
                          "cohort": pred_df["cohort"].to_numpy(), "y_ref": pred_df["y_raw"].to_numpy(), "p_ksi": p})
    if not preds.row_id.is_unique:
        raise AssertionError("duplicate row_id in the predictions")
    os.makedirs(os.path.join(out_dir, "preds"), exist_ok=True)
    preds_path = os.path.join(out_dir, "preds", f"{cfg['experiment_id']}.csv")
    if mode == "final_test":    # kept under a temporary name until the manifest is published with it
        preds_tmp = f"{preds_path}.incomplete-{os.getpid()}"
        preds.to_csv(preds_tmp, index=False)
    else:
        preds_tmp = preds_path
        preds.to_csv(preds_path, index=False)
    preds_sha = sha256_file(preds_tmp)                     # the manifest binds the prediction file by its hash

    def sub(split):
        s = preds[(preds.split == split) & (preds.cohort == EVAL_COHORT)]
        return s.y_ref.to_numpy(), s.p_ksi.to_numpy()
    metrics = {}
    if mode == "dev":
        yv, pv = sub("val")
        thr = f1_optimal_threshold(yv, pv)
        metrics["val"] = evaluate(yv, pv, threshold=thr)
        ytr_e, ptr_e = sub("train")
        if len(ytr_e):
            metrics["train_eval"] = {k: v for k, v in evaluate(ytr_e, ptr_e).items() if k in ("n", "pos_rate", "ap", "brier")}
            metrics["overfit_gap"] = {"ap": metrics["train_eval"]["ap"] - metrics["val"]["ap"],
                                      "brier": metrics["val"]["brier"] - metrics["train_eval"]["brier"]}
    else:
        yt, pt = sub(SPLIT_TEST)
        metrics["test_2026"] = evaluate(yt, pt, threshold=cfg["frozen_threshold"])

    extra = {}
    if hasattr(model, "n_iter_"):
        extra["n_iter"] = int(np.max(model.n_iter_))
    if cfg["family"] == "lr" and hasattr(fam, "convergence_record") and mode == "dev":
        extra["convergence"] = fam.convergence_record(model)
    manifest = {"experiment_id": cfg["experiment_id"], "mode": mode, "config": cfg, "config_hash": chash,
                "candidate": cand, "params_used": params, "technical_fallback": tf, "encoding": encoding,
                "data_path": str(data_path), "data_sha256": sha256_file(data_path),
                "n_train_fit": int(len(ytr)) if mode == "dev" else None, "fit_seconds": round(fit_s, 2),
                "total_seconds": round(time.time() - t0, 2), "model_path": model_path, "model_sha256": model_sha,
                "preds_path": preds_path, "preds_sha256": preds_sha,
                "seed_model": MODEL_SEED, "fit_warnings": fit_warn, "train_fingerprint": fingerprint,
                "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
                             "pandas": pd.__version__},
                "timestamp": datetime.datetime.now().isoformat(timespec="seconds"), "metrics": metrics, **extra}
    os.makedirs(os.path.join(out_dir, "manifests"), exist_ok=True)
    manifest_path = os.path.join(out_dir, "manifests", f"{cfg['experiment_id']}.json")
    if mode == "dev":
        json.dump(manifest, open(manifest_path, "w", encoding="utf-8"), indent=1, default=float, ensure_ascii=False)
        _append_run(out_dir, manifest)
        return manifest
    manifest["integrity_record_sha256"] = gate["integrity_record_sha256"]
    manifest["reproduction_record_sha256"] = gate["reproduction_record_sha256"]
    os.replace(preds_tmp, preds_path)
    _publish(manifest_path, lambda p: json.dump(manifest, open(p, "w", encoding="utf-8"), indent=1, default=float,
                                                ensure_ascii=False))
    from .final_test import access
    with access.folder_lock(out_dir):              # runs.csv row and completion line in one short critical section
        _append_run(out_dir, manifest)
        access.append_line(gate["log"], {**gate["line"], "event": "completed", "time": access.now(),
                                         "manifest_sha256": sha256_file(manifest_path), "preds_sha256": preds_sha})
    return manifest


def _publish(path, write):
    """Write to `<path>.incomplete-<pid>`, then move into place with os.replace."""
    tmp = f"{path}.incomplete-{os.getpid()}"
    write(tmp)
    os.replace(tmp, path)


def _append_run(out_dir, m):
    v = m["metrics"].get("val") or m["metrics"].get("test_2026", {})
    row = {"experiment_id": m["experiment_id"], "mode": m["mode"],
           "family": m["config"]["family"], "candidate_id": m["config"]["candidate_id"], "encoding": m["encoding"],
           "strategy": m["config"]["strategy"], "target": m["config"]["target"], "sampling": m["config"]["sampling"],
           "technical_fallback": (m.get("technical_fallback") or {}).get("reason"),
           "config_hash": m["config_hash"], "data_sha256": m["data_sha256"][:16], "model_sha256": (m["model_sha256"] or "")[:16],
           "fingerprint": ((m.get("train_fingerprint") or {}).get("fingerprint_sha256") or "")[:16], "seed": m["seed_model"],
           "n_train_fit": m["n_train_fit"], "fit_seconds": m["fit_seconds"], "n_iter": m.get("n_iter"),
           "n_fit_warnings": len(m["fit_warnings"]),
           "eval_n": v.get("n"), "pos_rate": v.get("pos_rate"), "ap": v.get("ap"), "roc_auc": v.get("roc_auc"),
           "brier": v.get("brier"), "ece": v.get("ece"), "threshold": v.get("threshold"), "f1": v.get("f1"),
           "overfit_gap_ap": (m["metrics"].get("overfit_gap") or {}).get("ap"), "timestamp": m["timestamp"]}
    if tuple(row) != RUNS_COLUMNS:
        raise RuntimeError("run table row does not match RUNS_COLUMNS")
    path = _check_runs_table(out_dir)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    # A valid file whose last line has no line ending would get the new record glued to that line. Only the missing
    # ending is added; the existing bytes are never changed and no empty line is written.
    tail = b""
    if not new:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            tail = f.read(1)
    with open(path, "a", newline="", encoding="utf-8") as f:
        if tail == b"\r":
            f.write("\n")
        elif tail and tail != b"\n":
            f.write("\r\n")
        w = csv.DictWriter(f, fieldnames=list(RUNS_COLUMNS))
        if new:
            w.writeheader()
        w.writerow(row)


def _check_runs_table(out_dir):
    """Return the path of `runs.csv`; raise if an existing, non-empty file has another header.

    The file is never converted, rewritten or deleted: a run table written by an earlier version (for example with an
    `owner` column) stays as it is and the run must use a new output folder.
    """
    path = os.path.join(out_dir, "runs.csv")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return path
    with open(path, newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    if tuple(header) != RUNS_COLUMNS:
        pos = next((i for i, (a, b) in enumerate(zip(header, RUNS_COLUMNS)) if a != b),
                   min(len(header), len(RUNS_COLUMNS)))
        raise ValueError(f"{path} has a different column layout ({len(header)} columns, expected {len(RUNS_COLUMNS)}; "
                         f"first difference at column {pos + 1}). The file is not converted or overwritten: write this "
                         "run to a new output folder.")
    return path


def _final_test_gate(cfg, chash, data_path, out_dir, integrity_record, run_root):
    """Check everything that can be checked without a trace, then write the access line under the folder lock.

    Checked before the access line: B is valid; the final-test code equals B; D is sealed, belongs to B and every
    derived file still has its recorded hash; the config is in B's scope under this experiment_id; the threshold is a
    valid probability within 1e-12 of B; the test table is D's `test_table`; the model file has B's hash; the output
    folder's access log is consistent and has no line for this config (one run per config, whatever its state) and no
    other config under this experiment_id.
    """
    from .final_test import access, integrity as I
    if not integrity_record or not run_root:
        raise I.FinalTestIntegrityError("final_test requires the release integrity record and a run root with a sealed "
                                        "reproduction record (python -m src.final_test.setup)")
    record = I.load_integrity_record(integrity_record)
    I.verify_code(record, REPO_ROOT, I.FINAL_TEST_CODE)
    d, d_sha = I.verify_reproduction_record(run_root, record, REPO_ROOT)
    entry = I.scope_entry(record, chash)
    if entry["experiment_id"] != cfg["experiment_id"]:
        raise I.FinalTestIntegrityError(f"config {chash} is recorded as {entry['experiment_id']}, not "
                                        f"{cfg['experiment_id']}")
    for k in ("model_path", "frozen_threshold"):
        if k not in cfg:
            raise I.FinalTestIntegrityError(f"the final_test config lacks {k}")
    I.check_frozen_threshold(record, chash, cfg["frozen_threshold"])
    if sha256_file(data_path) != d["derived_files"]["test_table"]["sha256"]:
        raise I.FinalTestIntegrityError("the test file is not the 2026 test table of the reproduction record")
    model_sha = I.verify_model_file(record, chash, cfg["model_path"])
    log = os.path.join(out_dir, access.RUNNER_LOG)
    line = {"config_hash": chash, "experiment_id": cfg["experiment_id"], "integrity_record_sha256": record.sha256,
            "reproduction_record_sha256": d_sha}
    _check_final_test_folder(out_dir, log, line)
    with access.folder_lock(out_dir):
        _check_final_test_folder(out_dir, log, line)                       # again, under the lock
        access.append_line(log, {**line, "event": "access", "time": access.now(), "reproduction": True})
    return {"log": log, "line": line, "model_sha256": model_sha, "integrity_record_sha256": record.sha256,
            "reproduction_record_sha256": d_sha}


def _check_final_test_folder(out_dir, log, line):
    from .final_test import access, integrity as I
    states = access.runner_states(access.read_log(log, access.RUNNER_EVENTS), log, line["integrity_record_sha256"],
                                  line["reproduction_record_sha256"])
    runs = os.path.join(out_dir, "runs.csv")
    final_rows = []
    if os.path.exists(runs) and os.path.getsize(runs):
        final_rows = [r["config_hash"] for r in csv.DictReader(open(runs, newline="", encoding="utf-8"))
                      if r["mode"] == "final_test"]
    if not states and (final_rows or any(os.listdir(os.path.join(out_dir, d)) for d in ("preds", "manifests")
                                         if os.path.isdir(os.path.join(out_dir, d)))):
        raise I.FinalTestIntegrityError(f"{out_dir} has results but no access log (emptied or lost log); use a new "
                                        "output folder")
    done = {h for h, s in states.items() if s["state"] == "completed"}
    if not set(final_rows) <= done:
        raise I.FinalTestIntegrityError(f"{out_dir}/runs.csv has final_test rows without a completion line in the "
                                        "access log")
    if line["config_hash"] in states:
        raise I.FinalTestIntegrityError(f"final_test has already been started for config {line['config_hash']} "
                                        f"(state: {states[line['config_hash']]['state']}); one run per config")
    if any(s["experiment_id"] == line["experiment_id"] for s in states.values()):
        raise I.FinalTestIntegrityError(f"{line['experiment_id']} has already run with another config")


def _record_final_test_failure(gate, error):
    """After the access line a failure is documented; the access line stays and no result is published."""
    from .final_test import access
    try:
        with access.folder_lock(os.path.dirname(gate["log"])):
            access.append_line(gate["log"], {**gate["line"], "event": "failed", "time": access.now(),
                                             "error": f"{type(error).__name__}: {str(error)[:300]}"})
    except Exception as e:                                                # the original error is the one to report
        print(f"warning: the failure of {gate['line']['experiment_id']} could not be logged: {e}", file=sys.stderr)
