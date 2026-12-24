"""Run the four E1 logistic regression candidates and summarize convergence and fit warnings.

Run (`run_plan`): the four LR configs listed in the run plan are run through the experiment runner in
simplicity order. A technical fallback (lbfgs) is opened only by these triggers in the first attempt:
  - MemoryError -> "memory_error"; numpy LinAlgError or FloatingPointError -> "numerical_error";
  - the attempt finished but `convergence.converged` is false -> "non_convergence".
Validation performance (AP) is never a trigger, and scikit-learn's internal switch from newton-cholesky to
lbfgs is recorded but does not open a fallback. The fallback run uses the same config plus
`technical_fallback` and the experiment id `<experiment_id>__fallback_lbfgs`, and is tried at most once per
candidate. If it also fails, there is no further attempt and the candidate has no reportable result.
The run log (`lr_run_log.jsonl`) records every attempt that finished and every attempt stopped by one of
the technical errors above. An attempt stopped that way usually leaves no manifest, but the error can also
occur after the runner has written the manifest (for example while appending to runs.csv); the summary
then reports the manifest as an inconsistency. Any other exception is raised at once and is not logged.

Preconditions (`check_run_preconditions`): a real run requires that the SHA-256 of the data file equals
`data_sha256` in the plan. `synthetic=True` is for tests and dry runs only: it refuses the registered real
table and marks every record as synthetic. This module does not select a candidate; selection is done
from its outputs by the simplicity rule.

Summary (`summarize`): one row per attempt (first attempt and fallback run are separate rows, with
`role`, `counts_as_candidate_fit` and `reported`), the convergence fields of `convergence_record`, the
runner's `fit_warnings` and a separate table with one row per warning. Before any run is marked as
reported, every run-log record is checked against its manifest (`_record_problems`): a completed attempt
needs an LR dev manifest whose file name, `experiment_id` and `config.experiment_id` match the log, whose
candidate (`config.candidate_id`, `candidate.id`) matches the log, whose `config_hash` matches the log and
the hash recomputed from the manifest config, and whose role, `technical_fallback` and convergence agree
with the log; an attempt that ended with an error must carry a recognised technical reason and must have
no manifest; an experiment id may appear only once. A candidate with an inconsistent record is not
reported at all, so a different run is never reported in its place. These checks test the run log and
the manifests against each other; they cannot detect a run whose log and manifest are wrong in the same
way. Inconsistencies, a candidate without exactly one first attempt, a fallback run after a successful
first attempt, no reportable run, a wrong number of candidates and LR manifests missing from the run log
are listed under `attention`.

Usage:
  python -m src.analysis.run_logistic_regression run configs/run_plans/logistic_regression_plan.json
  python -m src.analysis.run_logistic_regression summarize <output_dir> [--dest <folder>]
"""
import argparse
import collections
import datetime
import json
import os
import sys

import numpy as np
import pandas as pd

from ..models import lr
from ..runner import config_hash, run_experiment, sha256_file

FALLBACK_SUFFIX = "__fallback_lbfgs"
LOG_NAME = "lr_run_log.jsonl"
N_CANDIDATES = 4
REASONS = {MemoryError: "memory_error", np.linalg.LinAlgError: "numerical_error", FloatingPointError: "numerical_error"}
SYNTHETIC_NOTE = "SYNTHETIC: not real data; cannot be used as a result"


class PlanError(RuntimeError):
    """The run plan is invalid or a run precondition (data identity, existing outputs) is not met."""


def load_plan(path, root="."):
    plan = json.load(open(path, encoding="utf-8"))
    for k in ("data", "data_sha256", "output_dir", "configs"):
        if k not in plan:
            raise PlanError(f"plan is missing '{k}'")
    cfgs = [json.load(open(os.path.join(root, p), encoding="utf-8")) for p in plan["configs"]]
    if len(cfgs) != N_CANDIDATES or any(c.get("family") != "lr" for c in cfgs):
        raise PlanError(f"the plan must list {N_CANDIDATES} LR configs")
    order = [c["id"] for c in sorted(lr.CANDIDATES, key=lambda c: c["simplicity_rank"])]
    if [c["candidate_id"] for c in cfgs] != order:
        raise PlanError(f"configs must follow the simplicity order: {order}")
    if any(c.get("technical_fallback") for c in cfgs):
        raise PlanError("plan configs must not contain technical_fallback; a fallback run is opened only by a trigger")
    plan["_cfgs"] = cfgs
    return plan


def check_run_preconditions(plan, data_path, synthetic=False):
    """Check the identity of the data file; return its SHA-256.

    A real run requires the SHA-256 registered in the plan. In synthetic mode the registered real table is refused.
    """
    sha = sha256_file(data_path)
    if synthetic:
        if sha == plan["data_sha256"]:
            raise PlanError("synthetic mode cannot use the registered real analysis table")
        return sha
    if sha != plan["data_sha256"]:
        raise PlanError(f"data hash does not match the plan ({sha[:12]}..., expected {plan['data_sha256'][:12]}...)")
    return sha


def _log(out_dir, rec):
    with open(os.path.join(out_dir, LOG_NAME), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def _attempt(cfg, data_path, out_dir, role, synthetic, runner=None):
    """Run and log one attempt. Returns (manifest or None, fallback reason or None)."""
    runner = runner or run_experiment
    rec = {"experiment_id": cfg["experiment_id"], "candidate_id": cfg["candidate_id"], "role": role,
           "technical_fallback": cfg.get("technical_fallback"), "synthetic": bool(synthetic),
           "time": datetime.datetime.now().isoformat(timespec="seconds")}
    try:
        m = runner(cfg, data_path, out_dir)
    except tuple(REASONS) as e:
        reason = next(r for t, r in REASONS.items() if isinstance(e, t))
        _log(out_dir, {**rec, "status": "error", "error": f"{type(e).__name__}: {str(e)[:300]}", "fallback_reason": reason})
        return None, reason
    conv = m.get("convergence") or {}
    reason = None if conv.get("converged") else "non_convergence"
    _log(out_dir, {**rec, "status": "completed", "converged": conv.get("converged"), "n_iter": conv.get("n_iter"),
                   "internal_fallback": conv.get("internal_fallback"), "config_hash": m["config_hash"],
                   "fallback_reason": reason})
    return m, reason


def run_plan(plan, data_path=None, out_dir=None, synthetic=False, root=".", runner=None):
    """Run the four candidates in order, with at most one technical fallback per candidate.

    Returns one status entry per candidate.
    """
    data_path = data_path or os.path.join(root, plan["data"])
    out_dir = out_dir or os.path.join(root, plan["output_dir"])
    check_run_preconditions(plan, data_path, synthetic)
    os.makedirs(out_dir, exist_ok=True)
    done = {c["experiment_id"] for c in plan["_cfgs"]} | {c["experiment_id"] + FALLBACK_SUFFIX for c in plan["_cfgs"]}
    clash = [e for e in done if os.path.exists(os.path.join(out_dir, "manifests", f"{e}.json"))]
    if clash:
        raise PlanError(f"manifests for these runs already exist in the output folder (no refit): {sorted(clash)}")
    status = []
    for cfg in plan["_cfgs"]:
        m, reason = _attempt(cfg, data_path, out_dir, "first_attempt", synthetic, runner)
        st = {"candidate_id": cfg["candidate_id"], "experiment_id": cfg["experiment_id"], "fallback_reason": reason,
              "reported": cfg["experiment_id"] if reason is None else None,
              "status": "completed" if reason is None else None}
        if reason is not None:
            fb = {**cfg, "experiment_id": cfg["experiment_id"] + FALLBACK_SUFFIX,
                  "technical_fallback": {"solver": "lbfgs", "reason": reason}}
            fb_manifest, fb_reason = _attempt(fb, data_path, out_dir, "fallback_run", synthetic, runner)
            if fb_reason is None:
                st.update(reported=fb["experiment_id"], status="completed_with_fallback")
            else:
                st.update(status="attention", fallback_failure_reason=fb_reason)
        status.append(st)
    return status


# --- summary -------------------------------------------------------------------------------------------------------------

def _manifests(out_dir):
    """LR dev manifests keyed by file name (the runner writes `manifests/<experiment_id>.json`).

    Keying by file name means two manifests with the same experiment_id cannot overwrite each other; a file
    whose name differs from its experiment_id is reported by `_record_problems` or as unlogged.
    """
    d = os.path.join(out_dir, "manifests")
    out = {}
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.endswith(".json"):
            m = json.load(open(os.path.join(d, f), encoding="utf-8"))
            if (m.get("config") or {}).get("family") == "lr" and m.get("mode") == "dev":
                out[f[:-len(".json")]] = m
    return out


def _log_records(out_dir):
    p = os.path.join(out_dir, LOG_NAME)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []


LOG_KEYS = ("experiment_id", "candidate_id", "role", "status", "technical_fallback", "fallback_reason")
COMPLETED_LOG_KEYS = ("converged", "config_hash")
MANIFEST_KEYS = ("experiment_id", "config", "config_hash", "candidate", "technical_fallback", "convergence")


def _record_problems(rec, m):
    """Check one run-log record against its manifest (None if there is none). Returns a list of problems."""
    p = [f"run log record is missing '{k}'" for k in LOG_KEYS if k not in rec]
    eid, role, status, tf = rec.get("experiment_id"), rec.get("role"), rec.get("status"), rec.get("technical_fallback")
    is_fb_id = isinstance(eid, str) and eid.endswith(FALLBACK_SUFFIX)
    if role == "first_attempt":
        if is_fb_id or tf is not None:
            p.append("first attempt with a fallback experiment id or a technical_fallback")
    elif role == "fallback_run":
        if not is_fb_id or not isinstance(tf, dict) or tf.get("solver") != "lbfgs" \
                or tf.get("reason") not in lr.TECHNICAL_REASONS:
            p.append("fallback run without the fallback id suffix or a valid technical_fallback")
    else:
        p.append(f"unknown role {role!r}")
    if status == "error":
        if rec.get("fallback_reason") not in set(REASONS.values()):
            p.append(f"attempt ended with an error but has no recognised technical reason ({rec.get('fallback_reason')!r})")
        if m is not None:
            p.append("a manifest exists although the attempt ended with an error")
        return p
    if status != "completed":
        return p + [f"unknown status {status!r}"]
    p += [f"run log record is missing '{k}'" for k in COMPLETED_LOG_KEYS if k not in rec]
    if m is None:
        return p + ["completed in the run log but there is no LR dev manifest for it"]
    p += [f"manifest is missing '{k}'" for k in MANIFEST_KEYS if k not in m]
    cfg = m.get("config") or {}
    if not (m.get("experiment_id") == cfg.get("experiment_id") == eid):
        p.append(f"experiment_id differs: run log and file name {eid!r}, manifest {m.get('experiment_id')!r}, "
                 f"manifest config {cfg.get('experiment_id')!r}")
    cand = (m.get("candidate") or {}).get("id")
    if not (rec.get("candidate_id") == cfg.get("candidate_id") == cand):
        p.append(f"candidate differs: run log {rec.get('candidate_id')!r}, manifest config {cfg.get('candidate_id')!r}, "
                 f"manifest candidate {cand!r}")
    h = m.get("config_hash")
    if h is None or rec.get("config_hash") != h or config_hash(cfg) != h:
        p.append(f"config_hash differs: run log {rec.get('config_hash')!r}, manifest {h!r}, "
                 f"recomputed from the manifest config {config_hash(cfg)!r}")
    if not (tf == m.get("technical_fallback") == cfg.get("technical_fallback")):
        p.append("technical_fallback differs between run log, manifest and manifest config")
    converged = (m.get("convergence") or {}).get("converged")
    if not isinstance(converged, bool):
        p.append("manifest has no convergence result")
    elif rec.get("converged") != converged or rec.get("fallback_reason") != (None if converged else "non_convergence"):
        p.append("convergence and fallback reason in the run log do not match the manifest")
    return p


def summarize(out_dir):
    """Return (attempt table, warning table, checks). One row per attempt."""
    ms, logs = _manifests(out_dir), _log_records(out_dir)
    rows, warns = [], []
    seen = set()
    problems, inconsistent = [], set()                                  # inconsistent candidates are never reported
    counts = collections.Counter(rec.get("experiment_id") for rec in logs)
    for rec in logs:
        eid = rec.get("experiment_id")
        m = ms.get(eid)
        found = _record_problems(rec, m)
        if counts[eid] > 1 and eid not in seen:                          # reported once per experiment id
            found.append(f"appears {counts[eid]} times in the run log")
        seen.add(eid)
        if found:
            problems += [f"{eid}: {x}" for x in found]
            mcfg = (m or {}).get("config") or {}
            inconsistent |= {rec.get("candidate_id"), mcfg.get("candidate_id"), ((m or {}).get("candidate") or {}).get("id")}
        conv = (m or {}).get("convergence") or {}
        val = ((m or {}).get("metrics") or {}).get("val") or {}
        fw = (m or {}).get("fit_warnings") or []
        tf = rec.get("technical_fallback")
        tf = tf if isinstance(tf, dict) else {}
        rows.append({
            "experiment_id": eid, "candidate_id": rec.get("candidate_id"), "role": rec.get("role"),
            "status": rec.get("status"),
            "error": rec.get("error"), "fallback_reason": rec.get("fallback_reason"),
            "technical_fallback": tf.get("reason"), "C": conv.get("C"),
            "solver_requested": conv.get("solver_requested"), "solver_used": conv.get("solver_used"),
            "internal_fallback": conv.get("internal_fallback"), "n_iter": conv.get("n_iter"), "max_iter": conv.get("max_iter"),
            "converged": conv.get("converged"), "convergence_warnings": conv.get("convergence_warnings"),
            "n_fit_warnings": len(fw), "fit_warning_categories": ";".join(sorted({w["category"] for w in fw})),
            "fit_seconds": (m or {}).get("fit_seconds"), "val_ap": val.get("ap"), "val_brier": val.get("brier"),
            "overfit_gap_ap": (((m or {}).get("metrics") or {}).get("overfit_gap") or {}).get("ap"),
            "config_hash": (m or {}).get("config_hash"), "model_sha256": ((m or {}).get("model_sha256") or "")[:16],
            "counts_as_candidate_fit": rec.get("role") == "first_attempt", "synthetic": rec.get("synthetic", False)})
        for i, w in enumerate(fw):
            warns.append({"experiment_id": eid, "role": rec.get("role"), "order": i + 1, "source": "runner.fit_warnings",
                          "category": w["category"], "message": w["message"]})
    orphan = sorted(set(ms) - seen)
    df = pd.DataFrame(rows)
    checks = {"unlogged_manifests": orphan, "candidates": [], "candidate_fits": 0, "fallback_runs": 0,
              "attention": list(problems)}
    if len(df):
        df["reported"] = False
        for cid, g in df.groupby("candidate_id", sort=False):
            first = g[g.role == "first_attempt"]
            fb = g[g.role == "fallback_run"]
            if len(first) != 1 or len(fb) > 1:
                checks["attention"].append(f"{cid}: {len(first)} first attempts and {len(fb)} fallback runs "
                                           "(expected exactly 1 and at most 1)")
                continue
            checks["candidates"].append(cid)
            ok_first = first.iloc[0]["status"] == "completed" and pd.isna(first.iloc[0]["fallback_reason"])
            ok_fb = len(fb) == 1 and fb.iloc[0]["status"] == "completed" and pd.isna(fb.iloc[0]["fallback_reason"])
            if ok_first and len(fb):
                checks["attention"].append(f"{cid}: fallback run present although the first attempt succeeded")
            if len(fb) and (fb.iloc[0]["experiment_id"] != f"{first.iloc[0]['experiment_id']}{FALLBACK_SUFFIX}"
                            or fb.iloc[0]["technical_fallback"] != first.iloc[0]["fallback_reason"]):
                checks["attention"].append(f"{cid}: the fallback run does not match the first attempt's experiment id "
                                           "and fallback reason")
                inconsistent.add(cid)
            if cid in inconsistent:
                checks["attention"].append(f"{cid}: not reported because its run records are inconsistent")
                continue
            rep = first.index[0] if ok_first else (fb.index[0] if ok_fb else None)
            if rep is None:
                why = "the fallback run also failed" if len(fb) else "the first attempt failed and there is no fallback run"
                checks["attention"].append(f"{cid}: no reportable run ({why}; "
                                           "a decision is required before any result is reported)")
            else:
                df.loc[rep, "reported"] = True
        checks["candidate_fits"] = int(df["counts_as_candidate_fit"].sum())
        checks["fallback_runs"] = int((df["role"] == "fallback_run").sum())
        checks["attempts"] = int(len(df))                             # attempts actually made, fallback runs included
        checks["failed_attempts"] = int((df["status"] == "error").sum())
    if len(checks["candidates"]) != N_CANDIDATES:
        checks["attention"].append(f"{len(checks['candidates'])} candidates found, expected {N_CANDIDATES}")
    if orphan:
        checks["attention"].append(f"LR manifests not in the run log: {orphan}")
    checks["synthetic"] = bool(len(df) and df["synthetic"].any())
    return df, pd.DataFrame(warns, columns=["experiment_id", "role", "order", "source", "category", "message"]), checks


def write_summary(out_dir, dest=None):
    dest = dest or out_dir
    os.makedirs(dest, exist_ok=True)
    df, warns, checks = summarize(out_dir)
    df.to_csv(os.path.join(dest, "lr_convergence_summary.csv"), index=False)
    warns.to_csv(os.path.join(dest, "lr_fit_warnings.csv"), index=False)
    json.dump(checks, open(os.path.join(dest, "lr_run_checks.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    cols = ["experiment_id", "role", "status", "technical_fallback", "C", "solver_used", "n_iter", "converged",
            "convergence_warnings", "n_fit_warnings", "fit_seconds", "val_ap", "counts_as_candidate_fit", "reported"]
    lines = ["# Logistic regression (E1): convergence and fit-warning summary", ""]
    if checks["synthetic"]:
        lines += [f"**{SYNTHETIC_NOTE}**", ""]
    lines += [f"Planned LR candidates: {N_CANDIDATES}; candidate fits (first attempts): {checks['candidate_fits']}; "
              f"attempts: {checks.get('attempts', 0)} (ended with an error: {checks.get('failed_attempts', 0)}); "
              f"technical fallback runs: {checks['fallback_runs']} (not candidate fits); fit warnings: {len(warns)}", ""]
    if len(df):
        t = df[[c for c in cols if c in df]].astype(object).where(df[[c for c in cols if c in df]].notna(), "")
        lines += ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
        lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]
    lines += ["", "Attention: " + ("; ".join(checks["attention"]) if checks["attention"] else "none")]
    open(os.path.join(dest, "lr_convergence_summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return df, warns, checks


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the E1 logistic regression candidates and summarize convergence")
    sub = ap.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run", help="run the four candidates of a run plan")
    run_cmd.add_argument("plan")
    summary_cmd = sub.add_parser("summarize", help="write the convergence summary of an output folder")
    summary_cmd.add_argument("output_dir")
    summary_cmd.add_argument("--dest", help="folder for the summary files (default: output_dir)")
    a = ap.parse_args(argv)
    if a.command == "run":
        plan = load_plan(a.plan)
        st = run_plan(plan)
        _, _, checks = write_summary(os.path.join(".", plan["output_dir"]))
        print(json.dumps(st, indent=1, ensure_ascii=False))
        if checks["attention"]:
            print("attention: " + "; ".join(checks["attention"]), file=sys.stderr)
        # Non-zero if a candidate has no reportable run or the written summary lists any problem.
        return 1 if any(s["status"] == "attention" for s in st) or checks["attention"] else 0
    _, _, checks = write_summary(a.output_dir, a.dest)
    print(json.dumps(checks, indent=1, ensure_ascii=False))
    return 1 if checks["attention"] else 0


if __name__ == "__main__":
    sys.exit(main())
