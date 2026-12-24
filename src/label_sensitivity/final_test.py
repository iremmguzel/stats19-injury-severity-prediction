"""E4 on the 2026 test period: runs `analysis.analyze_label_sensitivity` for one pair and accepts its output only
after the post-checks. No model is trained and no analysis logic lives here.

    python -m src.label_sensitivity.final_test run <plan.json> --pair main --analysis-id main-1
    python -m src.label_sensitivity.final_test compare <bootstrap A.npz> <bootstrap B.npz>

Plan (JSON): {"integrity_record": <B>, "run_root": <run root with sealed D>, "out_dir": <E4 output folder>,
"pairs": {"main" | "met_excluded": {"hard_dev": <dev predictions>, "soft_dev": <dev predictions>,
"final_runs": {"hard": <runner final_test output folder>, "soft": <...>}}}}. The 2026 canonical table, the 2026
bootstrap file and the development canonical populations are D's files (setup steps S5, S8, S10).

Rules:
  - Both arms need a completed runner final-test run under the same B and D, and the pair needs verified development
    evidence in B; a pair with a missing arm (for example the Met-excluded pair without development manifests) stops
    before any access, the other pair is not affected.
  - Every analysis has its own analysis id and output folder `<out_dir>/<pair>/<analysis id>`; an existing folder is
    never overwritten. The analysis runs in `<id>.tmp` (created atomically, so two concurrent analyses cannot share it)
    and the E4 access log `<out_dir>/e4_2026_access.log` gets the access line before any value is read.
  - Post-checks before acceptance, on the written summary: exactly the three calibration entries of the pair
    (hard_platt, soft_platt, hard_intercept), no repeated key, finite coefficients within < 1e-12 of B with B's n,
    source and fit population, and the 2026 canonical table hash of D. Passed: the folder becomes `<id>` and the log
    gets `accepted`; otherwise `<id>.not_accepted` and `not_accepted`; an error after access gives `failed`. Every trace
    after access is kept. An end line closes only the access line written by the same call; a refusal before access
    changes neither the log nor the output folder.
  - Analysing the same verified predictions again needs a new analysis id; the runner is not run again. Model,
    threshold, cohort, pair and analysis settings cannot be changed here.
Interpretation is not done here.
"""
import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np
import pandas as pd

from ..config import EVAL_COHORT, SPLIT_TEST
from ..evaluation import bootstrap as bt
from ..final_test import access
from ..final_test import integrity as I
from . import analysis as e4

PLAN_KEYS = ("integrity_record", "run_root", "out_dir", "pairs")
PAIR_KEYS = ("hard_dev", "soft_dev", "final_runs")
CALIBRATION_KEYS = ("hard_platt", "soft_platt", "hard_intercept")


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_plan(path):
    plan, _ = I.load_strict_json(path, "E4 2026 plan")
    if not isinstance(plan, dict) or sorted(plan) != sorted(PLAN_KEYS):
        raise ValueError(f"the plan must have exactly the keys {PLAN_KEYS}")
    for name, p in plan["pairs"].items():
        if name not in I.E4_PAIRS or not isinstance(p, dict) or sorted(p) != sorted(PAIR_KEYS):
            raise ValueError(f"pairs.{name}: unknown pair or keys other than {PAIR_KEYS}")
        if sorted(p["final_runs"]) != ["hard", "soft"]:
            raise ValueError(f"pairs.{name}.final_runs needs exactly hard and soft")
    return plan


def build_bootstrap(canonical_test, out, B=None, seed=None):
    """Shared 2026 bootstrap file from the concordant_ibrs collisions of the canonical 2026 table (setup step S10).
    Only collision ids are read."""
    c = pd.read_parquet(canonical_test, columns=["collision_index", "split", "cohort"])
    if set(c["split"].unique()) != {SPLIT_TEST}:
        raise ValueError("the canonical 2026 table must contain only test_2026")
    coll = c.loc[c["cohort"] == EVAL_COHORT, "collision_index"].astype(str).to_numpy()
    kw = {k: v for k, v in (("B", B), ("seed", seed)) if v is not None}
    bs = bt.make_cluster_bootstrap(coll, **kw)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    bt.save_bootstrap(bs, out, extra_meta={"cell": "test_2026",
                                           "source": "concordant_ibrs collisions of the canonical 2026 table",
                                           "canonical_sha256": _sha(canonical_test)})
    meta = json.load(open(str(out) + ".json", encoding="utf-8"))
    return {"file": str(out), "npz_sha256": _sha(out), "B": meta["B"], "k": meta["k"], "seed": meta["seed"],
            "clusters_sha256": meta["clusters_sha256"]}


def compare_bootstraps(a, b):
    """Two independently generated bootstrap files must be identical (metadata, counts and collision order)."""
    za, zb = np.load(a), np.load(b)
    ma = json.load(open(str(a) + ".json", encoding="utf-8"))
    mb = json.load(open(str(b) + ".json", encoding="utf-8"))
    out = {k: ma.get(k) == mb.get(k) for k in ("B", "k", "seed", "clusters_sha256")}
    out["counts_equal"] = bool(np.array_equal(za["counts"], zb["counts"]))
    out["clusters_equal"] = bool(np.array_equal(za["clusters"].astype(str), zb["clusters"].astype(str)))
    out["identical"] = all(out.values())
    return out


def _load_summary(path):
    """Summary JSON with repeated keys refused at every level (NaN is parsed and judged where it matters)."""
    def pairs(items):
        out = {}
        for k, v in items:
            if k in out:
                raise ValueError(f"repeated key {k!r}")
            out[k] = v
        return out
    with open(path, encoding="utf-8") as f:
        return json.load(f, object_pairs_hook=pairs)


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def post_checks(summary_path, record, pair, canonical_sha256):
    """Checks of a written E4 2026 summary against B (calibration) and D (canonical table). Returns a dict with
    `problems` and `accepted`."""
    problems, cal_rows = [], {}
    try:
        summary = _load_summary(summary_path)
    except (OSError, ValueError) as e:
        return {"pair": pair, "problems": [f"summary not readable: {e}"], "calibration": {}, "accepted": False}
    if summary.get("experiment_ids") != I.E4_PAIRS[pair]:
        problems.append(f"experiment ids {summary.get('experiment_ids')} are not the pair {I.E4_PAIRS[pair]}")
    got = (summary.get("final_test") or {}).get("canonical_test_sha256")
    if got != canonical_sha256:
        problems.append("the 2026 canonical table hash differs from the reproduction record")
    cal = summary.get("calibration")
    if not isinstance(cal, dict):
        cal = {}
    missing = [k for k in CALIBRATION_KEYS if k not in cal]
    extra = sorted(set(cal) - set(CALIBRATION_KEYS))
    if missing or extra:
        problems.append(f"calibration entries: {len(set(cal) & set(CALIBRATION_KEYS))}/3 expected present, missing "
                        f"{missing}, extra {extra}")
    for key in CALIBRATION_KEYS:
        if key not in cal:
            continue
        e, ref = cal[key], record.data["e4_calibration"][pair][key]
        row = {"a": e.get("a") if isinstance(e, dict) else None, "b": e.get("b") if isinstance(e, dict) else None,
               "recorded_a": ref["a"], "recorded_b": ref["b"]}
        ok = isinstance(e, dict) and _finite(e.get("a")) and _finite(e.get("b"))
        if not ok:
            problems.append(f"{key}: coefficients missing, not numbers or not finite")
        else:
            row["abs_diff_a"], row["abs_diff_b"] = abs(e["a"] - ref["a"]), abs(e["b"] - ref["b"])
            if not (row["abs_diff_a"] < I.CALIBRATION_TOLERANCE and row["abs_diff_b"] < I.CALIBRATION_TOLERANCE):
                problems.append(f"{key}: coefficients differ from the release integrity record by "
                                f"{max(row['abs_diff_a'], row['abs_diff_b'])!r} (must be < {I.CALIBRATION_TOLERANCE})")
                ok = False
            for f in ("n", "source_sha256", "fit_population"):
                if e.get(f) != ref[f]:
                    problems.append(f"{key}: {f} differs from the release integrity record")
                    ok = False
            if e.get("arm") != ref["experiment_id"]:
                problems.append(f"{key}: fitted for {e.get('arm')}, recorded for {ref['experiment_id']}")
                ok = False
        row["ok"] = ok
        cal_rows[key] = row
    return {"pair": pair, "problems": problems, "calibration": cal_rows, "accepted": not problems}


def _end_line(log, analysis_id, pair, event, after=0, **extra):
    """End line of the analysis whose access line this call wrote: an access line of this analysis id and pair, at or
    after line `after` of the log, that has no end line yet. Returns False (and writes nothing) if there is none, for
    example when the analysis was refused before access because its id was already used by another pair."""
    with access.folder_lock(os.path.dirname(os.path.abspath(log))):
        lines = access.read_log(log, access.E4_EVENTS)
        ended = {l.get("analysis_id") for l in lines if l["event"] != "access"}
        start = [l for l in lines[after:] if l["event"] == "access" and l.get("analysis_id") == analysis_id
                 and l.get("pair") == pair and analysis_id not in ended]
        if not start:
            return False
        a = start[0]
        access.append_line(log, {"event": event, "analysis_id": analysis_id, "pair": a["pair"],
                                 "integrity_record_sha256": a["integrity_record_sha256"],
                                 "reproduction_record_sha256": a["reproduction_record_sha256"],
                                 "time": access.now(), **extra})
    return True


def run_pair(plan, pair, analysis_id):
    """One E4 2026 analysis of one pair. Returns (summary, post-check result, output folder)."""
    p = plan["pairs"][pair]
    eids = I.E4_PAIRS[pair]
    run_root = plan["run_root"]
    final_manifests = {arm: os.path.join(p["final_runs"][arm], "manifests", f"{eids[arm]}.json") for arm in eids}
    final_preds = {arm: os.path.join(p["final_runs"][arm], "preds", f"{eids[arm]}.csv") for arm in eids}
    pair_dir = os.path.join(plan["out_dir"], pair)
    final_dir = os.path.join(pair_dir, str(analysis_id))
    tmp = final_dir + ".tmp"
    if any(os.path.exists(final_dir + s) for s in ("", ".tmp", ".not_accepted")):
        raise I.FinalTestIntegrityError(f"output of analysis {analysis_id} already exists in {pair_dir}; an output is "
                                        "never overwritten: use a new analysis id")
    log = os.path.join(plan["out_dir"], access.E4_LOG)
    after = len(access.read_log(log, access.E4_EVENTS))   # lines before this call; only a later access line is ours
    os.makedirs(pair_dir, exist_ok=True)
    try:
        os.mkdir(tmp)                                    # atomic: of two analyses with this id only one gets here
    except FileExistsError:
        raise I.FinalTestIntegrityError(f"analysis {analysis_id} is already running in {pair_dir}") from None
    try:
        summary, cal_preds = e4.analyze_label_sensitivity(
            p["hard_dev"], p["soft_dev"], I.derived_path(run_root, "test_bootstrap_npz"), SPLIT_TEST,
            hard_eval=final_preds["hard"], soft_eval=final_preds["soft"], label=f"E4_{pair}",
            canonical=I.derived_path(run_root, "dev_canonical_populations"), integrity_record=plan["integrity_record"],
            run_root=run_root, pair=pair, final_manifests=final_manifests, access_log=log, analysis_id=analysis_id)
        stem = e4.write_outputs(summary, cal_preds, tmp)
        record = summary["final_test"]
        chk = post_checks(os.path.join(tmp, f"{stem}_summary.json"), I.load_integrity_record(plan["integrity_record"]),
                          pair, I.load_strict_json(os.path.join(run_root, I.REPRODUCTION_RECORD_FILE),
                                                   "reproduction record")[0]["derived_files"]["test_canonical"]["sha256"])
        chk["analysis_id"] = analysis_id
        with open(os.path.join(tmp, "post_checks.json"), "w", encoding="utf-8") as f:
            json.dump(chk, f, indent=1, ensure_ascii=False)
    except BaseException as e:
        if not _end_line(log, analysis_id, pair, "failed", after, error=f"{type(e).__name__}: {str(e)[:300]}"):
            os.rmdir(tmp)                                # refused before access: nothing was read, no trace is kept
        raise
    out = final_dir if chk["accepted"] else final_dir + ".not_accepted"
    os.rename(tmp, out)
    _end_line(log, analysis_id, pair, "accepted" if chk["accepted"] else "not_accepted", after, out_dir=out,
              access_time=record["access_time"])
    return summary, chk, out


def main(argv=None):
    ap = argparse.ArgumentParser(description="E4 on the 2026 test period")
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("plan")
    r.add_argument("--pair", choices=sorted(I.E4_PAIRS), required=True)
    r.add_argument("--analysis-id", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args(argv)
    if args.command == "compare":
        res = compare_bootstraps(args.a, args.b)
        print(json.dumps(res))
        return 0 if res["identical"] else 1
    try:
        _, chk, out = run_pair(load_plan(args.plan), args.pair, args.analysis_id)
    except (I.FinalTestIntegrityError, e4.LockError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{args.pair}: {'ACCEPTED' if chk['accepted'] else 'NOT ACCEPTED'} -> {out}")
    for p in chk["problems"]:
        print(f"  - {p}")
    return 0 if chk["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
