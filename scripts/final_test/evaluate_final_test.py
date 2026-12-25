"""Final test: evaluates the ten recorded models once on the 2026 test table in final_test mode (the Met-excluded E4
pair is run separately).

Each config comes from the release integrity record (B): experiment_id -> config hash -> config_path. The release config
file is loaded, its experiment_id and its config hash must be the ones recorded in B, and only then are `model_path`
(<models folder>/<experiment_id>.joblib) and the recorded `frozen_threshold` added. No archived manifest is read and
nothing is trained. The runner itself checks B, the sealed reproduction record (D), the test table of D, the model hash,
the threshold and the one-run-per-config rule.

Usage (from the repository root, after the setup flow has sealed the run root):
    python -m scripts.final_test.evaluate_final_test <release_integrity.json> <run_root> <models folder> <output folder>
Output: the runner's files in <output folder> and final_test_summary.json (one row of test metrics per model).
"""
import argparse
import json
import os
import sys

from src.final_test import integrity as I
from src.runner import FINAL_RUNTIME_KEYS, config_hash, run_experiment

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FINAL_TEST_RUNS = ["E1_dummy_prior", "E1_lr_baseline", "E1_dt_d8_l50", "E1_rf_ord_l20", "E1_hgb_lr005_l31",
                   "E2_hgb_S1", "E2_hgb_S2", "E3_hgb_undersample", "E3_hgb_class_weight", "E4_hgb_S2_soft"]
SUMMARY_FILE = "final_test_summary.json"
SUMMARY_METRICS = ("n", "ap", "brier", "roc_auc", "accuracy", "precision", "recall", "f1", "tp", "fp", "fn", "tn",
                   "threshold", "cal_slope", "ece")


def final_test_configs(record, models_dir, repo_root=REPO_ROOT, experiments=FINAL_TEST_RUNS):
    """{experiment_id: final-test config} from the release configs recorded in B. Stops on any mismatch."""
    by_eid = {e["experiment_id"]: h for h, e in record.scope.items()}   # B lists each experiment exactly once
    out = {}
    for eid in experiments:
        if eid not in by_eid:
            raise I.FinalTestIntegrityError(f"{eid} is not in the final-test scope of the release integrity record")
        chash = by_eid[eid]
        entry = record.scope[chash]
        path = os.path.join(repo_root, *entry["config_path"].split("/"))
        cfg, _ = I.load_strict_json(path, f"release config of {eid}")
        if not isinstance(cfg, dict) or cfg.get("experiment_id") != eid:
            raise I.FinalTestIntegrityError(f"{eid}: {entry['config_path']} is the config of "
                                            f"{cfg.get('experiment_id') if isinstance(cfg, dict) else None}")
        if set(cfg) & set(FINAL_RUNTIME_KEYS):
            raise I.FinalTestIntegrityError(f"{eid}: a release config must not contain {sorted(FINAL_RUNTIME_KEYS)}")
        if config_hash(cfg) != chash:
            raise I.FinalTestIntegrityError(f"{eid}: the config hash of {entry['config_path']} is {config_hash(cfg)}, "
                                            f"the release integrity record has {chash}")
        out[eid] = {**cfg, "model_path": os.path.join(models_dir, eid + ".joblib"),
                    "frozen_threshold": entry["frozen_threshold"]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Final test of the ten recorded models on the 2026 test table")
    ap.add_argument("integrity_record")
    ap.add_argument("run_root")
    ap.add_argument("models_dir")
    ap.add_argument("out")
    a = ap.parse_args(argv)
    record = I.load_integrity_record(a.integrity_record)
    configs = final_test_configs(record, a.models_dir)
    test_table = I.derived_path(a.run_root, "test_table")
    summary = []
    for eid, cfg in configs.items():
        r = run_experiment(cfg, test_table, a.out, mode="final_test", integrity_record=a.integrity_record,
                           run_root=a.run_root)
        t = r["metrics"]["test_2026"]
        summary.append({"experiment_id": eid, "config_hash": config_hash(cfg), **{k: t[k] for k in SUMMARY_METRICS},
                        "preds_sha256": r["preds_sha256"]})
        print(eid, "n", t["n"], flush=True)          # metrics go to the file, not to the screen
    with open(os.path.join(a.out, SUMMARY_FILE), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False, default=float)
    return 0


if __name__ == "__main__":
    sys.exit(main())
