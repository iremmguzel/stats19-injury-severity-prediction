"""Synthetic release integrity records (B) for the final-test tests. Nothing here reads the archived records."""
import copy
import hashlib
import json
import os

from src.final_test import integrity as I

# Small synthetic development cohorts {year: (concordant_ibrs, concordant_non_ibrs, discordant)}.
SMALL_COHORTS = {2021: (120, 60, 40), 2022: (110, 50, 50), 2023: (130, 40, 60), 2024: (150, 30, 20),
                 2025: (140, 20, 30)}
SMALL_TWO_ROW_TRAIN = 90
# Release config folder of each experiment prefix (configs/<folder>/<experiment_id>.json).
CONFIG_FOLDER = {"E1": "e1_model_comparison", "E2": "e2_missing_data", "E3": "e3_class_balancing",
                 "E4": "e4_label_sensitivity", "E4C": "e4_label_sensitivity"}
SMALL_COHORTS_2026 = (400, 120, 90)


def _h(text, n=64):
    return hashlib.sha256(text.encode()).hexdigest()[:n]


def dev_counts(cohorts=SMALL_COHORTS):
    split = {2021: "train", 2022: "train", 2023: "train", 2024: "val", 2025: "seen_2025"}
    cells = {s: dict.fromkeys(I.COHORTS, 0) for s in I.DEV_SPLITS}
    for year, triple in cohorts.items():
        for k, n in zip(I.COHORTS, triple):
            cells[split[year]][k] += n
    by_split = {s: sum(c.values()) for s, c in cells.items()}
    return {"rows": sum(by_split.values()), "by_split": by_split, "by_split_cohort": cells}


def calibration_entry(eid, method, source):
    a, b = (0.83125, -0.4375) if method != "hard_intercept" else (0.125, 1.0)
    return {"experiment_id": eid, "a": a + len(eid) / 1024, "b": b, "n": 150, "fit_population": I.CALIBRATION_FIT_POPULATION,
            "source_sha256": source}


def record_data(code_root, raw_paths=None, cohorts=SMALL_COHORTS, missing_dev=()):
    """A valid B: synthetic scope, calibration and model hashes; real code hashes; raw hashes from `raw_paths`."""
    scope, models = {}, {}
    for i, eid in enumerate(I.FINAL_TEST_EXPERIMENTS):
        models[eid] = _h("model " + eid)
        folder = CONFIG_FOLDER[eid.split("_")[0]]
        scope[_h("config " + eid, 16)] = {"experiment_id": eid, "config_path": f"configs/{folder}/{eid}.json",
                                          "frozen_threshold": 0.1 + i / 64, "model_sha256": models[eid]}
    preds = {eid: _h("dev preds " + eid) for pair in I.E4_PAIRS.values() for eid in pair.values()}
    cal = {pair: {m: calibration_entry(arms[arm], m, preds[arms[arm]]) for m, arm in I.CALIBRATION_ARM.items()}
           for pair, arms in I.E4_PAIRS.items()}
    dev = {eid: ({"status": "missing_evidence", "reason": "no development manifest for this arm"} if eid in missing_dev
                 else {"status": "verified", "dev_model_sha256": models[eid], "dev_preds_sha256": preds[eid]})
           for eid in preds}
    code = {p: I.sha256_file(os.path.join(code_root, *p.split("/"))) for p in I.REQUIRED_CODE_FILES}
    if raw_paths is None:
        inputs = {"data_guide": _h("guide"), "raw_dev": {f: _h(f) for f in I.RAW_DEV_FILES},
                  "raw_2026": {f: _h(f) for f in I.RAW_2026_FILES}}
    else:
        inputs = {"data_guide": I.sha256_file(raw_paths[I.DATA_GUIDE_INPUT]),
                  "raw_dev": {f: I.sha256_file(raw_paths[f"raw_dev/{f}"]) for f in I.RAW_DEV_FILES},
                  "raw_2026": {f: I.sha256_file(raw_paths[f"raw_2026/{f}"]) for f in I.RAW_2026_FILES}}
    return {"schema": I.INTEGRITY_SCHEMA, "final_test_scope": scope, "e4_calibration": cal,
            "e4_development_inputs": dev, "code_sha256": code, "inputs": inputs,
            "derived_files": {k: {"status": I.COMPUTED} for k in I.DERIVED_FILES},
            "dev_counts": dev_counts(cohorts), "bootstrap_2026": {"B": 1000, "seed": 20261128}}


def write_record(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=1)
    return str(path)


def mutated(data, fn):
    d = copy.deepcopy(data)
    fn(d)
    return d


# --- A complete synthetic release example (setup -> development runs -> B -> setup -> final-test runs) ---------------

E4_ARM_CONFIGS = {   # small decision trees stand in for the recorded models; only the experiment ids are the study's
    "E2_hgb_S2": {"family": "dt", "candidate_id": "dt_d8_l50"},
    "E4_hgb_S2_soft": {"family": "dt", "candidate_id": "dt_d8_l50", "target": "y_soft"},
    "E4C_hgb_S2_hard": {"family": "dt", "candidate_id": "dt_d12_l50"},
    "E4C_hgb_S2_soft": {"family": "dt", "candidate_id": "dt_d12_l50", "target": "y_soft"},
}


def build_release_example(base, raw_paths, guide, raw_dev, raw_2026, code_root, missing_dev=(), run_final=True):
    """Build B and a sealed run root the way the release is meant to be used, on synthetic data.

    The development runs need a development table, and B needs their model and prediction hashes, so setup runs twice:
    once to get the development table (that run root is then discarded) and once under the final B. The S1-S5 files are
    byte-identical in both runs. Calibration references in B are fitted with the study's own function on the
    development predictions (in the real B they come from the original E4 run manifest).
    The caller must have patched the label step's production counts (see test_final_test_setup.py)."""
    import pandas as pd
    from src.label_sensitivity import analysis as e4
    from src.calibration.recalibration import fit_for_arm
    from src.final_test import setup as S
    from src.runner import config_hash, run_experiment

    S.run_setup(write_record(os.path.join(base, "b0.json"), record_data(code_root, raw_paths)), os.path.join(base, "run0"),
                guide, raw_dev, raw_2026, code_root=code_root)
    dev_table = I.derived_path(os.path.join(base, "run0"), "dev_analytic_table")
    dev, final_cfg = {}, {}
    for eid, cfg in E4_ARM_CONFIGS.items():
        dev[eid] = run_experiment({"experiment_id": eid, **cfg}, dev_table, os.path.join(base, "dev"))
        final_cfg[eid] = {"strategy": "S0", "target": "y_raw", "sampling": "natural", "experiment_id": eid, **cfg,
                          "model_path": dev[eid]["model_path"], "frozen_threshold": dev[eid]["metrics"]["val"]["threshold"]}
    data = record_data(code_root, raw_paths, missing_dev=missing_dev)
    for eid in E4_ARM_CONFIGS:
        old = next(h for h, e in data["final_test_scope"].items() if e["experiment_id"] == eid)
        entry = data["final_test_scope"].pop(old)
        entry.update(frozen_threshold=final_cfg[eid]["frozen_threshold"], model_sha256=dev[eid]["model_sha256"])
        data["final_test_scope"][config_hash(final_cfg[eid])] = entry
        if eid not in missing_dev:
            data["e4_development_inputs"][eid] = {"status": "verified", "dev_model_sha256": dev[eid]["model_sha256"],
                                                  "dev_preds_sha256": dev[eid]["preds_sha256"]}
    for pair, arms in I.E4_PAIRS.items():
        for method, arm in I.CALIBRATION_ARM.items():
            eid = arms[arm]
            preds = pd.read_csv(os.path.join(base, "dev", "preds", f"{eid}.csv"))
            fit = fit_for_arm(e4.eval_rows(preds, "val"), method.split("_")[1], dev[eid]["preds_sha256"], eid)
            data["e4_calibration"][pair][method] = {"experiment_id": eid, "a": fit["a"], "b": fit["b"], "n": fit["n"],
                                                    "fit_population": fit["fit_population"],
                                                    "source_sha256": fit["source_sha256"]}
    record = write_record(os.path.join(base, "integrity", "release_integrity.json"), data)
    run_root = os.path.join(base, "run")
    S.run_setup(record, run_root, guide, raw_dev, raw_2026, code_root=code_root)
    test_table = I.derived_path(run_root, "test_table")
    if run_final:
        for eid in E4_ARM_CONFIGS:
            run_experiment(final_cfg[eid], test_table, os.path.join(base, "final"), mode="final_test",
                           integrity_record=record, run_root=run_root)
    return {"base": base, "record": record, "run_root": run_root, "test_table": test_table, "dev": dev,
            "final_cfg": final_cfg, "final_dir": os.path.join(base, "final"),
            "dev_preds": {eid: os.path.join(base, "dev", "preds", f"{eid}.csv") for eid in E4_ARM_CONFIGS}}


def e4_plan(example, out_dir, pairs=("main", "met_excluded")):
    return {"integrity_record": example["record"], "run_root": example["run_root"], "out_dir": str(out_dir),
            "pairs": {p: {"hard_dev": example["dev_preds"][I.E4_PAIRS[p]["hard"]],
                          "soft_dev": example["dev_preds"][I.E4_PAIRS[p]["soft"]],
                          "final_runs": {"hard": example["final_dir"], "soft": example["final_dir"]}} for p in pairs}}
