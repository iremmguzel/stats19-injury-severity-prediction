"""E2 (missing data: S1, S2) and E3 (balancing: undersample, class_weight) runs. Only strategy or sampling differs from
the selected HGB configuration (hgb_ref.json); each config is written to configs/e2_missing_data or
configs/e3_class_balancing before its run.

Usage: python scripts/missing_data_and_balancing/train.py <repository root> <analytic table> <output folder> \
    <hgb_ref.json>"""
import json
import sys
import time

RUNS = [("e2_missing_data", "E2_hgb_S1", {"strategy": "S1"}),
        ("e2_missing_data", "E2_hgb_S2", {"strategy": "S2"}),
        ("e3_class_balancing", "E3_hgb_undersample", {"sampling": "undersample"}),
        ("e3_class_balancing", "E3_hgb_class_weight", {"sampling": "class_weight"})]


def main(repo, table, out, ref_path):
    sys.path.insert(0, repo)
    from src.runner import run_experiment
    ref = json.load(open(ref_path, encoding="utf-8"))
    for grp, eid, change in RUNS:
        cfg = {k: v for k, v in ref.items() if not k.startswith("_") and k != "owner"}
        cfg.update({"experiment_id": eid, **change})
        assert cfg["candidate_id"] == "hgb_lr005_l31" and cfg["family"] == "hgb" and cfg["target"] == "y_raw"
        json.dump(cfg, open(f"{repo}/configs/{grp}/{eid}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        t = time.time()
        m = run_experiment(cfg, table, out)
        print(eid, "ok", round(time.time() - t, 1), "s; fit", m["fit_seconds"], "s; warnings", len(m["fit_warnings"]),
              "; val AP", round(m["metrics"]["val"]["ap"], 4))


if __name__ == "__main__":
    main(*sys.argv[1:5])
