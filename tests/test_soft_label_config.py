"""E4 SOFT config (S2): differs from the HARD run `E2_hgb_S2` only in the target; synthetic run, no real data."""
import json

from src.label_sensitivity.run import FP_EQUAL, check_fingerprints
from src.runner import run_experiment

SOFT = "configs/e4_label_sensitivity/E4_hgb_S2_soft.json"
HARD = "configs/e2_missing_data/E2_hgb_S2.json"


def test_soft_config_differs_only_in_target_and_id():
    s, h = json.load(open(SOFT, encoding="utf-8")), json.load(open(HARD, encoding="utf-8"))
    diff = {k for k in set(s) | set(h) if s.get(k) != h.get(k)}
    assert diff == {"experiment_id", "target"} and s["target"] == "y_soft" and s["sampling"] == "natural"


def test_soft_and_hard_pass_fingerprint_check_on_synthetic(tmp_path, table):
    data = tmp_path / "t.csv"
    table.to_csv(data, index=False)
    h = json.load(open(HARD, encoding="utf-8"))
    mh = run_experiment(h, str(data), str(tmp_path / "h"))
    ms = run_experiment(json.load(open(SOFT, encoding="utf-8")), str(data), str(tmp_path / "s"))
    assert ms["train_fingerprint"]["2_weight_scheme"] == "two_row_soft"
    pair = {"hard_dev": mh["preds_path"], "soft_dev": ms["preds_path"],
            "hard_manifest": str(tmp_path / "h" / "manifests" / f"{mh['experiment_id']}.json"),
            "soft_manifest": str(tmp_path / "s" / "manifests" / f"{ms['experiment_id']}.json")}
    r = check_fingerprints("main", pair, "reuse")
    assert r["status"] == "passed", r
    assert all(mh["train_fingerprint"][k] == ms["train_fingerprint"][k] for k in FP_EQUAL)
