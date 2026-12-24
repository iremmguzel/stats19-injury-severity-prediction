"""Permutation importance of the E4 HARD/SOFT pair (src/label_sensitivity/explainability.py); synthetic data, test fits
only."""
import json

import pytest

from src.label_sensitivity import explainability as X
from src.config import EVAL_COHORT, FEATURES
from src.runner import run_experiment
from src.xai import permutation as px


@pytest.fixture(scope="module")
def pair(tmp_path_factory, table):
    d = tmp_path_factory.mktemp("e4xai")
    data = d / "t.csv"
    table.to_csv(data, index=False)
    base = json.load(open("configs/e4_label_sensitivity/E4_hgb_S2_soft.json", encoding="utf-8"))
    mh = run_experiment({**base, "experiment_id": "H", "target": "y_raw"}, str(data), str(d / "o"))
    ms = run_experiment({**base, "experiment_id": "S"}, str(data), str(d / "o"))
    ex = px.sample_eval_rows(table[(table.split == "val") & (table.cohort == EVAL_COHORT)]).reset_index(drop=True)
    idx, meta = px.make_perm_indices(ex, px.define_groups(FEATURES), R=2)
    px.save_perm_indices(idx, meta, d / "perm.npz")
    return mh, ms, data, d / "perm.npz"


def test_pair_outputs_two_metrics_two_arms(pair):
    mh, ms, data, perm = pair
    raw, summ, comp, info = X.run_pair(mh, ms, table=str(data), perm=str(perm))
    assert set(summ.arm) == {"hard", "soft"} and set(summ.metric) == {"ap", "brier"}
    assert set(comp.metric) == {"ap", "brier"} and info["R"] == 2
    assert raw.groupby(["arm", "metric"]).size().nunique() == 1


def test_model_sha_mismatch_rejected(pair):
    mh, ms, data, perm = pair
    with pytest.raises(ValueError, match="SHA"):
        X.run_pair({**mh, "model_sha256": "0" * 64}, ms, table=str(data), perm=str(perm))
