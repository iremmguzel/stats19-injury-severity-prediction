"""Met-excluded training table: only the Met training rows are removed (synthetic)."""
import pandas as pd
import pytest

from src.label_sensitivity.exclude_metropolitan_police_from_training import drop_met_train


def test_drops_only_train_met_rows():
    t = pd.DataFrame({"row_id": list("abcdef"), "split": ["train", "train", "val", "val", "seen_2025", "train"]})
    pf = pd.DataFrame({"row_id": list("abcdef"), "police_force": [1, 2, 1, 2, 1, 1]})
    out, n = drop_met_train(t, pf)
    assert n == 2 and list(out.row_id) == ["b", "c", "d", "e"]


def test_missing_police_force_raises():
    t = pd.DataFrame({"row_id": ["a", "b"], "split": ["train", "val"]})
    with pytest.raises(ValueError):
        drop_met_train(t, pd.DataFrame({"row_id": ["a"], "police_force": [1]}))
