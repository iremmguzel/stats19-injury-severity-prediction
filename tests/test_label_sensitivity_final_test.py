"""E4 2026 entry (src/label_sensitivity/final_test.py): plan format, the shared bootstrap file and its exact comparison.
Synthetic.
The analysis under the release integrity and reproduction records is tested in tests/test_final_test_runs.py."""
import json

import pandas as pd
import pytest

from src.label_sensitivity import final_test as R


def _canonical(path, n=60):
    pd.DataFrame({"row_id": range(n), "collision_index": [f"c{i // 2}" for i in range(n)], "split": "test_2026",
                  "cohort": ["concordant_ibrs", "discordant"] * (n // 2), "y_raw": [0, 1] * (n // 2)}).to_parquet(path)
    return str(path)


def test_bootstrap_is_reproducible_and_compared_exactly(tmp_path):
    canon = _canonical(tmp_path / "c.parquet")
    a = R.build_bootstrap(canon, tmp_path / "a.npz", B=50, seed=20261128)
    R.build_bootstrap(canon, tmp_path / "b.npz", B=50, seed=20261128)
    R.build_bootstrap(canon, tmp_path / "c.npz", B=50, seed=1)
    assert a["k"] == 30                                  # concordant_ibrs collisions only
    assert R.compare_bootstraps(tmp_path / "a.npz", tmp_path / "b.npz")["identical"]
    assert not R.compare_bootstraps(tmp_path / "a.npz", tmp_path / "c.npz")["identical"]
    assert R.main(["compare", str(tmp_path / "a.npz"), str(tmp_path / "b.npz")]) == 0
    assert R.main(["compare", str(tmp_path / "a.npz"), str(tmp_path / "c.npz")]) == 1


def test_bootstrap_refuses_rows_outside_2026(tmp_path):
    canon = _canonical(tmp_path / "c.parquet")
    pd.read_parquet(canon).assign(split="val").to_parquet(canon)
    with pytest.raises(ValueError, match="only test_2026"):
        R.build_bootstrap(canon, tmp_path / "a.npz", B=10)


PAIR = {"hard_dev": "h.csv", "soft_dev": "s.csv", "final_runs": {"hard": "f", "soft": "f"}}


@pytest.mark.parametrize("plan, ok", [
    ({"integrity_record": "b", "run_root": "r", "out_dir": "o", "pairs": {"main": PAIR}}, True),
    ({"integrity_record": "b", "run_root": "r", "out_dir": "o", "pairs": {"main": PAIR}, "lock": "x"}, False),
    ({"integrity_record": "b", "run_root": "r", "out_dir": "o", "pairs": {"ana": PAIR}}, False),
    ({"integrity_record": "b", "run_root": "r", "out_dir": "o",
      "pairs": {"main": {**PAIR, "final_runs": {"hard": "f"}}}}, False),
])
def test_plan_keys_are_exact(tmp_path, plan, ok):
    p = tmp_path / "plan.json"
    p.write_text(json.dumps(plan), encoding="utf-8")
    if ok:
        assert R.load_plan(p)["pairs"]["main"] == PAIR
    else:
        with pytest.raises(ValueError):
            R.load_plan(p)
