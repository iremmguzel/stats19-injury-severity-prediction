"""Invalid severity filter of the 2026 base table (setup step S7), synthetic data."""
import subprocess
import sys

import pandas as pd
import pytest

from src.final_test import filter_invalid_severity_2026 as F


def _base():
    return pd.DataFrame({"row_id": ["a", "b", "c", "d"], "casualty_severity": [3, -1, 2, 1], "x": [1.0, 2.0, 3.0, 4.0]})


def test_drops_only_minus_one_and_keeps_order():
    kept, dropped = F.filter_invalid(_base())
    assert list(kept.row_id) == ["a", "c", "d"] and dropped == ["b"] and list(kept.columns) == ["row_id", "casualty_severity", "x"]


def test_other_invalid_code_stops():
    b = _base(); b.loc[0, "casualty_severity"] = 9
    with pytest.raises(ValueError, match="covers only -1"):
        F.filter_invalid(b)


def test_the_filter_has_no_command_line_outside_the_setup_flow(tmp_path):
    p = tmp_path / "base.parquet"
    _base().to_parquet(p, index=False)
    r = subprocess.run([sys.executable, F.__file__, str(p), str(tmp_path / "out")], capture_output=True, text=True)
    assert r.returncode != 0 and "src.final_test.setup" in r.stderr and not (tmp_path / "out").exists()
