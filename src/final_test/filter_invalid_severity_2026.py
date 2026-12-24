"""Invalid severity filter for the 2026 base table (setup step S7).

The provisional 2026 data contain records with `casualty_severity = -1` (severity unknown), a code absent from
2021-2025; the 2026 labelling stops on it, and a record without a defined target cannot be evaluated.
Rule: only the rows with `casualty_severity == -1` are removed from the 2026 base table; the row order and every other
column are kept. Any other invalid severity code stops (the rule covers -1 only). The labels and the test table are then
built from the filtered table. No target value or summary is written; setup records only row counts.
"""
import sys

import pandas as pd

INVALID = -1
VALID = {1, 2, 3}


def filter_invalid(base):
    """Return (rows without casualty_severity = -1 in the original order, row_id list of the removed rows)."""
    codes = set(pd.unique(base["casualty_severity"]))
    other = codes - VALID - {INVALID}
    if other:
        raise ValueError(f"the rule covers only -1; other invalid severity codes found: {sorted(other)}")
    bad = base["casualty_severity"].to_numpy() == INVALID
    return base[~bad].reset_index(drop=True), base.loc[bad, "row_id"].astype(str).tolist()


if __name__ == "__main__":
    # The old command line (gated by the archived final-test lock) is not part of the release.
    sys.exit("The filtered 2026 base table is built only by the setup flow under the release integrity record:\n"
             "  python -m src.final_test.setup run --integrity-record <B> --run-root <new folder> --data-guide <guide> "
             "--raw-dev <2021-2025 folder> --raw-2026 <2026 folder>")
