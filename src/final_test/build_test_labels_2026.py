"""2026 labels and the E4 2026 canonical table (setup step S8).

Only calls the label rule (`src.labels.target_cohort_split.label_2026`); the rule itself is not here. Setup calls this
module after the release integrity record (B), the label code and the raw inputs have been verified. No target value
or summary is written by setup; the canonical table is the input of the E4 2026 analysis (`load_canonical_test`).
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
from ..labels import target_cohort_split as A

# The label code of the 2026 labels (its release hashes are fixed by the release integrity record).
LABEL_CODE_FILES = {"src/labels/target_cohort_split.py (label_2026)": ROOT / "src/labels/target_cohort_split.py",
                    "ibrs_flag_audit.py": ROOT / "src/labels/ibrs_flag_audit.py",
                    "src/labels/soft_target.py": ROOT / "src/labels/soft_target.py"}
# CANON_COLS of src.label_sensitivity.analysis + ibrs_flag
CANON_COLS = ["row_id", "collision_index", "split", "cohort", "y_raw", "ibrs_flag"]


def canonical_from_labels(lab):
    """The E4 2026 canonical table: CANON_COLS of the label table, sorted by row_id."""
    return lab[CANON_COLS].sort_values("row_id").reset_index(drop=True)


def write_labels_and_canonical(base_2026, labels_path, canonical_path, record_path):
    """Label the (filtered) 2026 base table and write the label table and the canonical table.

    `record_path` is the record that permits 2026 labelling (the release integrity record in the published setup flow);
    `label_2026` refuses to run without it. Only the label inputs are read. Returns (labels, canonical).
    """
    meta = pd.read_parquet(base_2026, columns=A.META_IN)
    lab = A.label_2026(meta, record_path)[A.OUT_COLS]
    if not (lab.row_id.is_unique and len(lab) == len(meta)):
        raise ValueError("the 2026 labels do not match the input rows one-to-one")
    lab.to_parquet(labels_path, index=False)
    canon = canonical_from_labels(lab)
    canon.to_parquet(canonical_path, index=False)
    return lab, canon


if __name__ == "__main__":
    # The old command line (gated by the archived final-test lock) is not part of the release.
    sys.exit("The 2026 label table is built only by the setup flow under the release integrity record:\n"
             "  python -m src.final_test.setup run --integrity-record <B> --run-root <new folder> --data-guide <guide> "
             "--raw-dev <2021-2025 folder> --raw-2026 <2026 folder>")
