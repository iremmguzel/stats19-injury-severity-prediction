"""2026 test table (setup step S9): the filtered 2026 base table and the 2026 labels turned into the analytic table.

Rules
- Cleaning uses the same function as the development table (`clean_features`): -1 / blank / unknown codes -> NaN, the
  same structural codes.
- The rare-category map is not learnt from 2026: the training map of the development feature manifest
  (`rare_map_train_counts`) is applied unchanged. If the manifest belongs to another development table (SHA-256), it stops.
- Unseen categories are not changed here; the preprocessing stored with each model handles them.
- All 2026 rows (all cohorts) are written; the runner selects the evaluation cohort (`concordant_ibrs`).
- Target and severity values are not read, summarised or reported.
Called by the setup flow (`src.final_test.setup`) only.
"""
import sys
import numpy as np, pandas as pd

from ..data.preprocessing import (FEATURES, CATEGORICAL, LABEL_COLS, RARE_CATEGORY_CODE, clean_features, apply_rare_map,
                             load_unknown_codes, forbidden, sha256)

SPLIT_TEST = "test_2026"
# SHA-256 of the archived development table; the setup flow passes the hash of the table it has just built.
DEV_SHA = "98127fe6a71c54fc0affb38cb7573b33fe00a8a3661a208f7dfb9c370cb714e2"


def load_train_rare_map(dev_manifest, dev_sha=DEV_SHA):
    """Training rare-category map {feature: {code: count}} of the development feature manifest; stops if the
    manifest belongs to another development table."""
    got = dev_manifest["output"]["sha256"]
    if got != dev_sha:
        raise ValueError(f"the development manifest belongs to another table ({got[:12]}... != {dev_sha[:12]}...)")
    return {f: {int(k): int(v) for k, v in d.items()} for f, d in dev_manifest["rare_map_train_counts"].items()}


def merge_2026(base, labels):
    assert base.row_id.is_unique and labels.row_id.is_unique, "row_id is not unique"
    m = base.merge(labels.drop(columns=[c for c in ("collision_index", "vehicle_reference", "casualty_reference", "year")
                                        if c in labels.columns]), on="row_id", how="inner", validate="one_to_one")
    assert len(m) == len(base) == len(labels), "the 2026 base table and the 2026 labels do not match one-to-one"
    assert set(m.split.unique()) == {SPLIT_TEST}, f"the 2026 table must contain only '{SPLIT_TEST}': {set(m.split.unique())}"
    return m


def make_test_table(base, labels, unknown, rare_map):
    """Stateless cleaning + the frozen training rare-category map. Returns (table, quality summary); nothing is fitted."""
    m = merge_2026(base, labels)
    X = clean_features(m, unknown)
    X = apply_rare_map(X, rare_map)
    out = pd.concat([m[LABEL_COLS].reset_index(drop=True), X.reset_index(drop=True)], axis=1)
    assert not forbidden(FEATURES), f"forbidden column in the feature list: {forbidden(FEATURES)}"
    assert list(out.columns) == LABEL_COLS + FEATURES
    assert out.row_id.is_unique
    q = {"rows": int(len(out)), "rows_by_cohort": out.cohort.value_counts().to_dict(),
         "rare_rows_2026": {f: int((out[f] == RARE_CATEGORY_CODE).sum()) for f in rare_map},
         "missing_%": {f: round(100 * float(out[f].isna().mean()), 2) for f in FEATURES}}
    return out, q


if __name__ == "__main__":
    # The old command line (gated by the archived final-test lock) is not part of the release.
    sys.exit("The 2026 test table is built only by the setup flow under the release integrity record:\n"
             "  python -m src.final_test.setup run --integrity-record <B> --run-root <new folder> --data-guide <guide> "
             "--raw-dev <2021-2025 folder> --raw-2026 <2026 folder>")
