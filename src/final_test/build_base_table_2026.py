"""2026 January-June base table (setup step S6).

The 2026 data are not used for any choice; this table is built only for the final evaluation, by the setup flow
(`src.final_test.setup`), after the raw 2026 files have been checked against the release integrity record.

Input: the DfT provisional 2026 files dft-road-casualty-statistics-{collision,vehicle,casualty}-provisional-2026.csv.
Rule: collisions dated 01.01.2026-30.06.2026; vehicle and casualty records are selected by `collision_index`. Then the
same join and the same checks as for 2021-2025 (`join_and_check`). Target values are neither read nor reported.
"""
import sys
import pandas as pd

from ..data.join_stats19_tables import read_table, join_and_check, sha256, TABLES

START, END = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-06-30")


def filter_h1(col, veh, cas):
    """2026 January-June by collision date; vehicles and casualties selected by collision_index."""
    d = pd.to_datetime(col["date"], format="%d/%m/%Y", errors="raise")
    col_h1 = col[(d >= START) & (d <= END)].copy()
    keep = set(col_h1.collision_index)
    return col_h1, veh[veh.collision_index.isin(keep)].copy(), cas[cas.collision_index.isin(keep)].copy()


def build_base_2026(paths):
    """Build the 2026 January-June base table from the three provisional files {table: path}.

    The caller has already checked the files against their recorded hashes. Returns (base table, quality report); the
    report holds row counts, key checks, the date range and the source hashes, never target values.
    """
    col, veh, cas = (read_table(paths[t]) for t in TABLES)
    col, veh, cas = filter_h1(col, veh, cas)
    base, q = join_and_check(col, veh, cas, [2026])
    d = pd.to_datetime(base["date"], format="%d/%m/%Y")
    if not (d.min() >= START and d.max() <= END):
        raise ValueError("the January-June 2026 date filter failed")
    q["date_range"] = [str(d.min().date()), str(d.max().date())]
    q["source_sha256"] = {t: sha256(paths[t]) for t in TABLES}
    return base, q


if __name__ == "__main__":
    # The old command line (gated by the archived final-test lock) is not part of the release.
    sys.exit("The 2026 base table is built only by the setup flow under the release integrity record:\n"
             "  python -m src.final_test.setup run --integrity-record <B> --run-root <new folder> --data-guide <guide> "
             "--raw-dev <2021-2025 folder> --raw-2026 <2026 folder>")
