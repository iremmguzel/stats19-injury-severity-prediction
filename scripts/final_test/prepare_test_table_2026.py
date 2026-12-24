"""2026 test table, after the models have been recorded: runs the setup flow (`src.final_test.setup`), which checks
the release integrity record (B), the producer code and the raw files, builds the derived files S1-S10 (2026 base
table -> invalid severity filter -> labels -> test table) and seals the reproduction record (D). Then prints the path
and SHA-256 of the 2026 test table recorded in D. No target value is read or printed.

Usage (from the repository root):
    python -m scripts.final_test.prepare_test_table_2026 <release_integrity.json> <new run root> <data guide .xlsx> \
        <2021-2025 raw folder> <2026 raw folder>"""
import sys

from src.final_test import integrity as I
from src.final_test import setup


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 5:
        print(__doc__, file=sys.stderr)
        return 2
    record, run_root, guide, raw_dev, raw_2026 = argv
    rc = setup.main(["run", "--integrity-record", record, "--run-root", run_root, "--data-guide", guide,
                     "--raw-dev", raw_dev, "--raw-2026", raw_2026])
    if rc:
        return rc
    _, d, _ = setup.verify_run_root(record, run_root)
    print(f"2026 test table: {I.derived_path(run_root, 'test_table')} "
          f"(SHA-256 {d['derived_files']['test_table']['sha256']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
