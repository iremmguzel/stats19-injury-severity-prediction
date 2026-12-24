"""Setup flow of a reproduction run: derive the 13 files of steps S1-S10 in a new run root and seal the reproduction
record (D).

    python -m src.final_test.setup run --integrity-record integrity/release_integrity.json --run-root <new folder> \\
        --data-guide <DfT data guide .xlsx> --raw-dev <folder of the 2021-2025 files> --raw-2026 <folder of the 2026 files>
    python -m src.final_test.setup verify --integrity-record integrity/release_integrity.json --run-root <folder>

Order and rules:
  1. The release integrity record (B), the code of every step and every raw input are checked before anything is
     written. A failure here leaves the run root untouched.
  2. The run root must be new or empty. Creating `<run_root>/setup/` claims it; of two setups started on the same root
     at the same time only one can create that folder, the other stops.
  3. The steps run in the order S1-S10 (`integrity.STEPS`). Before a step its inputs and producer code are re-hashed; after
     it its outputs are hashed and checked (`derivation`). A failed step stops the setup: D is not written, the reason is
     kept in `setup/SETUP_FAILED.json` and the run root cannot be used again (start over in a new one).
  4. After the last step D is assembled and fully verified (structure, links, every file re-hashed) BEFORE it is
     written; only then is it written once and made read-only. A run root with `setup/SETUP_FAILED.json` is never
     accepted, even if a D file exists in it.

Setup refuses to run under `python -O`: several producers still express their acceptance checks as assert statements,
which -O would remove. The integrity checks themselves never use assert.
"""
import argparse
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

from . import derivation
from . import integrity as I

REPO_ROOT = Path(__file__).resolve().parents[2]
SETUP_DIR = "setup"
OWNER_FILE = "OWNER.json"
PROGRESS_FILE = "progress.json"
FAILURE_FILE = os.path.basename(I.SETUP_FAILURE_FILE)


def _fail(msg):
    raise I.FinalTestIntegrityError(msg)


def _write_json(path, obj, mode="w"):
    with open(path, mode, encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def claim_run_root(run_root):
    """Claim a new or empty run root for one setup. `os.mkdir` of the setup folder is the atomic claim."""
    try:
        os.makedirs(run_root, exist_ok=True)
        entries = os.listdir(run_root)
    except OSError as e:
        _fail(f"run root {run_root} cannot be used: {e}")
    if entries:
        _fail(f"run root {run_root} is not empty; setup starts only in a new or empty folder")
    try:
        os.mkdir(os.path.join(run_root, SETUP_DIR))
    except FileExistsError:
        _fail(f"run root {run_root} was claimed by another setup")
    _write_json(os.path.join(run_root, SETUP_DIR, OWNER_FILE),
                {"pid": os.getpid(), "host": platform.node(),
                 "started": datetime.now().astimezone().isoformat(timespec="seconds")}, mode="x")


def run_setup(record_path, run_root, data_guide, raw_dev_dir, raw_2026_dir, code_root=REPO_ROOT):
    """Run setup S1-S10 and seal D. Returns the path of D."""
    if not __debug__:
        _fail("setup does not run under python -O: producer acceptance checks are assert statements")
    record = I.load_integrity_record(record_path)
    I.verify_code(record, code_root, I.REQUIRED_CODE_FILES)
    raw_paths = I.raw_input_paths(data_guide, raw_dev_dir, raw_2026_dir)
    I.verify_raw_inputs(record, raw_paths)
    claim_run_root(run_root)

    ctx = derivation.Context(run_root=str(run_root), record_path=str(record_path), record=record, raw_paths=raw_paths,
                             raw_dev_dir=str(raw_dev_dir), raw_2026_dir=str(raw_2026_dir), produced={})
    steps, current = [], None
    try:
        for spec in I.STEPS:
            current = spec.name
            steps.append(derivation.run_step(spec, ctx, code_root))
            _write_json(os.path.join(run_root, SETUP_DIR, PROGRESS_FILE),
                        {"integrity_record_sha256": record.sha256, "completed_steps": [s["step"] for s in steps],
                         "target_summary_written": False})
        current = "seal"
        for key, sha in ctx.produced.items():       # nothing may change between the steps and sealing
            if I.sha256_file(I.derived_path(run_root, key)) != sha:
                _fail(f"derived file {key} changed before sealing")
        data = I.build_reproduction_record(record, steps)
        I.verify_reproduction_data(run_root, record, data, code_root)        # the last check runs before D exists
        path = I.seal_reproduction_record(run_root, data)
        if I.load_strict_json(path, "reproduction record")[0] != data:
            _fail("the sealed reproduction record differs from the verified one")
    except Exception as e:
        _write_json(os.path.join(run_root, SETUP_DIR, FAILURE_FILE),
                    {"failed_step": current, "error": type(e).__name__, "message": str(e),
                     "completed_steps": [s["step"] for s in steps],
                     "advice": "this run root cannot be used; start setup again in a new or empty folder"})
        if isinstance(e, I.FinalTestIntegrityError):
            raise
        raise I.FinalTestIntegrityError(f"setup step {current} failed: {type(e).__name__}: {e}") from e
    return path


def verify_run_root(record_path, run_root, code_root=REPO_ROOT):
    """Load B and re-verify the sealed D of a run root. Returns (B, D data, D SHA-256)."""
    record = I.load_integrity_record(record_path)
    data, sha = I.verify_reproduction_record(run_root, record, code_root)
    return record, data, sha


def main(argv=None):
    ap = argparse.ArgumentParser(description="Setup of a reproduction run (derived files S1-S10 and the sealed "
                                             "reproduction record)")
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    v = sub.add_parser("verify")
    for p in (r, v):
        p.add_argument("--integrity-record", default=I.DEFAULT_INTEGRITY_RECORD)
        p.add_argument("--run-root", required=True)
    r.add_argument("--data-guide", required=True)
    r.add_argument("--raw-dev", required=True)
    r.add_argument("--raw-2026", required=True)
    a = ap.parse_args(argv)
    try:
        if a.command == "run":
            path = run_setup(a.integrity_record, a.run_root, a.data_guide, a.raw_dev, a.raw_2026)
            print(f"setup finished; sealed reproduction record: {path}")
        else:
            _, _, sha = verify_run_root(a.integrity_record, a.run_root)
            print(f"reproduction record verified (SHA-256 {sha})")
    except I.FinalTestIntegrityError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
