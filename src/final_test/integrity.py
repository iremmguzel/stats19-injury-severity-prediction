"""Release integrity record (B) and reproduction record (D) of the 2026 final test.

The study keeps four records apart:

- A, the original records: the historical final-test lock, the original manifests and access logs. They stay in the
  archive unchanged; the published code neither reads nor writes them.
- B, the release integrity record `integrity/release_integrity.json`. It is the only record the published code reads:
  the configs of the final-test scope with their frozen thresholds and model hashes, the E4 calibration, the evidence
  about the development inputs of the E4 arms, the hashes of the code and of the raw inputs, the status of the 13 derived
  files, the recorded development counts and the 2026 bootstrap constants. It has no team approvals and no person fields.
- C, local equivalence evidence that links A to B. It is not published.
- D, the reproduction record `<run_root>/reproduction_record.json`. The setup flow of a user's own reproduction run writes
  it once, after every setup step has passed, and seals it; it is never changed afterwards.

A value recorded in B is authoritative: a value measured during setup must equal it and never replaces it. Only the 13
derived files listed in `DERIVED_FILES` may be computed during reproduction instead of recorded, and the 2026 ones always
are.

Limitation of D: D is a local consistency record. It shows that the derived files of a run root agree with each other,
with the code and with B; it cannot prove the authenticity of a chain whose files and record were changed together.

Every check raises `FinalTestIntegrityError` explicitly (no `assert`), so the checks also run under `python -O`.
"""
import hashlib
import json
import math
import os
import re
import stat
from collections import namedtuple
from datetime import datetime

import numpy as np

from ..config import EVAL_SEED, N_BOOT
from ..evaluation.bootstrap import _hash_list as bootstrap_cluster_hash


class FinalTestIntegrityError(RuntimeError):
    """A release integrity record, a reproduction record, an input file or a code file failed a check."""


INTEGRITY_SCHEMA = "stats19-release-integrity/1"
REPRODUCTION_SCHEMA = "stats19-reproduction-record/1"
REPRODUCTION_LABEL = "reproduction"
REPRODUCTION_RECORD_FILE = "reproduction_record.json"
SETUP_FAILURE_FILE = "setup/SETUP_FAILED.json"
DEFAULT_INTEGRITY_RECORD = "integrity/release_integrity.json"
LIMITATION = ("Local consistency record: it shows that the derived files of this run root agree with each other, with "
              "the code and with the release integrity record. It cannot prove the authenticity of a chain whose files "
              "and record were changed together.")

# Frozen threshold given to a final-test run: |config - record| <= 1e-12 (an exact difference of 1e-12 passes).
THRESHOLD_TOLERANCE = 1e-12
# E4 calibration parameters recomputed after the 2026 analysis: |difference| < 1e-12 (used by the E4 post-checks).
CALIBRATION_TOLERANCE = 1e-12

# The twelve experiments of the pre-registered final-test scope.
FINAL_TEST_EXPERIMENTS = ("E1_dt_d8_l50", "E1_dummy_prior", "E1_hgb_lr005_l31", "E1_lr_baseline", "E1_rf_ord_l20",
                          "E2_hgb_S1", "E2_hgb_S2", "E3_hgb_class_weight", "E3_hgb_undersample", "E4C_hgb_S2_hard",
                          "E4C_hgb_S2_soft", "E4_hgb_S2_soft")
# E4 label-experiment pairs: the main pair and the pair trained without the Metropolitan Police rows.
E4_PAIRS = {"main": {"hard": "E2_hgb_S2", "soft": "E4_hgb_S2_soft"},
            "met_excluded": {"hard": "E4C_hgb_S2_hard", "soft": "E4C_hgb_S2_soft"}}
# Calibration method -> arm whose development predictions it is fitted on.
CALIBRATION_ARM = {"hard_platt": "hard", "soft_platt": "soft", "hard_intercept": "hard"}
CALIBRATION_FIELDS = ("experiment_id", "a", "b", "n", "fit_population", "source_sha256")
CALIBRATION_FIT_POPULATION = "val/concordant_ibrs/y_raw"

DEV_SPLITS = ("train", "val", "seen_2025")
COHORTS = ("concordant_ibrs", "concordant_non_ibrs", "discordant")

RAW_TABLES = ("collision", "vehicle", "casualty")
# Development raw files, relative to the raw-data folder (2021-2024 in a subfolder, 2025 in the main folder).
RAW_DEV_FILES = tuple(f"2021-2024/dft-road-casualty-statistics-{t}-{y}.csv" if y < 2025
                      else f"dft-road-casualty-statistics-{t}-{y}.csv" for t in RAW_TABLES for y in range(2021, 2026))
RAW_2026_FILES = tuple(f"dft-road-casualty-statistics-{t}-provisional-2026.csv" for t in RAW_TABLES)
DATA_GUIDE_INPUT = "data_guide"
RAW_DEV_INPUTS = tuple(f"raw_dev/{f}" for f in RAW_DEV_FILES)
RAW_2026_INPUTS = tuple(f"raw_2026/{f}" for f in RAW_2026_FILES)
RAW_INPUTS = (DATA_GUIDE_INPUT,) + RAW_DEV_INPUTS + RAW_2026_INPUTS

# The closed list of derived files: key -> (producing step, path relative to the run root). These are the only values
# that may be "computed_in_reproduction" instead of recorded in B.
DERIVED_FILES = {
    "code_map": ("S1", "setup/S1/code_map.csv"),
    "dev_base_table": ("S2", "setup/S2/base_table.parquet"),
    "dev_labels": ("S3", "setup/S3/labels.parquet"),
    "dev_analytic_table": ("S4", "setup/S4/analytic_table_dev.parquet"),
    "dev_feature_manifest": ("S4", "setup/S4/feature_manifest.json"),
    "dev_canonical_populations": ("S5", "setup/S5/e4_canonical_populations.parquet"),
    "test_base_table": ("S6", "setup/S6/base_table_2026h1.parquet"),
    "test_base_table_filtered": ("S7", "setup/S7/base_table_2026h1_valid.parquet"),
    "test_labels": ("S8", "setup/S8/labels_2026.parquet"),
    "test_canonical": ("S8", "setup/S8/canonical_2026.parquet"),
    "test_table": ("S9", "setup/S9/analytic_table_test_2026.parquet"),
    "test_bootstrap_npz": ("S10", "setup/S10/bootstrap_test_2026.npz"),
    "test_bootstrap_meta": ("S10", "setup/S10/bootstrap_test_2026.npz.json"),
}
# 2026 derived files are never recorded in B: the release does not read 2026 data.
TEST_DERIVED = tuple(k for k, (s, _) in DERIVED_FILES.items() if s in ("S6", "S7", "S8", "S9", "S10"))
RECORDED = "recorded"
COMPUTED = "computed_in_reproduction"

# Setup steps in order: inputs (raw inputs or derived files of earlier steps), outputs, and the code that produces or
# affects the outputs. Every producer file must be listed in B `code_sha256`.
SETUP_CODE = "src/final_test/derivation.py"
Step = namedtuple("Step", "name inputs outputs producers")
STEPS = (
    Step("S1", (DATA_GUIDE_INPUT,), ("code_map",),
         ("scripts/feature_selection/code_map_and_feature_evidence.py", SETUP_CODE)),
    Step("S2", RAW_DEV_INPUTS, ("dev_base_table",), ("src/data/join_stats19_tables.py", SETUP_CODE)),
    Step("S3", ("dev_base_table",), ("dev_labels",),
         ("src/labels/target_cohort_split.py", "src/labels/soft_target.py", "src/labels/ibrs_flag_audit.py",
          SETUP_CODE)),
    Step("S4", ("dev_base_table", "dev_labels", "code_map"), ("dev_analytic_table", "dev_feature_manifest"),
         ("src/data/preprocessing.py", "src/config.py", SETUP_CODE)),
    Step("S5", ("dev_base_table", "dev_labels"), ("dev_canonical_populations",),
         ("src/label_sensitivity/populations.py", "src/config.py", SETUP_CODE)),
    Step("S6", RAW_2026_INPUTS, ("test_base_table",),
         ("src/final_test/build_base_table_2026.py", "src/data/join_stats19_tables.py", SETUP_CODE)),
    Step("S7", ("test_base_table",), ("test_base_table_filtered",),
         ("src/final_test/filter_invalid_severity_2026.py", SETUP_CODE)),
    Step("S8", ("test_base_table_filtered",), ("test_labels", "test_canonical"),
         ("src/final_test/build_test_labels_2026.py", "src/labels/target_cohort_split.py", "src/labels/soft_target.py",
          "src/labels/ibrs_flag_audit.py", SETUP_CODE)),
    Step("S9", ("test_base_table_filtered", "test_labels", "code_map", "dev_feature_manifest"), ("test_table",),
         ("src/final_test/build_test_table_2026.py", "src/data/preprocessing.py", "src/config.py", SETUP_CODE)),
    Step("S10", ("test_canonical",), ("test_bootstrap_npz", "test_bootstrap_meta"),
         ("src/label_sensitivity/final_test.py", "src/evaluation/bootstrap.py", "src/config.py", SETUP_CODE)),
)
STEP_BY_NAME = {s.name: s for s in STEPS}
CHECK_CODE = ("src/final_test/integrity.py", "src/final_test/setup.py")
# Code that reads 2026 values or turns them into results: checked against B before a final-test run or an E4 2026
# analysis opens its access line.
FINAL_TEST_CODE = ("src/runner.py", "src/evaluation/metrics.py", "src/evaluation/bootstrap.py",
                   "src/label_sensitivity/analysis.py", "src/label_sensitivity/final_test.py",
                   "src/calibration/recalibration.py", "src/final_test/access.py", "src/final_test/integrity.py")
REQUIRED_CODE_FILES = tuple(sorted({p for s in STEPS for p in s.producers} | set(CHECK_CODE) | set(FINAL_TEST_CODE)))

INTEGRITY_KEYS = ("schema", "final_test_scope", "e4_calibration", "e4_development_inputs", "code_sha256", "inputs",
                  "derived_files", "dev_counts", "bootstrap_2026")
SCOPE_FIELDS = ("experiment_id", "config_path", "frozen_threshold", "model_sha256")
REPRODUCTION_KEYS = ("schema", "label", "sealed", "created", "integrity_record_sha256", "limitation", "steps",
                     "derived_files")

_HEX16 = re.compile(r"[0-9a-f]{16}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_CONFIG_PATH = re.compile(r"configs/[A-Za-z0-9_./-]+\.json")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_strict_json(path, what):
    """Parse a JSON file and return (object, SHA-256 of the bytes that were parsed).

    A repeated key at any level and the non-standard constants NaN, Infinity and -Infinity are rejected, because the
    standard parser would silently keep the last repeated key and accept non-finite numbers.
    """
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except FileNotFoundError:
        raise FinalTestIntegrityError(f"{what} not found: {path}") from None

    def pairs(items):
        out = {}
        for k, v in items:
            if k in out:
                raise FinalTestIntegrityError(f"{what}: repeated key {k!r}")
            out[k] = v
        return out

    def constant(token):
        raise FinalTestIntegrityError(f"{what}: non-finite number {token} is not allowed")

    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_constant=constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise FinalTestIntegrityError(f"{what} is not valid UTF-8 JSON: {e}") from None
    return obj, hashlib.sha256(raw).hexdigest()


def _fail(msg):
    raise FinalTestIntegrityError(msg)


def _exact_keys(obj, keys, where):
    if not isinstance(obj, dict):
        _fail(f"{where} must be a JSON object")
    missing, extra = sorted(set(keys) - set(obj)), sorted(set(obj) - set(keys))
    if missing or extra:
        _fail(f"{where}: missing keys {missing}, unexpected keys {extra}")


def _hex64(value, where):
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        _fail(f"{where} must be a 64-character lowercase SHA-256")
    return value


def _real(value, where):
    """A finite JSON number. bool is refused even though Python treats it as an int."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{where} must be a number, not {type(value).__name__}")
    x = float(value)
    if not math.isfinite(x):
        _fail(f"{where} must be finite")
    return x


def _count(value, where, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        _fail(f"{where} must be an integer >= {minimum}")
    return value


def _relative_path(value, where):
    if (not isinstance(value, str) or not value or "\\" in value or value.startswith("/") or ":" in value
            or any(part in ("", ".", "..") for part in value.split("/"))):
        _fail(f"{where}: {value!r} is not a relative POSIX path inside the repository")
    return value


def check_threshold_value(value, where="frozen_threshold"):
    """A threshold is a finite number in [0, 1]; bool, NaN and infinities are refused. Returns it as float."""
    x = _real(value, where)
    if not 0.0 <= x <= 1.0:
        _fail(f"{where} must lie in [0, 1]")
    return x


def _validate_scope(scope):
    if not isinstance(scope, dict) or not scope:
        _fail("final_test_scope must be a non-empty JSON object")
    by_eid, models = {}, {}
    for chash, entry in scope.items():
        if not _HEX16.fullmatch(chash):
            _fail(f"final_test_scope: {chash!r} is not a 16-character config hash")
        where = f"final_test_scope[{chash}]"
        _exact_keys(entry, SCOPE_FIELDS, where)
        eid = entry["experiment_id"]
        if eid not in FINAL_TEST_EXPERIMENTS:
            _fail(f"{where}: {eid!r} is not an experiment of the final-test scope")
        if eid in by_eid:
            _fail(f"final_test_scope lists {eid} twice")
        by_eid[eid] = chash
        path = _relative_path(entry["config_path"], f"{where}.config_path")
        if not _CONFIG_PATH.fullmatch(path):
            _fail(f"{where}.config_path must be a JSON file under configs/")
        check_threshold_value(entry["frozen_threshold"], f"{where}.frozen_threshold")
        sha = _hex64(entry["model_sha256"], f"{where}.model_sha256")
        if sha in models:
            _fail(f"{where}: model_sha256 repeats the model of {models[sha]}")
        models[sha] = eid
    missing = sorted(set(FINAL_TEST_EXPERIMENTS) - set(by_eid))
    if missing:
        _fail(f"final_test_scope lacks {missing}")
    return by_eid


def _validate_calibration(cal):
    _exact_keys(cal, E4_PAIRS, "e4_calibration")
    for pair, arms in E4_PAIRS.items():
        _exact_keys(cal[pair], CALIBRATION_ARM, f"e4_calibration[{pair}]")
        for method, arm in CALIBRATION_ARM.items():
            where = f"e4_calibration[{pair}][{method}]"
            e = cal[pair][method]
            _exact_keys(e, CALIBRATION_FIELDS, where)
            if e["experiment_id"] != arms[arm]:
                _fail(f"{where} belongs to the {arm} arm {arms[arm]}, not to {e['experiment_id']!r}")
            _real(e["a"], f"{where}.a")
            b = _real(e["b"], f"{where}.b")
            if method == "hard_intercept" and b != 1.0:
                _fail(f"{where}.b must be 1 (intercept-only recalibration)")
            _count(e["n"], f"{where}.n", minimum=1)
            if e["fit_population"] != CALIBRATION_FIT_POPULATION:
                _fail(f"{where}.fit_population must be {CALIBRATION_FIT_POPULATION!r}")
            _hex64(e["source_sha256"], f"{where}.source_sha256")
        if cal[pair]["hard_platt"]["source_sha256"] != cal[pair]["hard_intercept"]["source_sha256"]:
            _fail(f"e4_calibration[{pair}]: hard_platt and hard_intercept come from different prediction files")


def _validate_development_inputs(dev, scope_by_eid, scope, cal):
    arms = {eid: (pair, arm) for pair, a in E4_PAIRS.items() for arm, eid in a.items()}
    _exact_keys(dev, arms, "e4_development_inputs")
    for eid, (pair, arm) in arms.items():
        where = f"e4_development_inputs[{eid}]"
        e = dev[eid]
        if not isinstance(e, dict):
            _fail(f"{where} must be a JSON object")
        status = e.get("status")
        if status == "verified":
            _exact_keys(e, ("status", "dev_model_sha256", "dev_preds_sha256"), where)
            model = _hex64(e["dev_model_sha256"], f"{where}.dev_model_sha256")
            preds = _hex64(e["dev_preds_sha256"], f"{where}.dev_preds_sha256")
            if model != scope[scope_by_eid[eid]]["model_sha256"]:
                _fail(f"{where}: the development model differs from the final-test model of {eid}")
            for method, m_arm in CALIBRATION_ARM.items():
                if m_arm == arm and cal[pair][method]["source_sha256"] != preds:
                    _fail(f"{where}: dev_preds_sha256 differs from the source of e4_calibration[{pair}][{method}]")
        elif status == "missing_evidence":
            _exact_keys(e, ("status", "reason"), where)
            if not isinstance(e["reason"], str) or not e["reason"].strip():
                _fail(f"{where}.reason must be a non-empty text")
        else:
            _fail(f"{where}.status must be 'verified' or 'missing_evidence'")


def _validate_code(code):
    if not isinstance(code, dict) or not code:
        _fail("code_sha256 must be a non-empty JSON object")
    for path, sha in code.items():
        _relative_path(path, "code_sha256")
        _hex64(sha, f"code_sha256[{path}]")
    missing = sorted(set(REQUIRED_CODE_FILES) - set(code))
    if missing:
        _fail(f"code_sha256 lacks required code files {missing}")


def _validate_inputs(inputs):
    _exact_keys(inputs, ("data_guide", "raw_dev", "raw_2026"), "inputs")
    _hex64(inputs["data_guide"], "inputs.data_guide")
    for group, names in (("raw_dev", RAW_DEV_FILES), ("raw_2026", RAW_2026_FILES)):
        _exact_keys(inputs[group], names, f"inputs.{group}")
        for name in names:
            _hex64(inputs[group][name], f"inputs.{group}[{name}]")


def _validate_derived(derived):
    _exact_keys(derived, DERIVED_FILES, "derived_files")
    for key, e in derived.items():
        where = f"derived_files[{key}]"
        if not isinstance(e, dict):
            _fail(f"{where} must be a JSON object")
        if e.get("status") == RECORDED:
            _exact_keys(e, ("status", "sha256"), where)
            _hex64(e["sha256"], f"{where}.sha256")
            if key in TEST_DERIVED:
                _fail(f"{where}: 2026 derived files are never recorded; they are computed during reproduction")
        elif e.get("status") == COMPUTED:
            _exact_keys(e, ("status",), where)
        else:
            _fail(f"{where}.status must be {RECORDED!r} or {COMPUTED!r}")


def _validate_dev_counts(c):
    _exact_keys(c, ("rows", "by_split", "by_split_cohort"), "dev_counts")
    rows = _count(c["rows"], "dev_counts.rows", minimum=1)
    _exact_keys(c["by_split"], DEV_SPLITS, "dev_counts.by_split")
    _exact_keys(c["by_split_cohort"], DEV_SPLITS, "dev_counts.by_split_cohort")
    for s in DEV_SPLITS:
        n = _count(c["by_split"][s], f"dev_counts.by_split[{s}]")
        _exact_keys(c["by_split_cohort"][s], COHORTS, f"dev_counts.by_split_cohort[{s}]")
        if sum(_count(c["by_split_cohort"][s][k], f"dev_counts.by_split_cohort[{s}][{k}]") for k in COHORTS) != n:
            _fail(f"dev_counts: the cohort counts of {s} do not add up to by_split[{s}]")
    if sum(c["by_split"].values()) != rows:
        _fail("dev_counts: by_split does not add up to rows")


def _validate_bootstrap(b):
    _exact_keys(b, ("B", "seed"), "bootstrap_2026")
    if _count(b["B"], "bootstrap_2026.B") != N_BOOT or _count(b["seed"], "bootstrap_2026.seed") != EVAL_SEED:
        _fail(f"bootstrap_2026 must be B = {N_BOOT}, seed = {EVAL_SEED} (the study's evaluation constants)")


class IntegrityRecord:
    """A validated release integrity record (B). `sha256` is the hash of the exact bytes that were validated."""

    def __init__(self, data, sha256, path):
        self.data, self.sha256, self.path = data, sha256, str(path)
        self.scope = data["final_test_scope"]
        self.config_hash_of = {e["experiment_id"]: h for h, e in self.scope.items()}

    def derived_status(self, key):
        return self.data["derived_files"][key]["status"]

    def recorded_sha256(self, key):
        e = self.data["derived_files"][key]
        return e["sha256"] if e["status"] == RECORDED else None

    def input_sha256(self, key):
        """Recorded SHA-256 of a raw input key (`data_guide`, `raw_dev/<file>`, `raw_2026/<file>`)."""
        inputs = self.data["inputs"]
        if key == DATA_GUIDE_INPUT:
            return inputs["data_guide"]
        group, _, name = key.partition("/")
        if group not in ("raw_dev", "raw_2026") or name not in inputs[group]:
            _fail(f"unknown raw input {key!r}")
        return inputs[group][name]


def validate_integrity_record(data):
    """Check the whole schema of B. Raises FinalTestIntegrityError on the first problem."""
    _exact_keys(data, INTEGRITY_KEYS, "integrity record")
    if data["schema"] != INTEGRITY_SCHEMA:
        _fail(f"integrity record schema must be {INTEGRITY_SCHEMA!r}")
    scope_by_eid = _validate_scope(data["final_test_scope"])
    _validate_calibration(data["e4_calibration"])
    _validate_development_inputs(data["e4_development_inputs"], scope_by_eid, data["final_test_scope"],
                                 data["e4_calibration"])
    _validate_code(data["code_sha256"])
    _validate_inputs(data["inputs"])
    _validate_derived(data["derived_files"])
    _validate_dev_counts(data["dev_counts"])
    _validate_bootstrap(data["bootstrap_2026"])


def load_integrity_record(path):
    """Load and validate B. There is no fallback: a missing or malformed record stops the caller."""
    data, sha = load_strict_json(path, "release integrity record")
    validate_integrity_record(data)
    return IntegrityRecord(data, sha, path)


def scope_entry(record, config_hash):
    entry = record.scope.get(config_hash)
    if entry is None:
        _fail(f"config {config_hash} is not in the final-test scope of the release integrity record")
    return entry


def check_frozen_threshold(record, config_hash, value):
    """The threshold given to a final-test run must be a valid probability within 1e-12 of the recorded one."""
    x = check_threshold_value(value, "frozen_threshold of the config")
    ref = scope_entry(record, config_hash)["frozen_threshold"]
    if abs(x - ref) > THRESHOLD_TOLERANCE:
        _fail(f"frozen_threshold differs from the recorded threshold of config {config_hash} by more than "
              f"{THRESHOLD_TOLERANCE}")
    return x


def verify_model_file(record, config_hash, path):
    """The original model file must exist and match the recorded hash. A retrained model is not the original model."""
    want = scope_entry(record, config_hash)["model_sha256"]
    if not path or not os.path.isfile(path):
        _fail(f"model file of config {config_hash} not found: {path} (expected SHA-256 {want})")
    got = sha256_file(path)
    if got != want:
        _fail(f"model file {path} has SHA-256 {got}, the release integrity record expects {want}")
    return got


def e4_pair_development_inputs(record, pair):
    """Development evidence of both arms of an E4 pair. Stops when an arm has no verified evidence; the other pair and
    the runner's final-test runs are not affected."""
    if pair not in E4_PAIRS:
        _fail(f"unknown E4 pair {pair!r}")
    out, missing = {}, []
    for arm, eid in E4_PAIRS[pair].items():
        e = record.data["e4_development_inputs"][eid]
        if e["status"] != "verified":
            missing.append(f"{eid} ({e['reason']})")
        out[arm] = e
    if missing:
        _fail(f"E4 pair {pair!r} cannot be analysed: development evidence is missing for {', '.join(missing)}")
    return out


def verify_code(record, code_root, paths=None):
    """Hash the code files (default: all files of B `code_sha256`) under `code_root` and compare with B."""
    code = record.data["code_sha256"]
    for rel in (code if paths is None else paths):
        if rel not in code:
            _fail(f"code file {rel} is not listed in the release integrity record")
        p = os.path.join(code_root, *rel.split("/"))
        if not os.path.isfile(p):
            _fail(f"code file {rel} not found under {code_root}")
        if sha256_file(p) != code[rel]:
            _fail(f"code file {rel} differs from the release integrity record")


def raw_input_paths(data_guide, raw_dev_dir, raw_2026_dir):
    """Map each raw input key to its file path."""
    out = {DATA_GUIDE_INPUT: str(data_guide)}
    out.update({f"raw_dev/{f}": os.path.join(raw_dev_dir, *f.split("/")) for f in RAW_DEV_FILES})
    out.update({f"raw_2026/{f}": os.path.join(raw_2026_dir, f) for f in RAW_2026_FILES})
    return out


def verify_raw_inputs(record, paths, keys=RAW_INPUTS):
    """Byte check of raw inputs against B (no value is read). Returns {key: sha256}."""
    out = {}
    for key in keys:
        p = paths.get(key)
        want = record.input_sha256(key)
        if not p or not os.path.isfile(p):
            _fail(f"raw input {key} not found: {p}")
        got = sha256_file(p)
        if got != want:
            _fail(f"raw input {key} has SHA-256 {got}, the release integrity record expects {want}")
        out[key] = got
    return out


# --- Reproduction record (D) ---------------------------------------------------------------------------------------

def derived_path(run_root, key):
    return os.path.join(run_root, *DERIVED_FILES[key][1].split("/"))


def build_reproduction_record(record, steps, created=None):
    """Assemble D from the completed steps: [{"step", "producers", "inputs", "outputs"}] in the order of STEPS."""
    derived = {}
    for s in steps:
        for key, sha in s["outputs"].items():
            derived[key] = {"path": DERIVED_FILES[key][1], "sha256": sha, "source": record.derived_status(key)}
    data = {"schema": REPRODUCTION_SCHEMA, "label": REPRODUCTION_LABEL, "sealed": True,
            "created": created or datetime.now().astimezone().isoformat(timespec="seconds"),
            "integrity_record_sha256": record.sha256, "limitation": LIMITATION, "steps": steps,
            "derived_files": derived}
    check_reproduction_structure(data, record)
    return data


def seal_reproduction_record(run_root, data):
    """Write D once, atomically, and make it read-only. An existing D is never replaced."""
    path = os.path.join(run_root, REPRODUCTION_RECORD_FILE)
    if os.path.exists(path):
        _fail(f"{path} already exists; a sealed reproduction record is never rewritten")
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=1, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(path):
        os.remove(tmp)
        _fail(f"{path} appeared while sealing; the reproduction record was not written")
    os.replace(tmp, path)
    os.chmod(path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
    return path


def check_reproduction_structure(data, record):
    """Structure of D against the step table and B: exact keys, every link, every producer hash, B authority."""
    _exact_keys(data, REPRODUCTION_KEYS, "reproduction record")
    if data["schema"] != REPRODUCTION_SCHEMA or data["label"] != REPRODUCTION_LABEL:
        _fail("reproduction record has another schema or label")
    if data["sealed"] is not True:
        _fail("reproduction record is not sealed; setup did not finish (use a new run root)")
    if data["limitation"] != LIMITATION:
        _fail("reproduction record: the limitation statement was changed")
    try:
        datetime.fromisoformat(data["created"])
    except (TypeError, ValueError):
        _fail("reproduction record: created is not an ISO date-time")
    if data["integrity_record_sha256"] != record.sha256:
        _fail("reproduction record belongs to another release integrity record")
    steps = data["steps"]
    if not isinstance(steps, list) or [s.get("step") if isinstance(s, dict) else None for s in steps] != \
            [s.name for s in STEPS]:
        _fail(f"reproduction record must list the steps {[s.name for s in STEPS]} in order")
    produced = {}
    code = record.data["code_sha256"]
    for s, spec in zip(steps, STEPS):
        where = f"reproduction record step {spec.name}"
        _exact_keys(s, ("step", "producers", "inputs", "outputs"), where)
        _exact_keys(s["producers"], spec.producers, f"{where} producers")
        for p, sha in s["producers"].items():
            if sha != code[p]:
                _fail(f"{where}: producer {p} does not match the release integrity record")
        _exact_keys(s["inputs"], spec.inputs, f"{where} inputs")
        for key, sha in s["inputs"].items():
            want = record.input_sha256(key) if key in RAW_INPUTS else produced.get(key)
            if want is None:
                _fail(f"{where}: input {key} is not an output of an earlier step")
            if sha != want:
                _fail(f"{where}: input {key} is not the file recorded for it (broken link)")
        _exact_keys(s["outputs"], spec.outputs, f"{where} outputs")
        for key, sha in s["outputs"].items():
            _hex64(sha, f"{where} output {key}")
            rec = record.recorded_sha256(key)
            if rec is not None and sha != rec:
                _fail(f"{where}: output {key} differs from the value recorded in the release integrity record")
            produced[key] = sha
    _exact_keys(data["derived_files"], DERIVED_FILES, "reproduction record derived_files")
    for key, e in data["derived_files"].items():
        where = f"reproduction record derived_files[{key}]"
        _exact_keys(e, ("path", "sha256", "source"), where)
        if e["path"] != DERIVED_FILES[key][1]:
            _fail(f"{where}: path must be {DERIVED_FILES[key][1]}")
        if e["sha256"] != produced[key]:
            _fail(f"{where}: hash differs from the output of step {DERIVED_FILES[key][0]}")
        if e["source"] != record.derived_status(key):
            _fail(f"{where}: source must be {record.derived_status(key)!r} as in the release integrity record")
    return produced


def check_feature_manifest_link(manifest, derived):
    """The development feature manifest must name the derived files of this run root as its inputs and output."""
    try:
        inp, out = manifest["input"], manifest["output"]
        pairs = ((inp["base_table_sha256"], "dev_base_table"), (inp["labels_sha256"], "dev_labels"),
                 (inp["code_map_sha256"], "code_map"), (out["sha256"], "dev_analytic_table"))
    except (KeyError, TypeError):
        _fail("development feature manifest lacks its input/output hashes")
    for got, key in pairs:
        if got != derived[key]:
            _fail(f"development feature manifest belongs to another {key} (its hash differs from this run root)")


def check_bootstrap_pair(npz_path, meta_path, record, canonical_sha256, k=None):
    """The bootstrap file and its JSON sidecar belong together, to the 2026 canonical set and to B's constants."""
    meta, _ = load_strict_json(meta_path, "2026 bootstrap metadata")
    if not isinstance(meta, dict):
        _fail("2026 bootstrap metadata must be a JSON object")
    b = record.data["bootstrap_2026"]
    if meta.get("B") != b["B"] or meta.get("seed") != b["seed"]:
        _fail("2026 bootstrap metadata does not carry the recorded B and seed")
    if meta.get("canonical_sha256") != canonical_sha256:
        _fail("2026 bootstrap belongs to another canonical 2026 set")
    if k is not None and meta.get("k") != k:
        _fail(f"2026 bootstrap has k = {meta.get('k')}, the canonical set has {k} concordant_ibrs collisions")
    with np.load(npz_path, allow_pickle=False) as z:
        counts, clusters = z["counts"], z["clusters"].astype(str)
    if counts.shape != (meta["B"], meta.get("k")) or len(clusters) != meta.get("k"):
        _fail("2026 bootstrap array shape does not match its metadata")
    if not np.all(counts.sum(axis=1) == meta["k"]):
        _fail("2026 bootstrap replicate totals are not equal to k")
    if bootstrap_cluster_hash(clusters) != meta.get("clusters_sha256"):
        _fail("2026 bootstrap .npz and .npz.json do not belong together (collision list hash)")


def verify_reproduction_data(run_root, record, data, code_root=None):
    """Check D's content against B and the files on disk: structure, links, B authority, every derived file re-hashed,
    the feature-manifest and bootstrap links and, with `code_root`, the current producer code. Setup runs this on the
    assembled record BEFORE it is written; `verify_reproduction_record` runs it again on the sealed file."""
    produced = check_reproduction_structure(data, record)
    for key in DERIVED_FILES:
        p = derived_path(run_root, key)
        if not os.path.isfile(p):
            _fail(f"derived file {key} is missing: {p}")
        if sha256_file(p) != produced[key]:
            _fail(f"derived file {key} changed after setup (SHA-256 differs from the reproduction record)")
    manifest, _ = load_strict_json(derived_path(run_root, "dev_feature_manifest"), "development feature manifest")
    check_feature_manifest_link(manifest, produced)
    check_bootstrap_pair(derived_path(run_root, "test_bootstrap_npz"), derived_path(run_root, "test_bootstrap_meta"),
                         record, produced["test_canonical"])
    if code_root is not None:
        verify_code(record, code_root, sorted({p for s in STEPS for p in s.producers}))
    return produced


def verify_reproduction_record(run_root, record, code_root=None):
    """Re-verify a sealed D before it is used. A run root whose setup failed is never accepted, even if a D file
    exists in it. Returns (D data, D SHA-256)."""
    if os.path.exists(os.path.join(run_root, *SETUP_FAILURE_FILE.split("/"))):
        _fail(f"setup failed in {run_root} ({SETUP_FAILURE_FILE}); this run root is never used, start a new one")
    path = os.path.join(run_root, REPRODUCTION_RECORD_FILE)
    if not os.path.isfile(path):
        _fail(f"no sealed reproduction record in {run_root}; run setup in a new or empty run root first")
    data, sha = load_strict_json(path, "reproduction record")
    verify_reproduction_data(run_root, record, data, code_root)
    return data, sha
