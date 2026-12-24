"""Configs of the final-test script (scripts/final_test/evaluate_final_test.py) from a synthetic release integrity
record (B).

The ten release configs are loaded through B (experiment_id -> config hash -> config_path); no model, test table or
archived manifest is used and nothing is run.
"""
import glob
import json
import os
import shutil

import pytest

from scripts.final_test import evaluate_final_test as S
from src.final_test import integrity as I
from src.runner import config_hash
from tests import final_test_fixtures as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def release_config_path(eid, root=ROOT):
    hits = glob.glob(os.path.join(root, "configs", "*", f"{eid}.json"))
    assert len(hits) == 1, eid
    return os.path.relpath(hits[0], root).replace(os.sep, "/")


def record_with_release_configs(tmp_path, root=ROOT, edit=None):
    """A valid synthetic B whose scope entries of the ten runs carry the hashes and paths of the release configs."""
    data = F.record_data(ROOT)
    for eid in S.FINAL_TEST_RUNS:
        old = next(h for h, e in data["final_test_scope"].items() if e["experiment_id"] == eid)
        entry = data["final_test_scope"].pop(old)
        path = release_config_path(eid, root)
        cfg = json.load(open(os.path.join(root, *path.split("/")), encoding="utf-8"))
        data["final_test_scope"][config_hash(cfg)] = {**entry, "config_path": path}
    if edit:
        edit(data)
    return I.load_integrity_record(F.write_record(str(tmp_path / "b.json"), data))


def test_the_ten_release_configs_are_taken_from_the_record(tmp_path):
    record = record_with_release_configs(tmp_path)
    cfgs = S.final_test_configs(record, str(tmp_path / "models"))
    assert list(cfgs) == S.FINAL_TEST_RUNS
    for eid, cfg in cfgs.items():
        chash = config_hash(cfg)                         # model_path and frozen_threshold are not part of the hash
        entry = record.scope[chash]
        assert entry["experiment_id"] == cfg["experiment_id"] == eid
        assert cfg["frozen_threshold"].hex() == entry["frozen_threshold"].hex()
        assert cfg["model_path"] == os.path.join(str(tmp_path / "models"), eid + ".joblib")
        released = json.load(open(os.path.join(ROOT, *entry["config_path"].split("/")), encoding="utf-8"))
        assert {k: v for k, v in cfg.items() if k not in ("model_path", "frozen_threshold")} == released


def _copy_configs(tmp_path):
    root = tmp_path / "repo"
    shutil.copytree(os.path.join(ROOT, "configs"), root / "configs")
    return str(root)


def _edit_config(root, eid, fn):
    p = os.path.join(root, *release_config_path(eid, root).split("/"))
    d = json.load(open(p, encoding="utf-8"))
    fn(d)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)


def _point_to(data, eid, other):
    entry = next(e for e in data["final_test_scope"].values() if e["experiment_id"] == eid)
    entry["config_path"] = release_config_path(other)


CASES = {
    "config of another experiment": (lambda d: _point_to(d, "E2_hgb_S1", "E2_hgb_S2"), None, "is the config of"),
    "config changed after B": (None, lambda r: _edit_config(r, "E3_hgb_undersample",
                                                            lambda c: c.update(sampling="natural")), "config hash"),
    "threshold inside the config": (None, lambda r: _edit_config(r, "E1_lr_baseline",
                                                                 lambda c: c.update(frozen_threshold=0.5)), "must not"),
}


def test_an_experiment_outside_the_record_stops(tmp_path):
    record = record_with_release_configs(tmp_path)
    with pytest.raises(I.FinalTestIntegrityError, match="not in the final-test scope"):
        S.final_test_configs(record, str(tmp_path / "models"), experiments=["E1_dummy_prior", "E1_other"])


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_config_that_does_not_match_the_record_stops(tmp_path, case):
    edit_record, edit_root, msg = CASES[case]
    root = _copy_configs(tmp_path)
    record = record_with_release_configs(tmp_path, root, edit_record)
    if edit_root:
        edit_root(root)
    with pytest.raises(I.FinalTestIntegrityError, match=msg):
        S.final_test_configs(record, str(tmp_path / "models"), repo_root=root)
