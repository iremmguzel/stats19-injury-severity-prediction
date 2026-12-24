"""Synthetic tests of the logistic regression selection by the simplicity rule
(src/analysis/select_logistic_regression_candidate.py).

No real data is read. Most tests use a small bootstrap (B = 50) with production mode off; the command-line
test builds a bootstrap with the production B and seed from the synthetic validation collisions.
"""
import json
import shutil

import pandas as pd
import pytest

from src.analysis import run_logistic_regression as A
from src.analysis import select_logistic_regression_candidate as M
from src.config import EVAL_COHORT, EVAL_SEED, N_BOOT
from src.evaluation import bootstrap as bt

PLAN = "configs/run_plans/logistic_regression_plan.json"


@pytest.fixture(scope="module")
def run(tmp_path_factory, table):
    d = tmp_path_factory.mktemp("selection")
    data = d / "synthetic.csv"
    table.to_csv(data, index=False)
    out = d / "o"
    A.run_plan(A.load_plan(PLAN), data_path=str(data), out_dir=str(out), synthetic=True)
    v = table[(table.split == "val") & (table.cohort == EVAL_COHORT)]
    boot = d / "boot_val.npz"
    bt.save_bootstrap(bt.make_cluster_bootstrap(v.collision_index.to_numpy(), B=50, seed=1), boot)
    return out, boot


def test_simplicity_selection_matches_shared_code_and_writes(run, tmp_path):
    out, boot = run
    res = M.select(str(out), str(boot), production=False)
    y, coll, preds, _ = M.load_val_preds(str(out))
    ref = bt.select_by_simplicity(y, preds, [{k: c[k] for k in ("id", "simplicity_rank", "order")} for c in M.lr.CANDIDATES],
                                  bt.load_bootstrap(str(boot), coll, production=False))
    assert res["selected"] == ref["selected"] and res["best_ap"] == ref["best_ap"] and res["table"] == ref["table"]
    assert len(res["table"]) == 4
    assert res["evaluation"]["split"] == "val" and res["evaluation"]["cohort"] == EVAL_COHORT
    M.write(res, str(tmp_path))
    assert json.load(open(tmp_path / "lr_selection.json", encoding="utf-8"))["selected"] == res["selected"]
    md = (tmp_path / "lr_selection.md").read_text(encoding="utf-8")
    assert f"selected by the simplicity rule: **{res['selected']}**" in md and md.isascii()


def test_output_schema_keeps_provenance_fields(run, tmp_path):
    out, boot = run
    res = M.select(str(out), str(boot), production=False)
    assert list(res) == ["family", "rule", "evaluation", "bootstrap", "best_ap", "selected", "table", "sources"]
    assert set(res["evaluation"]) == {"split", "cohort", "n", "pos_rate", "n_collisions"}
    assert set(res["bootstrap"]) == {"file", "file_sha256", "B", "seed", "clusters_sha256", "production_mode"}
    assert res["bootstrap"]["B"] == 50 and res["bootstrap"]["seed"] == 1 and res["bootstrap"]["production_mode"] is False
    assert all({"id", "simplicity_rank", "order", "ap", "delta", "lo", "hi", "in_S"} <= set(t) for t in res["table"])
    for cand, s in res["sources"].items():
        m = json.load(open(out / "manifests" / f"{s['experiment_id']}.json", encoding="utf-8"))
        assert set(s) == {"experiment_id", "role", "preds_file", "preds_sha256", "model_sha256"}
        assert s["experiment_id"] == f"E1_{cand}" and s["role"] == "first_attempt"
        assert s["preds_file"] == f"preds/{s['experiment_id']}.csv"
        assert s["preds_sha256"] == m["preds_sha256"] and s["model_sha256"] == m["model_sha256"]
    text = json.dumps(res, ensure_ascii=False)
    for old in ("aile", "kural", "degerlendirme", "n_kaza", "dosya", "uretim_kipi", "kaynak", "rol"):
        assert f'"{old}"' not in text


def test_production_mode_rejects_small_B(run):
    out, boot = run
    with pytest.raises(ValueError, match="Production mode requires"):
        M.select(str(out), str(boot), production=True)


def test_cli_writes_selection_with_production_bootstrap(run, table, tmp_path, capsys):
    out, small_boot = run
    v = table[(table.split == "val") & (table.cohort == EVAL_COHORT)]
    boot = tmp_path / "boot_val_production.npz"
    bt.save_bootstrap(bt.make_cluster_bootstrap(v.collision_index.to_numpy(), B=N_BOOT, seed=EVAL_SEED), boot)
    dest = tmp_path / "selection"
    assert M.main([str(out), str(boot), "--dest", str(dest)]) == 0
    printed = json.loads(capsys.readouterr().out)
    res = json.load(open(dest / "lr_selection.json", encoding="utf-8"))
    assert printed == {"best_ap": res["best_ap"], "selected": res["selected"]}
    assert res["bootstrap"]["B"] == N_BOOT and res["bootstrap"]["seed"] == EVAL_SEED and res["bootstrap"]["production_mode"]
    assert (dest / "lr_selection.md").read_text(encoding="utf-8").isascii()
    with pytest.raises(ValueError, match="Production mode requires"):  # the CLI always runs in production mode
        M.main([str(out), str(small_boot), "--dest", str(tmp_path / "other")])
    assert not (tmp_path / "other").exists()


def test_tampered_preds_rejected(run, tmp_path):
    out, boot = run
    o2 = tmp_path / "o2"
    shutil.copytree(out, o2)
    p = o2 / "preds" / "E1_lr_C1e-3.csv"
    d = pd.read_csv(p)
    d.loc[0, "p_ksi"] = 0.5
    d.to_csv(p, index=False)
    with pytest.raises(ValueError, match="preds_sha256"):
        M.select(str(o2), str(boot), production=False)
