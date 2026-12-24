"""Tests of the E4 analysis module on SYNTHETIC prediction files. No real data, no model training.
Synthetic data have no canonical label table and no production bootstrap, so most tests call with `synthetic=True`
(`run`). The production-mode checks (bootstrap integrity, canonical rows) are tested separately with a synthetic
canonical table."""
import functools
import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.metrics import average_precision_score

from src.label_sensitivity import analysis as e4
from src.evaluation import bootstrap as bt
from src.evaluation.metrics import f1_optimal_threshold

B_TEST = 60   # small B for tests (real run: config.N_BOOT = 1000)
run = functools.partial(e4.analyze_label_sensitivity, synthetic=True)


def make_preds(seed=0, n_coll=1500, shift_hard=-0.5, soft_noise=0.0, splits=("train", "val", "seen_2025")):
    """y ~ Bern(sigmoid(z)). SOFT = sigmoid(z) (+ noise), HARD = sigmoid(z + shift): a pure mean shift."""
    rng = np.random.default_rng(seed)
    coll = pd.DataFrame({"collision_index": [f"K{i}" for i in range(n_coll)],
                         "split": rng.choice(splits, n_coll),
                         "cohort": rng.choice(["concordant_ibrs", "concordant_non_ibrs", "discordant"], n_coll, p=[.7, .2, .1]),
                         "u": rng.normal(0, 0.8, n_coll)})
    df = coll.loc[coll.index.repeat(rng.integers(1, 4, n_coll))].reset_index(drop=True)
    df["row_id"] = np.arange(len(df))
    z = -1.4 + df["u"].to_numpy() + rng.normal(0, 1.0, len(df))
    df["y_ref"] = (rng.random(len(df)) < expit(z)).astype(int)
    hard = df.assign(experiment_id="E1_hgb_ref", p_ksi=expit(z + shift_hard))
    soft = df.assign(experiment_id="E4_soft", p_ksi=expit(z + rng.normal(0, soft_noise, len(df)) if soft_noise else z))
    cols = e4.PRED_COLS
    return hard[cols], soft[cols]


def write(df, path):
    df.to_csv(path, index=False)
    return str(path)


def boot_for(hard_df, split, path, B=B_TEST):
    ev = e4.eval_rows(hard_df, split)
    bs = bt.make_cluster_bootstrap(ev["collision_index"].to_numpy(), B=B)
    bt.save_bootstrap(bs, path)
    return str(path)


@pytest.fixture
def files(tmp_path):
    h, s = make_preds()
    return {"h": h, "s": s, "hp": write(h, tmp_path / "E1_hgb_ref.csv"), "sp": write(s, tmp_path / "E4_soft.csv"),
            "bs25": boot_for(h, "seen_2025", tmp_path / "boot_2025.npz"), "bsval": boot_for(h, "val", tmp_path / "boot_val.npz"),
            "dir": tmp_path}


def comp(summary, cid):
    return next(c for c in summary["comparisons"] if c["id"] == cid)


# --- correctness ------------------------------------------------------------------------------------------------------

def test_primary_delta_direction_and_value(files):
    s, _ = run(files["hp"], files["sp"], files["bs25"], "seen_2025")
    h, so = e4.eval_rows(files["h"], "seen_2025"), e4.eval_rows(files["s"], "seen_2025")
    br = lambda d: np.mean((d.p_ksi - d.y_ref) ** 2)   # noqa: E731
    c = comp(s, "primary_dbrier_uncal")
    assert c["delta"] == pytest.approx(br(h) - br(so), abs=1e-12)
    assert c["delta"] > 0 and c["ci_excludes_zero"]          # SOFT correct, HARD shifted: in favour of SOFT
    assert s["arms"]["hard"]["brier"] == pytest.approx(br(h), abs=1e-12)
    assert s["n_eval"] == len(h) and s["eval_cohort"] == "concordant_ibrs"


def test_mean_shift_disappears_after_recalibration(files):
    """With a pure mean shift the primary difference is > 0, but after the control (HARD+intercept) and Platt
    recalibration the difference is ~0."""
    s, _ = run(files["hp"], files["sp"], files["bs25"], "seen_2025")
    p, ctl, pl = comp(s, "primary_dbrier_uncal"), comp(s, "control_dbrier_intercept"), comp(s, "support_dbrier_platt")
    assert abs(ctl["delta"]) < 0.1 * p["delta"] and abs(pl["delta"]) < 0.1 * p["delta"]
    assert not ctl["ci_excludes_zero"] and not pl["ci_excludes_zero"]
    d = comp(s, "desc_dap_uncal")                              # a monotone shift does not change the ranking
    assert d["delta"] == pytest.approx(0.0, abs=1e-12)


def test_identical_arms_zero_everywhere(tmp_path):
    h, _ = make_preds(seed=1)
    s = h.assign(experiment_id="E4_soft")
    hp, sp = write(h, tmp_path / "h.csv"), write(s, tmp_path / "s.csv")
    out, _ = run(hp, sp, boot_for(h, "seen_2025", tmp_path / "b.npz"), "seen_2025")
    for c in out["comparisons"]:
        if c["id"] != "control_dbrier_intercept":
            assert c["delta"] == pytest.approx(0, abs=1e-12) and c["lo"] == pytest.approx(0, abs=1e-12)


def test_bootstrap_ci_matches_manual_paired_recompute(files):
    s, _ = run(files["hp"], files["sp"], files["bs25"], "seen_2025")
    h, so = e4.eval_rows(files["h"], "seen_2025"), e4.eval_rows(files["s"], "seen_2025")
    bs = bt.load_bootstrap(files["bs25"], h.collision_index.to_numpy(), production=False)
    y, ph, ps = h.y_ref.to_numpy(float), h.p_ksi.to_numpy(), so.p_ksi.to_numpy()
    dB, dA = [], []
    for w in bt.iter_weights(bs):
        dB.append(np.sum(w * (ph - y) ** 2) / w.sum() - np.sum(w * (ps - y) ** 2) / w.sum())
        m = w > 0
        dA.append(average_precision_score(y[m], ps[m], sample_weight=w[m]) - average_precision_score(y[m], ph[m], sample_weight=w[m]))
    c, a = comp(s, "primary_dbrier_uncal"), comp(s, "desc_dap_uncal")
    assert (c["lo"], c["hi"]) == pytest.approx((np.percentile(dB, 2.5), np.percentile(dB, 97.5)), abs=1e-12)
    assert (a["lo"], a["hi"]) == pytest.approx((np.percentile(dA, 2.5), np.percentile(dA, 97.5)), abs=1e-12)
    assert s["bootstrap"]["B"] == B_TEST and s["bootstrap"]["seed"] == 20261128


def test_soft_better_ranking_gives_positive_dap(tmp_path):
    """Signal in SOFT, noise in HARD: dAP = AP(SOFT) - AP(HARD) > 0 (sign check)."""
    h, s = make_preds(seed=2, shift_hard=0.0)
    rng = np.random.default_rng(5)
    h = h.assign(p_ksi=expit(np.log(h.p_ksi / (1 - h.p_ksi)) + rng.normal(0, 1.5, len(h))))
    hp, sp = write(h, tmp_path / "h.csv"), write(s, tmp_path / "s.csv")
    out, _ = run(hp, sp, boot_for(h, "seen_2025", tmp_path / "b.npz"), "seen_2025")
    assert comp(out, "desc_dap_uncal")["delta"] > 0


# --- calibration and threshold rules -------------------------------------------------------------------------------------

def test_calibration_uses_only_val_concordant(files, tmp_path):
    s1, _ = run(files["hp"], files["sp"], files["bs25"], "seen_2025")
    n_val = len(e4.eval_rows(files["h"], "val"))
    assert all(s1["calibration"][k]["n"] == n_val for k in s1["calibration"])
    assert all(s1["calibration"][k]["fit_population"] == "val/concordant_ibrs/y_raw" for k in s1["calibration"])
    # corrupting rows outside val (2025, train, other cohorts) does not change the calibration parameters
    h2 = files["h"].copy()
    m = (h2.split != "val") | (h2.cohort != "concordant_ibrs")
    h2.loc[m, "p_ksi"] = 0.99
    hp2 = write(h2, tmp_path / "E1_hgb_ref_b.csv")
    s2, _ = run(hp2, files["sp"], files["bsval"], "val")
    for k in ("hard_platt", "hard_intercept"):
        assert s2["calibration"][k]["a"] == pytest.approx(s1["calibration"][k]["a"], abs=1e-12)
        assert s2["calibration"][k]["b"] == pytest.approx(s1["calibration"][k]["b"], abs=1e-12)


def test_thresholds_from_val_on_own_scale(files):
    s, _ = run(files["hp"], files["sp"], files["bs25"], "seen_2025")
    hv = e4.eval_rows(files["h"], "val")
    y = hv.y_ref.to_numpy(float)
    from src.calibration.recalibration import apply_recalibration
    assert s["arms"]["hard"]["threshold"] == pytest.approx(f1_optimal_threshold(y, hv.p_ksi.to_numpy()))
    p_cal = apply_recalibration(s["calibration"]["hard_platt"], hv.p_ksi.to_numpy())
    assert s["arms"]["hard_platt"]["threshold"] == pytest.approx(f1_optimal_threshold(y, p_cal))
    assert s["arms"]["hard_platt"]["threshold"] != pytest.approx(s["arms"]["hard"]["threshold"])


def test_reliability_has_bootstrap_ci_and_flags(files):
    s, _ = run(files["hp"], files["sp"], files["bs25"], "seen_2025")
    r = s["arms"]["soft"]["reliability"]
    assert "obs_lo" in r and np.all(np.array(r["obs_lo"]) <= np.array(r["obs_hi"]))
    assert {"ece", "murphy_rel", "murphy_res", "cal_intercept", "cal_slope", "n_clipped"} <= set(s["arms"]["soft"])
    assert "leakage" in s["leakage_tag"] and s["calibration_in_sample"] is False
    sv, _ = run(files["hp"], files["sp"], files["bsval"], "val")
    assert sv["calibration_in_sample"] is True
    assert "train_fingerprint" in s["hard_reuse_check"]


# --- integrity checks ----------------------------------------------------------------------------------------------

def test_soft_row_order_irrelevant(files, tmp_path):
    s1, _ = run(files["hp"], files["sp"], files["bs25"], "seen_2025")
    sp2 = write(files["s"].sample(frac=1, random_state=3), tmp_path / "E4_soft_shuf.csv")
    s2, _ = run(files["hp"], sp2, files["bs25"], "seen_2025")
    for a, b in zip(s1["comparisons"], s2["comparisons"]):
        assert (a["delta"], a["lo"], a["hi"]) == pytest.approx((b["delta"], b["lo"], b["hi"]), abs=1e-12)


def test_integrity_errors(files, tmp_path):
    h, s = files["h"], files["s"]
    go = lambda sp, hp=files["hp"]: run(hp, sp, files["bs25"], "seen_2025")   # noqa: E731
    with pytest.raises(ValueError, match="row_id"):
        go(write(s.iloc[1:], tmp_path / "a.csv"))
    with pytest.raises(ValueError, match="y_ref"):
        s2 = s.copy()
        s2.loc[s2.index[(s2.split == "seen_2025") & (s2.cohort == "concordant_ibrs")][0], "y_ref"] ^= 1
        go(write(s2, tmp_path / "b.csv"))
    with pytest.raises(ValueError, match="duplicate row_id"):
        go(write(pd.concat([s, s.iloc[:1]]), tmp_path / "c.csv"))
    with pytest.raises(ValueError, match="same experiment_id"):
        go(write(s.assign(experiment_id="E1_hgb_ref"), tmp_path / "d.csv"))
    with pytest.raises(ValueError, match="schema"):
        go(write(s.drop(columns="cohort"), tmp_path / "e.csv"))
    # the bootstrap file does not depend on row order: a shuffled HARD file gives the same result
    hp2 = write(h.sample(frac=1, random_state=1), tmp_path / "f.csv")
    a, _ = run(files["hp"], files["sp"], files["bs25"], "seen_2025")
    b, _ = run(hp2, files["sp"], files["bs25"], "seen_2025")
    for ca, cb in zip(a["comparisons"], b["comparisons"]):
        assert ca["delta"] == pytest.approx(cb["delta"], abs=1e-12) and ca["lo"] == pytest.approx(cb["lo"], abs=1e-12)
    with pytest.raises(ValueError, match="split"):
        run(files["hp"], files["sp"], files["bs25"], "train")


# --- 2026 hold-out -------------------------------------------------------------------------------------------------------

def _test_files(tmp_path):
    h, s = make_preds(seed=7, splits=("test_2026",))
    return write(h, tmp_path / "E1_hgb_ref_final.csv"), write(s, tmp_path / "E4_soft_final.csv"), h


def test_2026_requires_the_records_and_reads_only_split_before(files, tmp_path, monkeypatch):
    from src.final_test.integrity import FinalTestIntegrityError
    he, se, _ = _test_files(tmp_path)
    with pytest.raises(FinalTestIntegrityError, match="release integrity record"):
        run(files["hp"], files["sp"], files["bs25"], "test_2026", hard_eval=he, soft_eval=se)
    calls = []
    orig = e4._read_any
    monkeypatch.setattr(e4, "_read_any", lambda p, usecols=None: (calls.append((str(p), usecols)), orig(p, usecols))[1])
    with pytest.raises(e4.LockError):
        e4.read_preds(he)
    assert calls == [(he, ["split"])]                   # stopped before reading target or probability columns
    with pytest.raises(e4.LockError):                    # permission is only the TestAccess object of open_test_access
        e4.read_preds(he, access={"config_hashes": ["abc"]})
    # records, provenance and access-log flow: tests/test_final_test_runs.py


def test_write_outputs_and_plot(files):
    s, cal = run(files["hp"], files["sp"], files["bs25"], "seen_2025")
    out = files["dir"] / "e4_out"
    stem = e4.write_outputs(s, cal, out)
    assert (out / f"{stem}_comparisons.csv").exists()
    assert (out / "preds_cal" / "E1_hgb_ref_platt_seen_2025.csv").exists()
    assert (out / "cal" / "E4_soft_platt.json").exists() and (out / "cal" / "E1_hgb_ref_intercept.json").exists()
    assert not (out / "e4_test_access.log").exists()
    j = json.load(open(out / f"{stem}_summary.json", encoding="utf-8"))
    assert j["comparisons"][0]["id"] == "primary_dbrier_uncal"
    png = e4.plot_reliability(s, out / "rel.png")
    assert (out / "rel.png").stat().st_size > 1000 and png


# --- production-mode checks: bootstrap integrity and canonical rows ------------------------------------------------------------------

def canon_of(df):
    """Synthetic canonical label table: label and identifier columns of the prediction file (y_raw = y_ref)."""
    return df[["row_id", "collision_index", "split", "cohort", "y_ref"]].rename(columns={"y_ref": "y_raw"})


@pytest.fixture
def prod(files, monkeypatch):
    """Production mode; N_BOOT = B_TEST for speed (the production seed 20261128 is unchanged)."""
    monkeypatch.setattr(e4, "N_BOOT", B_TEST)
    monkeypatch.setattr(bt, "N_BOOT", B_TEST)     # production check of load_bootstrap
    return {**files, "canon": canon_of(files["h"])}


def test_production_requires_canonical(files):
    with pytest.raises(ValueError, match="canonical label table .* is required"):
        e4.analyze_label_sensitivity(files["hp"], files["sp"], files["bs25"], "seen_2025")


def test_production_mode_passes_with_canonical_and_matches_synthetic(prod, tmp_path):
    canon_path = tmp_path / "labels.parquet"
    prod["canon"].to_parquet(canon_path)
    s, _ = e4.analyze_label_sensitivity(prod["hp"], prod["sp"], prod["bs25"], "seen_2025", canonical=str(canon_path))
    assert s["synthetic"] is False and s["bootstrap_check"]["production"] is True
    assert set(s["canonical_check"]) == {"val", "seen_2025"} and all(v["ok"] for v in s["canonical_check"].values())
    assert e4.SYNTHETIC_NOTE not in s["notes"]
    s2, _ = run(prod["hp"], prod["sp"], prod["bs25"], "seen_2025")
    for a, b in zip(s["comparisons"], s2["comparisons"]):
        assert (a["delta"], a["lo"], a["hi"]) == (b["delta"], b["lo"], b["hi"])


def test_bootstrap_wrong_B_or_seed_rejected_in_production(prod, tmp_path):
    ev = e4.eval_rows(prod["h"], "seen_2025")
    for i, kw in enumerate(({"B": B_TEST - 1}, {"B": B_TEST, "seed": 42})):
        bs = bt.make_cluster_bootstrap(ev["collision_index"].to_numpy(), **kw)
        p = tmp_path / f"b_{i}.npz"
        bt.save_bootstrap(bs, p)
        with pytest.raises(ValueError, match="bootstrap does not use the production settings|Production mode requires B"):
            # load_bootstrap catches it first
            e4.analyze_label_sensitivity(prod["hp"], prod["sp"], str(p), "seen_2025", canonical=prod["canon"])
        run(prod["hp"], prod["sp"], str(p), "seen_2025")       # accepted in synthetic mode (tests only)


def test_corrupted_bootstrap_arrays_rejected(files):
    ids = e4.eval_rows(files["h"], "seen_2025")["collision_index"].to_numpy()
    good = bt.load_bootstrap(files["bs25"], ids, production=False)
    e4.check_bootstrap(good, ids, synthetic=True)
    k = len(good["clusters"])
    bad_counts = good["counts"].copy()
    bad_counts[3, 0] += 1                                                             # k+1 draws in one replicate
    bad_inv = good["inv"].copy()
    bad_inv[0] = k                                                                    # out of range
    swap = good["clusters"].copy()
    swap[[0, 1]] = swap[[1, 0]]                                                       # NPZ-row match broken
    cases = [({"counts": bad_counts}, "number of drawn collisions"), ({"counts": good["counts"][:-1]}, "counts shape"),
             ({"inv": good["inv"][:-1]}, "inv length"), ({"inv": bad_inv}, "inv collision indices"),
             ({"clusters": swap}, "NPZ collisions")]
    for over, msg in cases:
        with pytest.raises(ValueError, match=msg):
            e4.check_bootstrap({**good, **over}, ids, synthetic=True)


def test_count_weights_equal_explicit_cluster_resampling():
    """Independent small example: the count-weighted Brier score equals the Brier score computed by explicitly
    resampling collisions with the same RNG draws and pooling all their casualties."""
    rng = np.random.default_rng(11)
    coll = np.repeat([f"C{i}" for i in range(9)], rng.integers(1, 4, 9))
    y = rng.integers(0, 2, len(coll)).astype(float)
    p = rng.random(len(coll))
    bs = bt.make_cluster_bootstrap(coll, B=25, seed=20261128)
    clusters = bs["clusters"]
    for b in range(25):
        draw = np.random.default_rng([20261128, b]).integers(0, len(clusters), len(clusters))
        idx = np.concatenate([np.flatnonzero(coll == clusters[j]) for j in draw])
        explicit = np.mean((p[idx] - y[idx]) ** 2)
        assert bt.brier_w(y, p, bt.row_weights(bs, b)) == pytest.approx(explicit, abs=1e-12)


def test_both_arms_same_missing_rows_rejected(prod, tmp_path):
    """If both arms miss the same rows align_arms passes; the canonical label set catches it."""
    h = prod["h"]
    drop = h.index[(h.split == "seen_2025") & (h.cohort == "concordant_ibrs")][:3]
    h2, s2 = h.drop(drop), prod["s"].drop(drop)
    hp, sp = write(h2, tmp_path / "h2.csv"), write(s2, tmp_path / "s2.csv")
    bs = boot_for(h2, "seen_2025", tmp_path / "b2.npz")
    run(hp, sp, bs, "seen_2025")                                    # passes without the canonical check
    with pytest.raises(ValueError, match="seen_2025 rows differ from the canonical label set.*missing 3"):
        e4.analyze_label_sensitivity(hp, sp, bs, "seen_2025", canonical=prod["canon"])


def test_val_rows_and_labels_checked(prod, tmp_path):
    h = prod["h"]
    # y_ref != y_raw in a val row (calibration population), same in both arms: refused
    i = h.index[(h.split == "val") & (h.cohort == "concordant_ibrs")][0]
    h2, s2 = h.copy(), prod["s"].copy()
    h2.loc[i, "y_ref"] ^= 1
    s2.loc[i, "y_ref"] ^= 1
    hp, sp = write(h2, tmp_path / "h.csv"), write(s2, tmp_path / "s.csv")
    with pytest.raises(ValueError, match="val y_ref differs"):
        e4.analyze_label_sensitivity(hp, sp, prod["bs25"], "seen_2025", canonical=prod["canon"])
    # wrong cohort label (same in both arms): rows are selected by canonical membership and the mismatch is caught
    j = h.index[(h.split == "seen_2025") & (h.cohort == "concordant_ibrs")][0]
    h4, s4 = h.copy(), prod["s"].copy()
    h4.loc[j, "cohort"] = "discordant"
    s4.loc[j, "cohort"] = "discordant"
    hp, sp = write(h4, tmp_path / "h4.csv"), write(s4, tmp_path / "s4.csv")
    with pytest.raises(ValueError, match="cohort in the prediction file does not match the canonical cohort"):
        e4.analyze_label_sensitivity(hp, sp, prod["bs25"], "seen_2025", canonical=prod["canon"])
    # a non-canonical row marked as main population is not selected, and the bootstrap file does not match
    j = h.index[(h.split == "seen_2025") & (h.cohort == "discordant")][0]
    h3, s3 = h.copy(), prod["s"].copy()
    h3.loc[j, "cohort"] = "concordant_ibrs"
    s3.loc[j, "cohort"] = "concordant_ibrs"
    hp, sp = write(h3, tmp_path / "h3.csv"), write(s3, tmp_path / "s3.csv")
    with pytest.raises(ValueError, match="not in the evaluation set|not in the bootstrap file"):   # collision set check
        e4.analyze_label_sensitivity(hp, sp, boot_for(h3, "seen_2025", tmp_path / "b3.npz"), "seen_2025", canonical=prod["canon"])


def test_canonical_with_2026_rows_refused_before_labels(files, tmp_path):
    c = canon_of(files["h"]).copy()
    c.loc[c.index[0], "split"] = "test_2026"
    with pytest.raises(e4.LockError):
        e4.load_canonical(c)
    p = tmp_path / "c.parquet"
    c.to_parquet(p)
    with pytest.raises(e4.LockError):
        e4.load_canonical(str(p))


# --- calibration and thresholds do not depend on changes outside val (SOFT included) ------------------------------------

def test_calibration_and_thresholds_invariant_outside_val(files, tmp_path):
    s1, _ = run(files["hp"], files["sp"], files["bsval"], "val")
    rng = np.random.default_rng(9)
    m = (files["h"].split != "val") | (files["h"].cohort != "concordant_ibrs")
    y_new = 1 - files["h"].loc[m, "y_ref"]                                   # the same y change in both arms
    outs = []
    for name in ("h", "s"):
        d = files[name].copy()
        d.loc[m, "p_ksi"] = rng.random(m.sum())
        d.loc[m, "y_ref"] = y_new
        outs.append(d)
    hp, sp = write(outs[0], tmp_path / "h.csv"), write(outs[1], tmp_path / "s.csv")
    s2, _ = run(hp, sp, files["bsval"], "val")
    for k in ("hard_platt", "soft_platt", "hard_intercept"):
        assert (s2["calibration"][k]["a"], s2["calibration"][k]["b"]) == (s1["calibration"][k]["a"], s1["calibration"][k]["b"])
    for arm in ("hard", "soft", "hard_platt", "soft_platt", "hard_intercept"):
        assert s2["arms"][arm]["threshold"] == s1["arms"][arm]["threshold"]
        assert s2["arms"][arm]["brier"] == s1["arms"][arm]["brier"]


# --- edge cases raise explicit errors; no silent change of method ---------------------------------------

def test_recalibration_edge_cases_explicit():
    from src.calibration import recalibration as rc
    y = np.array([0, 1, 0, 1, 1, 0, 0, 1], float)
    with pytest.raises(ValueError, match="clipped predictions are constant"):
        rc.fit_platt(np.full(8, 0.3), y)
    a = rc.fit_intercept_only(np.full(8, 0.3), y)                   # intercept-only is defined for constant p: matches the mean
    assert rc.apply_recalibration(a, np.full(8, 0.3)).mean() == pytest.approx(y.mean(), abs=1e-10)
    for f in (rc.fit_platt, rc.fit_intercept_only):
        with pytest.raises(ValueError, match="single class"):
            f(np.linspace(.1, .9, 8), np.zeros(8))
    p_sep = np.array([.1, .2, .15, .3, .6, .7, .8, .9])
    y_sep = np.array([0, 0, 0, 0, 1, 1, 1, 1], float)
    with pytest.raises(ValueError, match="separates the classes"):
        rc.fit_platt(p_sep, y_sep)
    y_quasi = np.array([0, 0, 0, 1, 0, 1, 1, 1], float)
    p_q = np.array([.1, .2, .3, .4, .4, .7, .8, .9])
    with pytest.raises(ValueError, match="separates the classes"):   # quasi-complete separation (tie at the boundary)
        rc.fit_platt(p_q, y_quasi)
    rng = np.random.default_rng(0)
    p_ok = rng.random(200)
    y_ok = (rng.random(200) < p_ok).astype(float)
    with pytest.raises(RuntimeError, match="did not converge"):
        rc.fit_platt(p_ok, y_ok, max_iter=1)
    assert rc.fit_platt(p_ok, y_ok)["method"] == "platt"


def test_constant_hard_predictions_stop_analysis(files, tmp_path):
    h = files["h"].assign(p_ksi=0.21)
    with pytest.raises(ValueError, match="Platt scaling is undefined"):
        run(write(h, tmp_path / "h.csv"), files["sp"], files["bs25"], "seen_2025")


# --- bootstrap weights are streamed, results unchanged -----------------------------------------------------------------------

def test_weights_streamed_and_results_identical(files, monkeypatch):
    from src.evaluation.metrics import evaluate
    seen = []
    orig = e4.evaluate
    monkeypatch.setattr(e4, "evaluate", lambda *a, **k: (seen.append(type(k.get("boot_weights"))), orig(*a, **k))[1])
    s, _ = run(files["hp"], files["sp"], files["bs25"], "seen_2025")
    assert seen and all(t is not list for t in seen)
    d = e4.read_preds(files["hp"])                                   # from the same CSV (same rounding)
    h, hv = e4.eval_rows(d, "seen_2025"), e4.eval_rows(d, "val")
    bs = bt.load_bootstrap(files["bs25"], h.collision_index.to_numpy(), production=False)
    ref = evaluate(h.y_ref.to_numpy(float), h.p_ksi.to_numpy(),
                   threshold=f1_optimal_threshold(hv.y_ref.to_numpy(float), hv.p_ksi.to_numpy()),
                   boot_weights=list(bt.iter_weights(bs)))
    assert s["arms"]["hard"]["reliability"] == ref["reliability"] and s["arms"]["hard"]["brier"] == ref["brier"]


# --- period, leakage and in-sample warnings in every exported output --------------------------------------------

@pytest.mark.parametrize("split,boot", [("val", "bsval"), ("seen_2025", "bs25")])
def test_warnings_carried_to_exports(files, split, boot):
    s, cal = run(files["hp"], files["sp"], files[boot], split)
    out = files["dir"] / f"out_{split}"
    stem = e4.write_outputs(s, cal, out)
    c = pd.read_csv(out / f"{stem}_comparisons.csv")
    assert (c["eval_split"] == split).all() and (c["period_status"] == e4.PERIOD_STATUS[split]).all()
    assert (c["leakage_tag"] == e4.LEAKAGE_TAG[split]).all() and c["synthetic"].all()
    assert (c["calibration_in_sample"] == (split == "val")).all()
    assert c["evidence_note"].str.contains("primary E4 evidence comes only from 2026").all()
    pc = pd.read_csv(out / "preds_cal" / f"E4_soft_platt_{split}.csv")
    assert (pc["cal_in_sample"] == (split == "val")).all() and pc["synthetic"].all()
    assert set(e4.PRED_COLS) <= set(pc.columns)                      # runner prediction schema kept
    assert (pc["leakage_tag"] == e4.LEAKAGE_TAG[split]).all() and (pc["period_status"] == e4.PERIOD_STATUS[split]).all()
    ph = pd.read_csv(out / "preds_cal" / f"E1_hgb_ref_platt_{split}.csv")
    assert (ph["leakage_tag"] == e4.HARD_LEAKAGE).all()             # HARD arm has no DfT leakage; stated explicitly
    notes = s["notes"]
    assert notes[0] == e4.SYNTHETIC_NOTE and e4.PERIOD_STATUS[split] in notes
    assert any("Recalibrated arms are in-sample" in n for n in notes) == (split == "val")
    assert e4.plot_reliability(s, out / "rel.png") and (out / "rel.png").stat().st_size > 1000


# --- populations: secondary (ibrs_flag, all records) and 2025 January-June ------------------------------------

def canon_pop(df, seed=4):
    """Synthetic canonical population table: concordant_ibrs has flag 1, other rows a random flag; H1 per collision."""
    rng = np.random.default_rng(seed)
    c = canon_of(df).copy()
    coll = c["collision_index"].unique()
    flag = dict(zip(coll, rng.integers(0, 2, len(coll))))
    h1 = dict(zip(coll, rng.random(len(coll)) < 0.5))
    c["ibrs_flag"] = np.where(c.cohort == "concordant_ibrs", 1, c.collision_index.map(flag))
    c["first_half"] = c.collision_index.map(h1).astype(bool)
    return c


def boot_cell(df, canon, split, pop, h1, path, B=B_TEST):
    ev = e4.select_rows(df, canon, split, pop, h1)
    bs = bt.make_cluster_bootstrap(ev["collision_index"].to_numpy(), B=B)
    bt.save_bootstrap(bs, path)
    return str(path)


def test_populations_builder_first_half_and_guards():
    from src.label_sensitivity import populations as P
    labels = pd.DataFrame({"row_id": ["a", "b", "c", "d"], "collision_index": ["K1", "K1", "K2", "K3"],
                           "year": [2025, 2025, 2025, 2024], "split": ["seen_2025"] * 3 + ["val"],
                           "cohort": ["concordant_ibrs", "concordant_ibrs", "discordant", "concordant_ibrs"],
                           "ibrs_flag": [1, 1, 1, 1], "y_raw": [0, 1, 0, 1]})
    base = pd.DataFrame({"row_id": ["d", "c", "b", "a"], "year": [2024, 2025, 2025, 2025],
                         "date": ["01/07/2024", "30/06/2025", "15/01/2025", "15/01/2025"]})
    out = P.build(base, labels)
    assert out["row_id"].tolist() == ["a", "b", "c", "d"]                     # label-table order
    assert out["first_half"].tolist() == [True, True, True, False]            # 30 June included, 1 July excluded
    assert len(P.membership(out, "seen_2025", "concordant_ibrs", True)) == 2
    assert len(P.membership(out, "seen_2025", "ibrs_flag")) == 3 and len(P.membership(out, "seen_2025", "all")) == 3
    with pytest.raises(ValueError, match="year"):
        P.build(base.assign(date=["01/07/2023", "30/06/2025", "15/01/2025", "15/01/2025"]), labels)
    with pytest.raises(RuntimeError, match="test_2026"):
        P.build(base, labels.assign(split=["test_2026"] * 4))
    with pytest.raises(ValueError, match="unknown population"):
        P.membership(out, "seen_2025", "met_excluded")


@pytest.mark.parametrize("pop,h1", [("ibrs_flag", False), ("all", False), ("concordant_ibrs", True), ("all", True)])
def test_secondary_population_cells(files, tmp_path, pop, h1):
    canon = canon_pop(files["h"])
    base, _ = run(files["hp"], files["sp"], files["bs25"], "seen_2025", canonical=canon)
    bs = boot_cell(files["h"], canon, "seen_2025", pop, h1, tmp_path / "b.npz")
    s, cal = run(files["hp"], files["sp"], bs, "seen_2025", canonical=canon, population=pop, h1=h1)
    from src.label_sensitivity.populations import membership
    ref = membership(canon, "seen_2025", pop, h1)
    assert s["n_eval"] == len(ref) and s["population"] == pop and s["h1"] is h1
    assert s["canonical_check"][e4._cell_label("seen_2025", pop, h1)]["n"] == len(ref)
    for k in s["calibration"]:                                            # calibration does not depend on the population
        assert (s["calibration"][k]["a"], s["calibration"][k]["b"]) == (base["calibration"][k]["a"], base["calibration"][k]["b"])
    for arm in s["arms"]:                                                 # threshold from 2024 concordant_ibrs
        assert s["arms"][arm]["threshold"] == base["arms"][arm]["threshold"]
    h = e4.select_rows(e4.read_preds(files["hp"]), canon, "seen_2025", pop, h1)
    so = e4.select_rows(e4.read_preds(files["sp"]), canon, "seen_2025", pop, h1).set_index("row_id").loc[h.row_id]
    br = lambda p: np.mean((p - h.y_ref.to_numpy()) ** 2)                # noqa: E731
    assert comp(s, "primary_dbrier_uncal")["delta"] == pytest.approx(br(h.p_ksi.to_numpy()) - br(so.p_ksi.to_numpy()), abs=1e-12)
    out = tmp_path / "out"
    stem = e4.write_outputs(s, cal, out)
    assert stem == f"E4_{s['eval_tag']}" and (out / "preds_cal" / f"E4_soft_platt_{s['eval_tag']}.csv").exists()
    c = pd.read_csv(out / f"{stem}_comparisons.csv")
    assert (c["population"] == pop).all() and (c["h1"] == h1).all()
    if pop != "concordant_ibrs":
        assert ("Secondary population" in s["population_note"] and s["population_note"] in s["notes"]
                and c["population_note"].str.contains("y_raw").all())
    if h1:
        assert s["h1_note"] in s["notes"] and "_h1" in s["eval_tag"]
    e4.plot_reliability(s, out / "rel.png")


def test_population_guards(files):
    with pytest.raises(ValueError, match="canonical is required"):
        run(files["hp"], files["sp"], files["bs25"], "seen_2025", population="all")
    with pytest.raises(ValueError, match="H1"):
        run(files["hp"], files["sp"], files["bsval"], "val", canonical=canon_pop(files["h"]), h1=True)
    with pytest.raises(ValueError, match="unknown population"):
        run(files["hp"], files["sp"], files["bs25"], "seen_2025", canonical=canon_pop(files["h"]), population="met")
    with pytest.raises(ValueError, match="first_half"):                    # the label table has no H1 column
        run(files["hp"], files["sp"], files["bs25"], "seen_2025", canonical=canon_of(files["h"]), h1=True)
    with pytest.raises(ValueError, match="not in the bootstrap file"):          # main-population bootstrap in a secondary cell
        run(files["hp"], files["sp"], files["bs25"], "seen_2025", canonical=canon_pop(files["h"]), population="all")


# --- bootstrap counts are regenerated from the declared (B, seed); the metadata file is not trusted -------------

def test_counts_from_other_seed_with_forged_meta_rejected(files, tmp_path):
    ids = e4.eval_rows(files["h"], "seen_2025")["collision_index"].to_numpy()
    other = bt.make_cluster_bootstrap(ids, B=B_TEST, seed=7)                 # counts of another seed
    forged = {**other, "seed": 20261128}                                     # metadata claims 20261128
    p = tmp_path / "forged.npz"
    bt.save_bootstrap(forged, p)
    bs = bt.load_bootstrap(p, ids, production=False)                         # hash and array shapes pass
    with pytest.raises(ValueError, match="differ from the counts regenerated"):
        e4.check_bootstrap(bs, ids, synthetic=True)
    with pytest.raises(ValueError, match="regenerated"):
        run(files["hp"], files["sp"], str(p), "seen_2025")


def test_noncanonical_cluster_order_rejected(files):
    """A non-canonical collision order is refused even if clusters[inv] still matches the rows: the counts would be tied
    to the wrong collisions."""
    ids = e4.eval_rows(files["h"], "seen_2025")["collision_index"].to_numpy()
    good = bt.load_bootstrap(files["bs25"], ids, production=False)
    assert e4.check_bootstrap(good, ids, synthetic=True)["regenerated_equal"] is True
    k = len(good["clusters"])
    perm = np.random.default_rng(1).permutation(k)
    pos = np.argsort(perm)
    moved = {**good, "clusters": good["clusters"][perm], "inv": pos[good["inv"]]}
    assert np.array_equal(moved["clusters"][moved["inv"]], ids.astype(str))   # passes the earlier checks
    with pytest.raises(ValueError, match="canonical order"):
        e4.check_bootstrap(moved, ids, synthetic=True)


def test_production_regeneration_uses_registered_bootstrap_settings(prod):
    s, _ = e4.analyze_label_sensitivity(prod["hp"], prod["sp"], prod["bs25"], "seen_2025", canonical=prod["canon"])
    assert s["bootstrap_check"] == {**s["bootstrap_check"], "B": B_TEST, "seed": 20261128, "production": True,
                                    "regenerated_equal": True}
