"""Recalibration of predicted probabilities for the label experiment (E4).

Recalibration is a supporting analysis in E4: it shows how much of the difference in probability-based
metrics between the HARD and SOFT arms remains after each arm's predictions are recalibrated.
Two methods are fitted by unpenalised maximum likelihood:

    Platt:           p_cal = sigma(a + b * logit(q))
    Intercept only:  p_cal = sigma(a + logit(q)), b = 1, where a is the single root of
                     sum_i sigma(a + logit(q_i)) = sum_i y_i

with q = clip(p, EPS, 1 - EPS) and EPS the shared constant in src/config.py. Clipping is applied only
inside the logit transform.

The E4 analysis fits the parameters on the 2024 validation predictions of the concordant_ibrs cohort,
against the raw label y_raw, and uses the same functions and the same EPS for both arms.
Calibration metrics (Brier score, ECE, calibration intercept and slope) are computed by
src.evaluation.metrics.evaluate; this module only fits and applies the parameters.
"""
import json
import platform

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from ..config import EPS, EVAL_COHORT

VAL_SPLIT = "val"          # split label of the 2024 validation year in the runner's prediction files


def _logit(p, eps):
    p = np.asarray(p, dtype=float)
    pc = np.clip(p, eps, 1 - eps)
    return np.log(pc / (1 - pc)), int(np.sum((p < eps) | (p > 1 - eps)))


def _check(p, y):
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(p) != len(y):
        raise ValueError("p and y have different lengths")
    if np.isnan(p).any() or (p < 0).any() or (p > 1).any():
        raise ValueError("p contains NaN or values outside [0, 1]")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y is not binary (0/1)")
    if y.min() == y.max():
        raise ValueError("Recalibration is undefined: y contains a single class (both classes are required)")
    return p, y


# Cases in which a method is undefined or numerically unstable raise an explicit error.
# There is no silent fallback to another method.
def fit_platt(p, y, eps=EPS, max_iter=100):
    """Fit unpenalised Platt scaling (a, b) with Newton's method.

    With q = clip(p, eps, 1 - eps), two cases are rejected before iterating, for different reasons:
    - Constant logit(q): the slope cannot be identified separately from the intercept. If logit(q) = c
      for every row, the likelihood depends only on a + b * c, so its maximiser is not unique.
    - Complete or quasi-complete separation of the two classes by logit(q): the likelihood approaches
      its supremum only as |b| grows without bound (with a adjusted), so no finite maximum-likelihood
      estimate exists.
    Otherwise the log-likelihood is strictly concave and Newton's method starts from a = b = 0 without
    step-size control. It stops when the largest step component is below 1e-12. A singular Hessian or
    non-finite parameters raise ValueError; no convergence within max_iter steps raises RuntimeError.

    The slope b is not constrained to be positive.
    Returns {"method": "platt", "a", "b", "eps", "n", "n_clipped"}, where n_clipped counts inputs strictly
    outside [eps, 1 - eps].
    """
    p, y = _check(p, y)
    lp, nclip = _logit(p, eps)
    if np.ptp(lp) == 0:
        raise ValueError("Platt scaling is undefined: clipped predictions are constant, so the slope b "
                         "cannot be identified")
    if lp[y == 0].max() <= lp[y == 1].min() or lp[y == 1].max() <= lp[y == 0].min():
        raise ValueError("Platt scaling is undefined: logit(p) completely or quasi-completely separates the classes, "
                         "so the maximum-likelihood estimate does not exist")
    X = np.column_stack([np.ones_like(lp), lp])
    beta = np.zeros(2)
    for _ in range(max_iter):
        mu = expit(X @ beta)
        g = X.T @ (y - mu)
        H = X.T @ (X * (mu * (1 - mu))[:, None])
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError as e:
            raise ValueError(f"Platt scaling numerical error: singular Hessian (beta={beta.tolist()})") from e
        beta += step
        if not np.all(np.isfinite(beta)):
            raise ValueError("Platt scaling numerical error: parameters are not finite")
        if np.max(np.abs(step)) < 1e-12:
            break
    else:
        raise RuntimeError(f"Platt scaling: Newton's method did not converge (max_iter={max_iter}, "
                           f"last step {np.max(np.abs(step)):.3g})")
    return {"method": "platt", "a": float(beta[0]), "b": float(beta[1]), "eps": eps, "n": int(len(y)), "n_clipped": nclip}


def fit_intercept_only(p, y, eps=EPS):
    """Fit the intercept a with the slope fixed at b = 1 (calibration in the large).

    f(a) = sum sigma(a + logit(q)) - sum y, with q = clip(p, eps, 1 - eps), is strictly increasing in a.
    With both classes present and |logit(q)| <= logit(1 - eps) (about 13.8 for the default EPS), f(-50) < 0 < f(50), so the root
    exists, is unique and is bracketed for Brent's method. If the solver still fails, ValueError is raised.
    Returns {"method": "intercept", "a", "b": 1.0, "eps", "n", "n_clipped"}.
    """
    p, y = _check(p, y)
    lp, nclip = _logit(p, eps)
    target = y.sum()
    f = lambda a: expit(a + lp).sum() - target   # noqa: E731  (strictly increasing in a)
    lo, hi = -50.0, 50.0
    try:
        a = brentq(f, lo, hi, xtol=1e-14, rtol=1e-15, maxiter=500)
    except (ValueError, RuntimeError) as e:
        raise ValueError(f"Intercept-only recalibration could not be solved: {e}") from e
    return {"method": "intercept", "a": float(a), "b": 1.0, "eps": eps, "n": int(len(y)), "n_clipped": nclip}


def apply_recalibration(params, p):
    """Apply fitted parameters: sigma(a + b * logit(clip(p, eps, 1 - eps))).

    For b > 0 the map is non-decreasing in p. It is strictly increasing on [eps, 1 - eps] in exact
    arithmetic, but all predictions below eps (or above 1 - eps) map to the same value, and the sigmoid
    can round nearby values to the same float, so new ties can appear. A Platt slope b <= 0 would reverse
    or remove the ranking; the intercept-only method always has b = 1.
    """
    lp, _ = _logit(p, params["eps"])
    return expit(params["a"] + params["b"] * lp)


def fit_for_arm(pred_df, method, source_sha256, arm):
    """Fit recalibration parameters for one arm (HARD or SOFT) and attach their provenance.

    pred_df follows the runner's prediction schema; the columns split, cohort, y_ref and p_ksi are used.
    method is "platt" or "intercept" (any other value raises KeyError).

    Checked here: every row must have split == "val" (2024 validation) and cohort == concordant_ibrs.
    Any other row raises ValueError; rows are never filtered out silently.

    Not checked here (the caller's responsibility): y_ref must hold the raw label y_raw, and
    source_sha256 must be the hash of the prediction file the rows come from. The fit_population value
    "val/concordant_ibrs/y_raw" is a fixed description of this contract, not the result of a check.

    The result of the fit is extended with arm, source_sha256, fit_population and the Python, NumPy
    and SciPy versions.
    """
    bad_split = set(pred_df["split"].unique()) - {VAL_SPLIT}
    bad_coh = set(pred_df["cohort"].unique()) - {EVAL_COHORT}
    if bad_split or bad_coh:
        raise ValueError(f"Calibration must be fitted on 2024 validation concordant_ibrs rows only; "
                         f"unexpected split={bad_split}, cohort={bad_coh}")
    fit = {"platt": fit_platt, "intercept": fit_intercept_only}[method]
    params = fit(pred_df["p_ksi"].to_numpy(), pred_df["y_ref"].to_numpy())
    import scipy, numpy
    params.update({"arm": arm, "source_sha256": source_sha256, "fit_population": "val/concordant_ibrs/y_raw",
                   "versions": {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__}})
    return params


def save_params(params, path):
    """Write parameters as JSON with sorted keys, so identical fits give byte-identical files."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, sort_keys=True)
