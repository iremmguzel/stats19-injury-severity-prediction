"""Shared evaluation metrics used by every experiment.

`evaluate()` reports discrimination (average precision, ROC AUC), the Brier score, calibration
(intercept, slope, ECE, binned Murphy decomposition, reliability table) and, optionally,
confusion-matrix metrics at a fixed threshold.

Binning and clipping rules:
- Bin edges are the interior quantiles of the predictions (deciles with the default 10 bins).
  Identical probabilities always fall into the same bin, duplicate edges are merged and empty
  bins are dropped, so the number of bins actually used is reported as `n_bins`.
- Logit-scale calculations (calibration intercept and slope) clip p to [EPS, 1 - EPS] and report
  the number of clipped predictions. AP, Brier score and ECE use the unclipped probabilities.
- Pointwise 95% bootstrap percentile intervals for the observed rate in each reliability bin use
  collision-level bootstrap row weights (see `bootstrap.py`) while the bin edges stay fixed.
"""
import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from ..config import EPS, N_BINS


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _irls(X, y, offset=None, w=None, iters=50):
    """Unpenalised logistic regression fitted by Newton-Raphson (IRLS).

    X is an n x k design matrix that already contains the intercept column.
    """
    n, k = X.shape
    off = np.zeros(n) if offset is None else offset
    w = np.ones(n) if w is None else w
    b = np.zeros(k)
    for _ in range(iters):
        eta = X @ b + off
        mu = expit(eta)
        W = w * mu * (1 - mu)
        g = X.T @ (w * (y - mu))
        H = X.T @ (X * W[:, None])
        # A small diagonal term stabilises the Newton solve.
        step = np.linalg.solve(H + 1e-12 * np.eye(k), g)
        b = b + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return b


def calibration_intercept_slope(y, p, w=None):
    """Calibration intercept and slope (Van Calster et al., 2016; 2019).

    The intercept is estimated with the slope fixed at 1 (logit(p) enters as an offset), so it is
    defined even for constant predictions. The slope is the coefficient of logit(p) in a logistic
    regression of y on logit(p).
    """
    lp = _logit(p)
    n_clipped = int(np.sum((p < EPS) | (p > 1 - EPS)))
    a = _irls(np.ones((len(y), 1)), y, offset=lp, w=w)[0]
    # If [1, logit(p)] is not full rank (e.g. a prior-only dummy model that predicts a constant),
    # the slope is undefined: report NaN and a flag rather than an artificial number.
    # The rank is checked on every k-th row so that the check stays cheap for large inputs.
    Xs = np.column_stack([np.ones(len(y)), lp])
    defined = bool(np.ptp(lp) > 1e-12 and np.linalg.matrix_rank(Xs[:: max(1, len(y) // 100_000)]) == 2)
    if defined:
        b0, b1 = _irls(Xs, y, w=w)
    else:
        b0 = b1 = np.nan
    return {"cal_intercept": float(a), "cal_slope": float(b1), "cal_slope_intercept": float(b0),
            "cal_slope_defined": defined, "n_clipped": n_clipped}


def quantile_bins(p, n_bins=N_BINS):
    """Assign predictions to quantile bins.

    Returns (bin index in 0..K-1, interior bin edges). Duplicate edges are merged, identical
    probabilities share a bin and empty bins are removed by re-indexing.
    """
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)[1:-1]))
    b = np.searchsorted(edges, p, side="right")          # equal values land in the same bin
    _, b = np.unique(b, return_inverse=True)             # drop empty bins, re-index to 0..K-1
    return b, edges


def reliability(y, p, bins, w=None):
    """Weighted count, mean prediction and observed event rate per bin.

    An empty bin (possible under bootstrap weights) has weight 0, and both of its averages are NaN.
    """
    w = np.ones(len(y)) if w is None else w
    K = bins.max() + 1
    n = np.bincount(bins, weights=w, minlength=K)
    with np.errstate(invalid="ignore", divide="ignore"):
        pbar = np.where(n > 0, np.bincount(bins, weights=w * p, minlength=K) / n, np.nan)
        obar = np.where(n > 0, np.bincount(bins, weights=w * y, minlength=K) / n, np.nan)
    return n, pbar, obar


def ece_and_murphy(y, p, bins, w=None):
    """Expected calibration error and the binned Murphy decomposition of the Brier score.

    The decomposition is exact for bin-mean predictions. It recovers the original Brier score when
    predictions are constant within each bin. Otherwise, it is generally an approximation
    (`murphy_approx_brier` = REL - RES + UNC).
    """
    w = np.ones(len(y)) if w is None else w
    n, pbar, obar = reliability(y, p, bins, w)
    N = n.sum()
    ybar = np.sum(w * y) / N
    ece = float(np.sum(n / N * np.abs(obar - pbar)))
    rel = float(np.sum(n / N * (pbar - obar) ** 2))
    res = float(np.sum(n / N * (obar - ybar) ** 2))
    unc = float(ybar * (1 - ybar))
    return {"ece": ece, "murphy_rel": rel, "murphy_res": res, "murphy_unc": unc, "murphy_approx_brier": rel - res + unc}


def threshold_metrics(y, p, thr):
    """Confusion-matrix metrics at a fixed threshold (p >= thr is positive); undefined ratios are 0."""
    yhat = (p >= thr).astype(int)
    tp = int(np.sum((yhat == 1) & (y == 1)))
    fp = int(np.sum((yhat == 1) & (y == 0)))
    fn = int(np.sum((yhat == 0) & (y == 1)))
    tn = int(np.sum((yhat == 0) & (y == 0)))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"threshold": float(thr), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "accuracy": (tp + tn) / len(y),
            "precision": prec, "recall": rec, "f1": f1}


def f1_optimal_threshold(y, p):
    """Threshold that maximises F1 on the given predictions.

    Callers pass validation predictions only (2024, evaluation cohort); the resulting threshold is
    then frozen for every later evaluation, including the final test.
    """
    prec, rec, thr = precision_recall_curve(y, p)
    # precision and recall have one more element than the thresholds; the last point has no threshold.
    f1 = np.where(prec[:-1] + rec[:-1] > 0, 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-300), 0)
    return float(thr[int(np.argmax(f1))])


def evaluate(y, p, threshold=None, boot_weights=None, n_bins=N_BINS):
    """Compute the shared metric set.

    boot_weights: optional (B x n) collision-bootstrap row weights. When given, the reliability
    table also contains pointwise 95% bootstrap percentile intervals for the observed rate in each bin.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    out = {"n": int(len(y)), "pos_rate": float(y.mean()), "mean_pred": float(p.mean()), "obs_rate": float(y.mean()),
           "ap": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
           "brier": float(np.mean((p - y) ** 2))}
    out.update(calibration_intercept_slope(y, p))
    bins, edges = quantile_bins(p, n_bins)
    out.update(ece_and_murphy(y, p, bins))
    out["n_bins"] = int(bins.max() + 1)
    n, pbar, obar = reliability(y, p, bins)
    rel = {"bin": list(range(len(n))), "n": n.astype(int).tolist(), "mean_pred": pbar.tolist(), "obs_rate": obar.tolist()}
    if boot_weights is not None:
        # A bin can be empty in a bootstrap replicate (NaN); n_valid_boot counts the usable replicates per bin.
        ob = np.array([reliability(y, p, bins, w)[2] for w in boot_weights])
        rel["obs_lo"] = np.nanpercentile(ob, 2.5, axis=0).tolist()
        rel["obs_hi"] = np.nanpercentile(ob, 97.5, axis=0).tolist()
        rel["n_valid_boot"] = np.sum(~np.isnan(ob), axis=0).astype(int).tolist()
    out["reliability"] = rel
    if threshold is not None:
        out.update(threshold_metrics(y, p, threshold))
    return out
