"""Logistic regression adapter.

Candidates are L2-regularized logistic regressions with C in {1e-5, 1e-4, 1e-3, 1}; C = 1 is the baseline.
A smaller C means stronger shrinkage of the coefficients (not feature elimination), so the candidates are
ordered from the smallest C (simplest) to C = 1 (most complex). L2 is requested with l1_ratio = 0 because
the `penalty` argument is deprecated since scikit-learn 1.8 (the pinned version is 1.9.1).

All candidates share COMMON: solver newton-cholesky, max_iter 1000, l1_ratio 0 and tol 1e-4. build_model
rejects a C outside C_GRID, any change to the shared settings and any parameter that is not part of the
candidate definition. No class weights are used unless sampling == "class_weight", which sets
class_weight="balanced". Preprocessing (one-hot encoding and standard scaling, fitted on training rows
only) is built by the runner, not by this adapter.

Technical fallback. The runner takes the candidate parameters from CANDIDATES. A config can add an explicit
"technical_fallback": {"solver": "lbfgs", "reason": ...}; the runner accepts it for this family only and
passes solver="lbfgs" and fallback_reason to build_model. The fallback keeps C and every other setting and
requires a reason from TECHNICAL_REASONS. The config field is part of the config hash, so a fallback run has
its own hash, and the fallback is written to the run manifest. It exists to complete a fit that failed for a
technical reason; it is not a hyperparameter search, and poor validation performance is not a valid reason.

Internal solver switch. This is a different mechanism: when newton-cholesky runs into numerical problems
(for example a singular Hessian), scikit-learn switches to lbfgs inside the same fit, issues a warning and
leaves the `solver` attribute unchanged. convergence_record detects the switch from the warning text
("resort to lbfgs"), which depends on the pinned scikit-learn version, and reports internal_fallback = True
with solver_used = "lbfgs (internal fallback from newton-cholesky)". technical_fallback stays None.

Fit record. RecordedLogisticRegression stores the warnings raised during fit and the fit time on the
estimator; convergence_record returns them with the solver and convergence information.
"""
import time
import warnings

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

FAMILY = "lr"
ENCODING_DEFAULT = "onehot_scaled"
COMMON = {"solver": "newton-cholesky", "max_iter": 1000, "l1_ratio": 0.0, "tol": 1e-4}
C_GRID = [1e-5, 1e-4, 1e-3, 1.0]                      # in simplicity order
_IDS = ["lr_C1e-5", "lr_C1e-4", "lr_C1e-3", "lr_baseline"]
CANDIDATES = [{"id": i, "params": {"C": c, **COMMON}, "simplicity_rank": k + 1, "order": k + 1}
              for k, (i, c) in enumerate(zip(_IDS, C_GRID))]

FALLBACK_SOLVER = "lbfgs"
# Model performance is never a technical reason.
TECHNICAL_REASONS = ("memory_error", "non_convergence", "numerical_error")
# Substring of the internal-fallback warnings of scikit-learn 1.9.1 (sklearn/linear_model/_glm/_newton_solver.py).
_INTERNAL_FALLBACK_MARK = "resort to lbfgs"


class RecordedLogisticRegression(LogisticRegression):
    """LogisticRegression that records its own fit.

    Adds no hyperparameters, so get_params() is the same as for LogisticRegression. After fit the estimator
    has fit_warnings_ (category name and message, truncated to 500 characters, of each warning raised during
    fit) and fit_seconds_. The recorded warnings are issued again after the fit, so callers still see them.
    """
    technical_fallback = None   # set by build_model: {"solver": "lbfgs", "reason": ...}

    def fit(self, X, y, sample_weight=None):
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            super().fit(X, y, sample_weight=sample_weight)
        self.fit_seconds_ = round(time.perf_counter() - t0, 3)
        self.fit_warnings_ = [{"category": w.category.__name__, "message": str(w.message)[:500]} for w in caught]
        for w in caught:
            warnings.warn(w.message, stacklevel=2)
        return self


def build_model(params, sampling="natural"):
    """Build an unfitted RecordedLogisticRegression for one candidate.

    params must contain C; a missing C raises KeyError. It may also repeat the shared settings, which must
    equal COMMON. solver="lbfgs" requires a fallback_reason from TECHNICAL_REASONS, which is stored in
    technical_fallback. A C outside C_GRID, a changed shared setting, an unknown parameter or an invalid
    solver/fallback_reason combination raises ValueError.
    """
    p = {**COMMON, **params}
    reason = p.pop("fallback_reason", None)
    if p.get("l1_ratio", 0.0) != 0.0:
        raise ValueError("logistic regression is L2-only (l1_ratio must be 0)")
    if p["C"] not in C_GRID:
        raise ValueError(f"C is not in the candidate grid ({p['C']})")
    for k in ("max_iter", "l1_ratio", "tol"):
        if p[k] != COMMON[k]:
            raise ValueError(f"{k} is fixed at {COMMON[k]}; the fallback solver is not a hyperparameter search")
    extra = set(p) - set(COMMON) - {"C"}
    if extra:
        raise ValueError(f"parameters outside the candidate definition: {sorted(extra)}")
    if p["solver"] == COMMON["solver"]:
        if reason is not None:
            raise ValueError("fallback_reason is only allowed with the fallback solver")
    elif p["solver"] == FALLBACK_SOLVER:
        if reason not in TECHNICAL_REASONS:
            raise ValueError(f"lbfgs requires a technical reason; fallback_reason must be one of {TECHNICAL_REASONS}")
    else:
        raise ValueError("solver must be newton-cholesky (lbfgs only as a technical fallback)")
    if sampling == "class_weight":
        p["class_weight"] = "balanced"
    m = RecordedLogisticRegression(**p)
    if reason is not None:
        m.technical_fallback = {"solver": FALLBACK_SOLVER, "reason": reason}
    return m


def convergence_record(model):
    """Return the convergence record of a fitted model.

    converged is True when no non-convergence warning was recorded and n_iter < max_iter. Warnings that mark
    scikit-learn's internal switch to lbfgs set internal_fallback and are not counted as non-convergence
    warnings. solver_requested is the estimator's solver; solver_used equals it unless the internal switch
    happened, in which case it is "lbfgs (internal fallback from newton-cholesky)". This label never describes
    a technical fallback run, which is reported in technical_fallback. For an estimator without a fit record
    (no fit_warnings_), warnings_recorded is False and warnings is empty.
    """
    n_iter = int(max(model.n_iter_))
    ws = getattr(model, "fit_warnings_", None)
    recorded = ws is not None
    ws = ws or []
    internal = any(_INTERNAL_FALLBACK_MARK in w["message"] for w in ws)
    nonconv = [w for w in ws if w["category"] == ConvergenceWarning.__name__ and _INTERNAL_FALLBACK_MARK not in w["message"]]
    return {"C": float(model.C), "solver_requested": model.solver,
            "solver_used": f"{FALLBACK_SOLVER} (internal fallback from newton-cholesky)" if internal else model.solver,
            "internal_fallback": internal, "technical_fallback": getattr(model, "technical_fallback", None),
            "max_iter": int(model.max_iter), "n_iter": n_iter, "convergence_warnings": len(nonconv),
            "converged": (not nonconv) and n_iter < model.max_iter,
            "warnings": ws, "warnings_recorded": recorded, "fit_seconds": getattr(model, "fit_seconds_", None)}
