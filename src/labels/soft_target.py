"""Soft-label targets. Knows nothing about features, weights, models or splits.

y_raw  = 1[severity in {1 fatal, 2 serious}]
y_soft = 1 for a fatality; otherwise the DfT casualty_adjusted_severity_serious probability
invalid (soft_invalid) = not fatal and the probability is missing or outside [0, 1] -> y_soft = NaN; the row is KEPT
(the E4 experiment drops such rows with its own row filter). The labelling step calls this function, so the rule is
written in one place.
"""
import numpy as np
import pandas as pd

FATAL, SERIOUS, SLIGHT = 1, 2, 3          # STATS19 casualty_severity codes (data guide)
VALID_CODES = (FATAL, SERIOUS, SLIGHT)


def make_targets(casualty_severity, adjusted_serious):
    sev = pd.Series(np.asarray(casualty_severity))
    q = pd.Series(np.asarray(adjusted_serious, dtype=float))
    if len(sev) != len(q):
        raise ValueError("input lengths differ")
    if not sev.isin(VALID_CODES).all():
        raise ValueError(f"unexpected severity code: {sorted(set(sev[~sev.isin(VALID_CODES)]))}")
    fatal = (sev == FATAL).to_numpy()
    qv = q.to_numpy()
    q_ok = ~np.isnan(qv) & (qv >= 0) & (qv <= 1)
    invalid = ~fatal & ~q_ok
    y_soft = np.where(fatal, 1.0, qv)
    y_soft[invalid] = np.nan
    return pd.DataFrame({"y_raw": sev.isin([FATAL, SERIOUS]).to_numpy().astype("int8"),
                         "y_soft": y_soft, "soft_invalid": invalid})
