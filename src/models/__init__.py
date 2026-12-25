"""Model adapters, one module per model family.

Each module defines:
- FAMILY: the family key used in configs.
- ENCODING_DEFAULT: the categorical encoding requested from the preprocessing factory.
- CANDIDATES: the candidate list, ordered from simplest to most complex. Each entry has an "id",
  the estimator "params", optionally an "encoding" that overrides ENCODING_DEFAULT, a
  "simplicity_rank" (1 = simplest, used by the simplicity selection rule) and an "order" (tie-break
  in that rule). Candidate ids are shared keys of configs, manifests, results and saved models.
- build_model(params, sampling): returns an unfitted estimator. Preprocessing is not part of the
  adapter; the runner builds it with the shared preprocessing factory.

CROSS_FAMILY_SIMPLICITY orders the families for the selection across families (LR < DT < RF < HGB).
The Dummy baseline is a reference only and takes no part in that selection.
"""
from . import lr, dt, rf, hgb, dummy
FAMILIES = {"lr": lr, "dt": dt, "rf": rf, "hgb": hgb, "dummy": dummy}
CROSS_FAMILY_SIMPLICITY = {"lr": 1, "dt": 2, "rf": 3, "hgb": 4}


def get_candidate(family, cand_id):
    """Return the candidate entry with id cand_id; raise KeyError for an unknown family or candidate id."""
    for c in FAMILIES[family].CANDIDATES:
        if c["id"] == cand_id:
            return c
    raise KeyError(f"{family}: no candidate with id {cand_id}")
