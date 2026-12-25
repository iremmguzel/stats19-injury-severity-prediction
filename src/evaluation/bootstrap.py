"""Paired collision-level bootstrap and the simplicity-based model selection rule.

Rows are casualties, but the resampling unit is the collision: all casualties of a drawn collision
enter a replicate together. To save memory, each replicate stores how many times every collision
was drawn (uint8 counts) instead of row indices, and a row's weight is the count of its collision.
This is equivalent to resampling collisions with replacement and keeping all of their casualties
(checked by a test).

File format and integrity:
- Counts refer to the sorted list of unique collision ids, so a file does not depend on row order:
  on loading, each row is mapped to its collision by lookup. Neither the order of rows within a
  collision nor the order of collisions changes the result.
- `load_bootstrap` checks that counts have shape (B, k), that every replicate draws exactly k
  collisions, that the collision list is unique, sorted and matches the hash in the JSON sidecar,
  and that the evaluation rows contain exactly the collisions of the file. In production mode it
  also requires B == N_BOOT and seed == EVAL_SEED.
- Each bootstrap file is generated once (`make_bootstrap_cells.py`) and reused for every comparison
  on that population, so paired differences are computed on identical resamples.
"""
import hashlib, json
import numpy as np
from sklearn.metrics import average_precision_score
from ..config import EVAL_SEED, N_BOOT


def _hash_list(values):
    return hashlib.sha256("\n".join(map(str, values)).encode()).hexdigest()


def make_cluster_bootstrap(collision_ids, B=N_BOOT, seed=EVAL_SEED):
    """Draw B bootstrap replicates of the unique collisions.

    Replicate b uses its own generator seeded with [seed, b], so any replicate can be reproduced
    independently of the others.
    """
    ids = np.asarray(collision_ids).astype(str)
    clusters, inv = np.unique(ids, return_inverse=True)          # sorted unique collision ids
    k = len(clusters)
    counts = np.empty((B, k), dtype=np.uint8)
    for b in range(B):
        c = np.bincount(np.random.default_rng([seed, b]).integers(0, k, k), minlength=k)
        if c.max() > 255:
            raise OverflowError("A collision was drawn more than 255 times; uint8 counts would overflow")
        counts[b] = c
    return {"counts": counts, "inv": inv, "clusters": clusters, "seed": seed, "B": B, "k": k,
            "clusters_sha256": _hash_list(clusters)}


def save_bootstrap(bs, path, extra_meta=None):
    """Write counts and collision ids to `path` (.npz) and the metadata to `path`.json."""
    np.savez_compressed(path, counts=bs["counts"], clusters=bs["clusters"].astype(str))
    meta = {"seed": bs["seed"], "B": bs["B"], "k": bs["k"], "clusters_sha256": bs["clusters_sha256"], **(extra_meta or {})}
    json.dump(meta, open(str(path) + ".json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def load_bootstrap(path, collision_ids, production=True):
    """Load a bootstrap file, run the integrity checks and map evaluation rows to collisions."""
    z = np.load(path, allow_pickle=False)
    meta = json.load(open(str(path) + ".json", encoding="utf-8"))
    counts, clusters = z["counts"], z["clusters"].astype(str)
    B, k = meta["B"], meta["k"]
    if counts.shape != (B, k) or len(clusters) != k:
        raise ValueError(f"Bootstrap array shape is invalid: {counts.shape} vs ({B}, {k})")
    if not np.all(counts.sum(axis=1) == k):
        raise ValueError("Bootstrap replicate totals are not equal to k")
    if len(np.unique(clusters)) != k or not np.all(clusters[:-1] < clusters[1:]):
        raise ValueError("Collision list is not unique and sorted")
    if _hash_list(clusters) != meta["clusters_sha256"]:
        raise ValueError("NPZ and JSON are inconsistent (collision list hash)")
    if production and (B != N_BOOT or meta["seed"] != EVAL_SEED):
        raise ValueError(f"Production mode requires B = {N_BOOT} and seed = {EVAL_SEED}")
    ids = np.asarray(collision_ids).astype(str)
    inv = np.searchsorted(clusters, ids)
    if np.any(inv >= k) or np.any(clusters[np.minimum(inv, k - 1)] != ids):
        raise ValueError("The evaluation set contains collisions that are not in the bootstrap file")
    if len(np.unique(inv)) != k:
        raise ValueError("Some collisions in the bootstrap file are not in the evaluation set")
    return {"counts": counts, "inv": inv, "clusters": clusters, **meta}


def row_weights(bs, b):
    """Row weights of replicate b: how many times each row's collision was drawn."""
    return bs["counts"][b][bs["inv"]].astype(float)


def iter_weights(bs):
    for b in range(bs["B"]):
        yield row_weights(bs, b)


def ap_w(y, p, w):
    """Weighted average precision; rows that were not drawn (weight 0) are excluded."""
    m = w > 0
    return average_precision_score(y[m], p[m], sample_weight=w[m])


def brier_w(y, p, w):
    return float(np.sum(w * (p - y) ** 2) / np.sum(w))


def paired_delta(y, pa, pb, bs, metric="ap"):
    """Paired difference delta = metric(a) - metric(b) with a 95% bootstrap percentile interval.

    Both models are evaluated on the same replicates. For AP a positive delta favours a; for the
    Brier score, where lower is better, a negative delta favours a.
    """
    f = ap_w if metric == "ap" else brier_w
    y = np.asarray(y, float)
    one = np.ones(len(y))
    d0 = f(y, pa, one) - f(y, pb, one)
    ds = np.array([f(y, pa, w) - f(y, pb, w) for w in iter_weights(bs)])
    return {"delta": float(d0), "lo": float(np.percentile(ds, 2.5)), "hi": float(np.percentile(ds, 97.5))}


def select_by_simplicity(y, preds, candidates, bs):
    """Pre-registered simplicity rule for choosing among candidate models.

    preds: {id: predicted probabilities}; candidates: [{"id", "simplicity_rank", "order"}], where a
    smaller simplicity_rank means a simpler model.

    1. The reference is the candidate with the highest AP; ties go to the simpler candidate, then to
       the smaller `order`.
    2. For every other candidate, delta = AP(reference) - AP(candidate) with a paired 95% bootstrap
       percentile interval. A candidate whose interval contains zero is kept in the set S; the
       reference is always in S.
    3. The selected model is the simplest member of S; ties go to the higher AP, then to the
       smaller `order`.

    This is a practical preference that avoids unnecessarily complex models. It is not a test of
    statistical equivalence: an interval that contains zero does not show that two candidates
    perform equally well.
    """
    y = np.asarray(y, float)
    ap = {c["id"]: float(average_precision_score(y, preds[c["id"]])) for c in candidates}
    b = max(candidates, key=lambda c: (ap[c["id"]], -c["simplicity_rank"], -c["order"]))["id"]
    rows = []
    for c in candidates:
        if c["id"] == b:
            rows.append({**c, "ap": ap[b], "delta": 0.0, "lo": 0.0, "hi": 0.0, "in_S": True})
            continue
        d = paired_delta(y, preds[b], preds[c["id"]], bs, "ap")
        rows.append({**c, "ap": ap[c["id"]], **d, "in_S": bool(d["lo"] <= 0 <= d["hi"])})
    S = [r for r in rows if r["in_S"]]
    chosen = min(S, key=lambda r: (r["simplicity_rank"], -r["ap"], r["order"]))
    return {"best_ap": b, "selected": chosen["id"], "table": rows}


def select_across_model_families(y, winners, bs, families=None):
    """Apply the simplicity rule across model families.

    winners: {family: predictions of the model selected within that family}. The simplicity order
    is src.models.CROSS_FAMILY_SIMPLICITY (LR < DT < RF < HGB). The Dummy baseline is not a
    candidate: any family outside that order raises ValueError.
    """
    from ..models import CROSS_FAMILY_SIMPLICITY as R
    fams = list(winners) if families is None else list(families)
    bad = [f for f in fams if f not in R]
    if bad:
        raise ValueError(f"Invalid family for cross-family selection: {bad} (allowed: {sorted(R)})")
    cands = [{"id": f, "simplicity_rank": R[f], "order": R[f]} for f in fams]
    return select_by_simplicity(y, {f: winners[f] for f in fams}, cands, bs)
