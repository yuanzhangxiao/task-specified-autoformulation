"""Known answers for a crossed test of specification and family attribution."""

from __future__ import annotations

from collections import Counter
from itertools import product

import numpy as np

from scripts.mechanism_controls import LENGTH, RELIABILITY, SIGMA, TIME, _bank, _means
from scripts.specification_contrast import whiten
from scripts.specification_diagnosis import Region, diagnose, gaussian_region

# The first two pulses reproduce the earlier joint-claim experiment.
SEED = 4203
NULL_SEED = 874
N = 6000
DRAWS = 19999
DESIGNS = {"A": [1], "AB": [1, 3], "repeated": [1, 3] * 4}
ALPHA = 0.05


def _whiten(a: np.ndarray) -> np.ndarray:
    return whiten(TIME, a.T, SIGMA, LENGTH).T


def _evaluate(
    region: Region,
    original: np.ndarray,
    truth: np.ndarray,
    statements: np.ndarray,
    ids: np.ndarray,
) -> dict:
    """Score the conclusions against the generating rows, after diagnosis."""
    correct = (truth[ids] == statements).all(axis=1)
    covered = original[ids]
    decisions = {}
    rows = []
    for keep, asserted in zip(region.retained, statements, strict=True):
        key = (keep.tobytes(), asserted.tobytes())
        if key not in decisions:
            decisions[key] = diagnose(
                keep,
                truth == asserted,
                original,
                region.distances,
                gaussian_alpha=ALPHA,
            )
        rows.append(decisions[key])

    def counts(mask: np.ndarray) -> dict:
        return dict(Counter(rows[i]["action"] for i in np.flatnonzero(mask)))

    def flags(axis: str) -> np.ndarray:
        return np.array([r[axis]["status"] == "excluded" for r in rows])

    spec = flags("specification")
    family = flags("family")
    supported = np.array(
        [r["specification"]["status"] != "missing comparison" for r in rows]
    )
    review_s, review_f = [
        np.array([axis in r["recommend_review"] for r in rows])
        for axis in ("specification", "family")
    ]
    risk = (spec & correct) | (family & covered)
    return {
        "cross": [
            {
                "correct": c,
                "covered": f,
                "n": int(mask.sum()),
                "actions": counts(mask),
            }
            for c, f in product((True, False), repeat=2)
            if (mask := supported & (correct == c) & (covered == f)).any()
        ],
        "absent_support": int((~supported).sum()),
        "wrong_supported": int((~correct & supported).sum()),
        "detected_wrong": int((spec & ~correct).sum()),
        "correct": int(correct.sum()),
        "false_spec": int((spec & correct).sum()),
        "missing_family": int((~covered).sum()),
        "detected_family": int((family & ~covered).sum()),
        "false_family": int((family & covered).sum()),
        "false_accusation": int(risk.sum()),
        "review": {
            "detected_wrong": int((review_s & ~correct).sum()),
            "false_spec": int((review_s & correct).sum()),
            "detected_family": int((review_f & ~covered).sum()),
            "false_family": int((review_f & covered).sum()),
            "both": int((review_s & review_f & ~correct & ~covered).sum()),
            "either_false": int(((review_s & correct) | (review_f & covered)).sum()),
        },
        "ambiguity": {
            k: dict(Counter(r[k]["design"] for r in rows if "design" in r[k]))
            for k in ("specification", "family")
        },
    }


def simulate(heights: list[int], n: int = N, draws: int = DRAWS) -> dict:
    """Hold the system and fallible assertions fixed while varying the design."""
    bank, prior = _bank()
    rng = np.random.default_rng(SEED)
    ids = rng.choice(len(bank), size=n, p=prior)
    truth = bank[:, [0, 1, 3]].astype(bool)
    statements = truth[ids] ^ (rng.random((n, 3)) >= RELIABILITY)
    original = ~truth[:, 2]
    chol = np.linalg.cholesky(SIGMA**2 * np.exp(-abs(TIME[:, None] - TIME) / LENGTH))
    noise = np.hstack(
        [_whiten(rng.standard_normal((n, len(TIME))) @ chol.T) for _ in heights]
    )
    mu = np.hstack([_whiten(_means(bank, h)) for h in heights])
    region = gaussian_region(mu, mu[ids] + noise, seed=NULL_SEED, draws=draws)
    # Use all candidates to characterize limits of this schedule before
    # narrowing to the models compatible with any one set of observations.
    design = diagnose(
        np.ones(len(bank), bool),
        truth,
        original,
        region.distances,
        gaussian_alpha=ALPHA,
    )
    return {
        "n": n,
        "design": {"family": design["family"], "claims": design["claims"]},
        "heights": heights,
        "rank": region.rank,
        "models": len(mu),
        "true_kept": int(region.retained[np.arange(n), ids].sum()),
        "empty": int((~region.retained.any(axis=1)).sum()),
        "singleton": int((region.retained.sum(axis=1) == 1).sum()),
        # Keep the choice of mathematical drive out of the primary specification.
        "crossed": _evaluate(region, original, truth[:, :2], statements[:, :2], ids),
        "full": _evaluate(region, original, truth, statements, ids),
    }


def stress(n: int = N, draws: int = DRAWS) -> dict:
    """What if the widened bank is also wrong? Do not promise coverage here."""
    bank, _ = _bank()
    heights = DESIGNS["AB"]

    def predict(models: np.ndarray) -> np.ndarray:
        return np.hstack([_whiten(_means(models, h)) for h in heights])

    means = predict(bank)
    eps = np.random.default_rng(SEED + 1).standard_normal((n, means.shape[1]))
    # A continuous gain halfway between legal grid values; and a much faster
    # hidden response. Both obey the stated memory-only linear mechanism.
    other = predict(np.array([[0, 0.75, 0.5, 0], [0, 1, 8, 0]]))
    inside = np.flatnonzero(
        (bank[:, 0] == 0)
        & (bank[:, 1] == 0.5)
        & (bank[:, 2] == 0.5)
        & (bank[:, 3] == 0)
    ).item()
    r = np.zeros(len(bank))
    r[inside] = np.linalg.norm(means[inside] - other[0])
    compliant = (bank[:, 0] == 0) & (bank[:, 1] > 0)
    records = {}
    for label, y, radii in [
        ("off_grid", other[0], None),
        ("bounded_cell", other[0], r),
        ("fast_memory", other[1], None),
    ]:
        region = gaussian_region(
            means, y + eps, seed=NULL_SEED, draws=draws, radii=radii
        )
        keep = region.retained
        records[label] = {
            "n": n,
            "empty": int((~keep.any(axis=1)).sum()),
            "false_spec": int(
                (keep.any(axis=1) & ~keep[:, compliant].any(axis=1)).sum()
            ),
            "linear_grid_excluded": int(
                (keep.any(axis=1) & ~keep[:, bank[:, 3] == 0].any(axis=1)).sum()
            ),
            "cell_kept": int(keep[:, inside].sum()) if radii is not None else None,
        }
    return {"gain_radius": float(r[inside]), "cases": records}


def fast_response(n: int = N, draws: int = DRAWS) -> dict:
    """Cross a missing time scale with loss of measurements at the switches."""
    from scipy.special import ndtr, ndtri

    bank, _ = _bank()
    extra = bank[bank[:, 2] == 0.5].copy()
    extra[:, 2] = 60.0
    wider = np.vstack([bank, extra])
    actual = (wider == [0, 1, 60, 0]).all(axis=1).nonzero()[0].item()
    direct = (wider == [1, 0, 0, 0]).all(axis=1).nonzero()[0].item()
    chol = np.linalg.cholesky(SIGMA**2 * np.exp(-abs(TIME[:, None] - TIME) / LENGTH))
    rng = np.random.default_rng(SEED + 2)
    events = [_means(wider, h) for h in DESIGNS["AB"]]
    errors = [rng.standard_normal((n, TIME.size)) @ chol.T for _ in events]
    out = {}
    for name, mask in [
        ("complete", np.ones_like(TIME, bool)),
        ("without_switches", (TIME != 1) & (TIME != 4)),
    ]:

        def transform(rows: np.ndarray, keep: np.ndarray = mask) -> np.ndarray:
            return whiten(TIME[keep], rows[:, keep].T, SIGMA, LENGTH).T

        mu = np.hstack([transform(e) for e in events])
        y = mu[actual] + np.hstack([transform(e) for e in errors])
        d = float(np.linalg.norm(mu[actual] - mu[direct]))
        row = {"distance": d, "power_ceiling": float(ndtr(d + ndtri(ALPHA)))}
        for key, models in [("limited", bank), ("expanded", wider)]:
            region = gaussian_region(mu[: len(models)], y, seed=NULL_SEED, draws=draws)
            keep = region.retained
            ok = (models[:, 0] == 0) & (models[:, 1] > 0)
            any_ok = keep[:, ok].any(axis=1)
            # Evaluate the same policy for each distinct survivor set.
            unique, counts = np.unique(keep, axis=0, return_counts=True)
            decisions = [
                diagnose(
                    k,
                    ok[:, None],
                    models[:, 2] != 60,
                    region.distances,
                    gaussian_alpha=ALPHA,
                )
                for k in unique
            ]
            row[key] = {
                "reviews": sum(
                    int(c)
                    for c, decision in zip(counts, decisions, strict=True)
                    if "specification" in decision["recommend_review"]
                ),
                "need_data": sum(
                    int(c)
                    for c, decision in zip(counts, decisions, strict=True)
                    if "specification" in decision["need_better_data"]
                ),
                "n": n,
                "empty": int((~keep.any(axis=1)).sum()),
                "false_spec": int((keep.any(axis=1) & ~any_ok).sum()),
                "mixed": int((keep[:, ~ok].any(axis=1) & any_ok).sum()),
                "aliased_pair_kept": int((keep[:, actual] & keep[:, direct]).sum())
                if len(models) > actual
                else None,
            }
        out[name] = row
    return out
