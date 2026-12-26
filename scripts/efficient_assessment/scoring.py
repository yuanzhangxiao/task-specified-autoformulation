"""Compare refined scores to complete classification and graph-truth labels."""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.special import softmax

from scripts.competing_hypotheses import prospective, proximity
from scripts.competing_hypotheses.evaluation import ALPHA
from scripts.ordered_assessment.storage import array_digest
from scripts.pathway_assessment import questions

from . import protocol, refinement

EPSILON = 0.01
DRAWS = 512
SCALES = (0.1, 0.5)
SEED = 864301


def compare_claims(
    keys: tuple[str, ...],
    claims: dict[str, questions.Answer],
    p: np.ndarray,
    truth: np.ndarray,
) -> dict:
    """Aggregate outcomes on fixed Boolean queries. Keep empty cases visible."""
    expected = np.column_stack([claims[k].conditional for k in keys])
    labels = np.array([claims[k].labels for k in keys]).T
    estimate = p @ labels
    true = labels[truth]
    decisions = np.column_stack([claims[k].status for k in keys])
    support = decisions == "support"
    challenge = decisions == "challenge"
    issued = ~np.isin(decisions, ("untested", "no_family_survives"))

    def metrics(selection):
        diff = estimate[selection] - expected[selection]
        return {
            "count": int(selection.sum()),
            "true": int(true[selection].sum()),
            "reference_brier_sum": float(
                np.sum((expected[selection] - true[selection]) ** 2)
            ),
            "brier_sum": float(np.sum((estimate[selection] - true[selection]) ** 2)),
            "absolute_sum": float(np.abs(diff).sum()),
            "maximum": float(np.max(np.abs(diff), initial=0.0)),
            "threshold_changes": int(
                np.sum(((estimate >= 0.95) != (expected >= 0.95))[selection])
            )
            + int(np.sum(((estimate <= 0.05) != (expected <= 0.05))[selection])),
        }

    return {
        "status": dict(Counter(decisions.ravel())),
        "wrong_support": int((support & ~true).sum()),
        "wrong_challenge": int((challenge & true).sum()),
        "all": metrics(np.ones_like(true)),
        "nonempty_testable": metrics(issued),
        "by_truth": {str(flag): metrics(true == flag) for flag in [True, False]},
    }


def measure(
    d: proximity.Design,
    g: prospective.Projection,
    prior: np.ndarray,
    sd: float,
    seed: tuple,
    *,
    n: int = DRAWS,
) -> tuple[dict, dict]:
    """Cache no fitted law in the outcome generator. The menu is already frozen."""
    rng = np.random.default_rng(seed)
    truth = rng.choice(len(d.points), size=n, p=prior)
    k, r = g.directions.shape
    y = g.directions[truth] / sd + rng.standard_normal((n, r))
    z = rng.chisquare(g.shared, size=n) if g.shared else np.zeros(n)
    oracle = prospective.evidence(d, g, prior, sd, y, z)
    posterior = softmax(oracle.log_mass, axis=1)
    labels = {key: tuple(key not in p.fails for p in d.points) for key in d.keys}
    reference = questions.summarize(oracle, labels)
    claims = {**reference.components, "entire": reference.entire}
    active = np.any(oracle.survives, axis=1)
    report = {
        "seed": list(seed),
        "draws": n,
        "sd": sd,
        "graphs": k,
        "distinct": len(g.aliases),
        "truth": {
            "compliant": int((truth == 0).sum()),
            "deletion_rival": int(sum(d.points[i].deletion and i != 0 for i in truth)),
            "expanded_rival": int(sum(not d.points[i].deletion for i in truth)),
        },
        "truth_excluded": int(np.sum(~oracle.survives[np.arange(n), truth])),
        "empty": int((~active).sum()),
        "survivors": array_digest(oracle.survives),
        "arms": {},
    }
    timings = {}
    orders = ["full", "random", "priority"]
    start = sum(seed) % len(orders)
    for mode in orders[start:] + orders[:start]:
        t = protocol.clock()
        menu = refinement.Menu.prepare(g, prior, sd, project=mode != "full")
        setup = protocol.elapsed(t)
        a = refinement.assess(
            menu,
            y,
            z,
            alpha=ALPHA,
            epsilon=EPSILON,
            random=np.random.default_rng((*seed, 1)) if mode == "random" else None,
        )
        timings[mode] = {"setup": setup, "total": protocol.elapsed(t)}
        diff = 0.5 * np.abs(posterior - a.probabilities).sum(axis=1)
        if (
            not np.array_equal(oracle.survives, a.survives)
            or not np.isfinite(diff).all()
            or not np.isfinite(a.error).all()
            or np.any(diff > a.error + 2.0e-11)
            or np.any(a.error > EPSILON)
        ):
            raise AssertionError(
                "Changed survivor set or violated posterior certificate"
            )
        report["arms"][mode] = {
            "projection": menu.basis.shape[1],
            "complete": int(a.full.sum()),
            "coordinates": int(a.work.sum()),
            "required": int(a.mandatory.sum()),
            "calls_histogram": {str(x): int(v) for x, v in Counter(a.full).items()},
            "tv_max": float(diff.max()),
            "tv_sum": float(diff.sum()),
            "certificate_max": float(a.error.max()),
            "certificate_sum": float(a.error.sum()),
            "posterior_sha256": array_digest(a.probabilities),
            "survival_disagreements": int((oracle.survives != a.survives).sum()),
            "clauses": compare_claims(d.keys, claims, a.probabilities, truth),
            "joint": compare_claims(("entire",), claims, a.probabilities, truth),
        }
    return report, timings


def study(d: proximity.Design, i: int, j: int, *, n: int = DRAWS) -> tuple[dict, dict]:
    """Freeze the geometry and reference prior before drawing new data."""
    if len(d.points) < 2:
        raise ValueError("The reference must have competition")
    t = protocol.clock()
    g = prospective.compress(d)
    prior = prospective.masses(d, np.ones(len(d.points), bool))
    times = {"geometry": protocol.elapsed(t)}
    dimension = g.directions.shape[1]
    record = {
        "index": [i, j],
        "keys": list(d.keys),
        "graphs": len(d.points),
        "distinct": len(g.aliases),
        "coordinates": dimension,
        "numerical_rank": int(np.linalg.matrix_rank(g.directions)) if dimension else 0,
        "orthogonal": g.shared,
        "menu": [
            {
                "name": p.name,
                "opposes": sorted(p.fails),
                "deletion": p.deletion,
                "prior": float(w),
                "prediction": array_digest(p.mean),
            }
            for p, w in zip(d.points, prior, strict=True)
        ],
        "results": [],
    }
    for level, sd in enumerate(SCALES):
        data, time = measure(d, g, prior, sd, (SEED, i, j, level), n=n)
        record["results"].append(data)
        times[str(sd)] = time
    return record, times
