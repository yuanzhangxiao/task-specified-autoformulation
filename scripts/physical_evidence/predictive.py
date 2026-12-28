"""Plan using distributions of future means, without seeing a sensor response."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.verification_feedback.revise import record

from . import bayes, budget_study, decision, protocol
from .geometry import Instrument, Panel, Policy

DRAWS = 16_384
SEED = 24_918_347
ATTEMPTS = 128
ERROR = 0.01


def given_claim(
    panel: Panel,
    prior: bayes.Mixture,
    vertex: int,
    rule: Policy,
    draws: int,
    rng: np.random.Generator,
) -> np.ndarray | None:
    """Rejection sample from the *joint* claim. No fallback to the model center."""
    panel.require_separation()
    if draws < 1 or not 0 <= vertex < len(prior.weights):
        raise ValueError("Need a positive sample count and a prior vertex")
    weights = prior.weights[vertex]
    kept = np.empty((draws, panel.n))
    amount = 0
    remaining = ATTEMPTS * draws
    while remaining:
        size = min(2048, remaining)
        component = rng.choice(len(weights), size, p=weights)
        noise = rng.standard_normal((size, panel.n))
        mu = prior.centers[component] + noise * prior.scales[component, None]
        panel.check_scale(mu, rule.low)
        ok = panel.margins(panel.distances(mu), rule) > 0
        selected = mu[ok][: draws - amount]
        kept[amount : amount + len(selected)] = selected
        amount += len(selected)
        if amount == draws:
            return kept
        remaining -= size
    return None


def yield_interval(
    event: tuple[float, float], sensitivity: tuple[float, float], rule: Policy
) -> tuple[float, float]:
    """Bracket the unconditional chance that this experiment will endorse."""
    a, b = event
    low, high = sensitivity
    if not (0 <= a <= b <= 1 and 0 <= low <= high <= 1):
        raise ValueError("Expected probability brackets")
    by_test = max(p * high + (1 - p) * rule.alpha for p in event)
    return a * low, min(1.0, by_test, b * high / rule.threshold)


def _vertex(
    panel: Panel,
    prior: bayes.Mixture,
    rule: Policy,
    instrument: Instrument,
    repeats: list[int],
    index: int,
    draws: int,
    tail: float,
    seed: list[int],
) -> dict:
    bounds = bayes.prior_bounds(panel, prior, rule)
    a = max(0.0, float(bounds.lower[index]) - 1e-12)
    b = min(1.0, float(bounds.upper[index]) + 1e-12)
    out = {"event": [a, b], "weights": prior.weights[index].tolist(), "seed": seed}
    rng = np.random.default_rng(seed)
    means = given_claim(panel, prior, index, rule, draws, rng)
    if means is None:
        return out | {"status": "rare_condition"}
    errors = rng.standard_normal(means.shape)
    plans = {}
    for r in repeats:
        sd = instrument.effective(r)
        totals = {"nominal": 0, "sensitivity": 0}
        for start in range(0, draws, 1024):
            here = slice(start, start + 1024)
            values = means[here] + sd * errors[here]
            result = decision.evaluate(panel, prior, values, sd, rule)
            totals["nominal"] += int(result.endorse.sum())
            totals["sensitivity"] += int(result.robust_endorse.sum())
        row = {}
        for mode, k in totals.items():
            lo, hi = budget_study.interval(k, draws, tail)
            row[mode] = {
                "successes": k,
                "rate": k / draws,
                "given_claim": [lo, hi],
                "unconditional": list(yield_interval((a, b), (lo, hi), rule)),
            }
        plans[str(r)] = row
    return out | {"status": "planned", "budgets": plans}


def run(
    question: protocol.Question,
    dest: Path,
    *,
    claims: int = 1,
    draws: int = DRAWS,
    verify: bool = False,
) -> dict:
    """One immutable question. Each prior vertex has its own restart point."""
    if dest.is_symlink() or draws < 1 or claims < 1:
        raise ValueError("Unexpected destination or simulation sizes")
    q = question
    levels = sorted({q.repeats, *q.alternatives})
    header = protocol.code() | {
        "program": ids.sha(Path(__file__)),
        "binomial": ids.sha(Path(budget_study.__file__)),
        "claims": claims,
        "question": ids.content_hash(q.model_dump()),
        "draws": draws,
        "simulation_error": ERROR,
        "levels": levels,
        "seed": SEED,
    }
    with _lock(dest):
        plan = record(dest, "plan", header, verify)
        if q.link != "unique_supported":
            return _end(
                dest, {"plan": plan, "status": "withheld", "reason": q.link}, verify
            )
        policy, device, panel = protocol.inputs(q)
        if reason := panel.blockage:
            return _end(
                dest, {"plan": plan, "status": "withheld", "reason": reason}, verify
            )
        try:
            _, prior = protocol.calibrated(q)
        except (ValueError, ArithmeticError) as exc:
            return _end(
                dest, {"plan": plan, "status": "withheld", "reason": str(exc)}, verify
            )
        size = len(prior.weights)
        tail = ERROR / (2 * claims * size * len(levels) * 2)
        out = {}
        for vertex in sorted(range(size), reverse=verify):
            tag = f"vertex_{vertex}"
            cache = dest / f"{tag}.json"
            args = {"plan": plan, "vertex": vertex, "tail": tail}
            if cache.exists() and not verify:
                body = ids.read(cache, read_json(cache)[ids.DIGEST])
                if any(body[k] != v for k, v in args.items()):
                    raise ValueError("Different predictive experiment")
            else:
                seed = [SEED, int(header["question"][:16], 16), vertex]
                body = args | _vertex(
                    panel, prior, policy, device, levels, vertex, draws, tail, seed
                )
                body[ids.DIGEST] = record(dest, tag, body, verify)
            out[tag] = body
        result = {
            "plan": plan,
            "vertices": {k: row[ids.DIGEST] for k, row in out.items()},
        }
        if any(x["status"] != "planned" for x in out.values()):
            return _end(dest, result | {"status": "rare_condition"}, verify)
        adequate = {
            mode: [
                r
                for r in levels
                if min(
                    x["budgets"][str(r)][mode]["given_claim"][0] for x in out.values()
                )
                >= q.target_power
            ]
            for mode in ("nominal", "sensitivity")
        }
        return _end(dest, result | {"status": "planned", "adequate": adequate}, verify)


def _end(dest: Path, body: dict, verify: bool) -> dict:
    return {**body, ids.DIGEST: record(dest, "prediction", body, verify)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--claims", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    q = protocol.Question.model_validate(read_json(args.question))
    print(
        json.dumps(
            run(q, args.dest, claims=args.claims, verify=args.verify), sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
