"""Independent synthetic checks. Only this fixture layer specifies example worlds."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.verification_feedback.revise import record

from . import bayes, decision, protocol, worlds
from .geometry import Instrument, Panel, Policy, Space

SEED = 5913411
DRAWS = 32768
FIXED = 16384


def geometry():
    """A measured trace and a correlated proxy, with known residual directions."""
    time = 2 * np.pi * np.arange(24) / 24
    x = np.sqrt(2) * np.cos(time)
    r = 0.6 * x + 0.8 * np.sqrt(2) * np.sin(time)
    z = np.sqrt(2) * np.cos(2 * time)
    panel = Panel((Space.affine("participant", x), Space.affine("rival", r)))
    prior = bayes.centered_prior(np.array([x, r]), 0.0, 1.0)
    rule = Policy(0.1, 0.05 / 9, 0.95, contamination=0.01)
    return x, r, z, panel, prior, rule


def calibration(index: int) -> dict:
    """Compare true event frequencies and posterior bounds under each prior."""
    _, _, _, panel, prior, rule = geometry()
    rng = np.random.default_rng([SEED, 0, index])
    weights = prior.weights[index]
    which = rng.choice(len(weights), DRAWS, p=weights)
    mu = prior.centers[which] + prior.scales[which, None] * rng.normal(
        size=(DRAWS, panel.n)
    )
    y = mu + 0.1 * rng.standard_normal(mu.shape)
    prior_event = bayes.prior_bounds(panel, prior, rule)
    posterior = bayes.update(panel, prior, y, 0.1, rule).probability
    target = panel.margins(panel.distances(mu), rule) > 0
    lower, upper = posterior.lower[:, index], posterior.upper[:, index]
    midpoint = 0.5 * (lower + upper)
    bins = []
    for k in range(10):
        ix = np.minimum((midpoint * 10).astype(int), 9) == k
        if ix.any():
            bins.append(
                {
                    "bin": k,
                    "n": int(ix.sum()),
                    "truth": float(target[ix].mean()),
                    "average_lower": float(lower[ix].mean()),
                    "average_upper": float(upper[ix].mean()),
                }
            )
    return {
        "weights": weights.tolist(),
        "n": DRAWS,
        "bins": bins,
        "frequency": float(target.mean()),
        "mean_lower": float(lower.mean()),
        "mean_upper": float(upper.mean()),
        "prior_bounds": [
            float(prior_event.lower[index]),
            float(prior_event.upper[index]),
        ],
        "midpoint_brier": float(np.mean((target - midpoint) ** 2)),
        "prior_midpoint_brier": float(
            np.mean(
                (target - (prior_event.lower[index] + prior_event.upper[index]) / 2)
                ** 2
            )
        ),
        "worst_width": float(np.max(upper - lower)),
    }


def fixed() -> dict:
    """Null boundaries, common bias, variance assumptions and absolute mismatch."""
    x, r, z, panel, prior, base = geometry()
    normal = np.random.default_rng([SEED, 1]).normal(size=(FIXED, panel.n))
    no_bias = replace(base, contamination=0)
    sd = Instrument(0.1).effective(16)
    actual = Instrument(0.1, 0.25).effective(16)
    cases = {
        "clear": (x, sd, sd, no_bias),
        "weak_inside": (x + 0.099 * z, sd, sd, no_bias),
        "outside": (x + 0.101 * z, sd, sd, no_bias),
        "target_boundary": (x + 0.1 * z, sd, sd, no_bias),
        "rival_boundary": (0.125 * x, sd, sd, no_bias),
        "all_miss": (x + 0.35 * z, sd, sd, no_bias),
        "proxy": (r, sd, sd, no_bias),
        "correlation_known": (0.125 * x, actual, actual, no_bias),
        "correlation_ignored": (0.125 * x, actual, sd, no_bias),
        "bias_allowed": (0.1 * x, sd, sd, replace(no_bias, bias=0.08)),
        "bias_ignored": (0.1 * x, sd, sd, no_bias),
    }
    counts = {}
    for name, (mu, truth, assumed, rule) in cases.items():
        interference = 0.08 * x if name.startswith("bias_") else 0
        obs = mu + truth * normal + interference
        result = decision.evaluate(panel, prior, obs, assumed, rule)
        counts[name] = {
            "n": FIXED,
            "distance": panel.distances(mu)[0].tolist(),
            "actual_sd": truth,
            "assumed_sd": assumed,
            "allowance": rule.bias,
            "guard": int(result.passes_test.sum()),
            "posterior": int(result.passes_posterior.sum()),
            "combined": int(result.endorse.sum()),
        }
    return counts


def relay() -> dict:
    """Interchangeable stages and an exact passenger copy. Independent means."""
    t = np.log([2.0, 4.0])
    slow = 1 - np.exp(-t)
    fast = 0.5 * (1 - np.exp(-2 * t))
    # y=z-w in both serial realizations. A copy records the slower trace.
    sigma = 0.25
    sensor = worlds.Action(2, np.vstack([slow, fast, slow]), np.eye(2) * sigma**2)
    effect = float(np.exp(-t[0]) - np.exp(-2 * t[0]))

    def selective(off_target: float = 0.0):
        levels = np.array([[effect - off_target], [effect - off_target], [off_target]])
        return worlds.Action(2, levels, np.array([[2 * sigma**2]]))

    act = selective()
    w = np.full(3, 1 / 3)
    goal = 0.9
    q = 0.95
    needed = worlds.log_critical(q, 0.5, goal)
    testing = float((ndtri(0.95) + ndtri(goal)) ** 2)
    g1, g2 = sensor.gram(), act.gram()
    info = [float(g1[0, 0]), float(g2[1, 1])]
    binary = [worlds.measurement_count(k, needed) for k in info]
    optimum = worlds.allocate([sensor, act], w, q, goal, 160)

    def possible(total: int) -> list[dict]:
        scores = []
        for a in range(total + 1):
            b = total - a
            g = a * g1 + b * g2
            p = worlds.three_power(g, w, q)
            scores.append(
                {
                    "sensor_pairs": a,
                    "selective_pairs": b,
                    "power": p,
                    "under_swap": worlds.three_power(g, w, q, truth=1),
                    "under_copy": worlds.three_power(g, w, q, truth=2),
                }
            )
        return scores

    total = optimum["sufficient_cost"] // 2
    best_before = max(possible(total - 1), key=lambda m: m["power"])
    passing = [row for row in possible(total) if row["power"] >= goal]
    if (
        best_before["power"] >= goal
        or not passing
        or len(passing) != len(optimum["first_allocations"])
    ):
        raise ArithmeticError("Independent cost search disagrees")
    x = info[0] * binary[0]
    counterexample = worlds.relative_assessment(
        [(sensor, np.array([5.0, 5.0])), (act, np.array([10.0]))], w, q, 0.05, 0.01
    )
    return {
        "sensor_levels": sensor.predictions.tolist(),
        "selective": act.predictions.tolist(),
        "prior": w.tolist(),
        "posterior_threshold": q,
        "power_goal": goal,
        "ordinary_ceiling": worlds.ceiling(g1, w),
        "per_pair_information": info,
        "required_information": float(needed),
        "pair_counts": binary,
        "size_only": [worlds.measurement_count(k, testing) for k in info],
        "joint_at_binary_counts": worlds.three_power(
            binary[0] * g1 + binary[1] * g2, w, q
        ),
        "cost": optimum,
        "best_failing": best_before,
        "passing": passing,
        "missing_copy_false_rate": float(
            ndtr(0.5 * np.sqrt(x) - np.log(19.0) / np.sqrt(x))
        ),
        "allow_both_sides": [
            {
                "absolute_allowance": b,
                "binary_pairs": worlds.measurement_count(
                    float(selective(b).gram()[1, 1]), needed
                ),
            }
            for b in (0.0, 0.025, 0.05, 0.10, 0.125)
        ],
        "unknown_affine_rank": int(
            np.linalg.matrix_rank(np.column_stack((slow, slow * 0 + 1)))
        ),
        "correlated_counts": [
            {
                "rho": rho,
                "counts": [worlds.measurement_count(k, needed, rho) for k in info],
            }
            for rho in (0.0, 0.02, 0.05, 0.10)
        ],
        "absolute_mismatch": counterexample,
    }


def run(dest: Path, verify: bool = False) -> str:
    if dest.is_symlink():
        raise ValueError("Expected a regular control directory")
    with _lock(dest):
        header = protocol.code() | {
            "seed": SEED,
            "additional": {
                Path(f).name: ids.sha(Path(f)) for f in (__file__, worlds.__file__)
            },
        }
        receipt = record(dest, "plan", header, verify)
        tasks = {"calibration_" + str(i): lambda i=i: calibration(i) for i in range(3)}
        tasks.update({"fixed": fixed, "relay": relay})
        out = {}
        for tag, fn in sorted(tasks.items(), reverse=verify):
            value = fn()
            out[tag] = record(dest, tag, {"plan": receipt, "outcome": value}, verify)
        return record(dest, "manifest", {"plan": receipt, "controls": out}, verify)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
