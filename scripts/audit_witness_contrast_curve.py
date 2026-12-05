"""Audit attainable whole-event output contrasts after a one-product nomination."""

from __future__ import annotations

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import witness_quadratic_fit as solver
from autoformalism.research import witness_term_nomination as nomination
from autoformalism.research.ordered_driver_certificate import _lower
from autoformalism.research.scalar_family_screen import _samples


def fixed_rate_floor(t, observed, v, norm: float) -> dict:
    """Minimize max_j |observed_j - k*v_j| over k by interval intersection."""
    t, y, v = (np.asarray(arg, dtype=float) for arg in (t, observed, v))
    if (
        not len(t)
        or t.shape != y.shape
        or t.shape != v.shape
        or t.ndim != 1
        or not np.isfinite([*t, *y, *v, norm]).all()
        or norm <= 0
    ):
        raise ValueError("Expected aligned finite contrast and response vectors")
    best, support = -1.0, (0, 0)
    for i, (yi, vi) in enumerate(zip(y, v, strict=True)):
        if vi == 0:
            loss, j = abs(yi), i
        else:
            # Each pair gives the smallest common half-width of the gain intervals.
            losses = np.abs(v * yi - vi * y) / (abs(vi) + abs(v))
            j = int(np.argmax(losses))
            loss = losses[j]
        if loss > best:
            best, support = float(loss), (i, j)
    nonzero = v != 0
    gain = 0.0
    if nonzero.any():
        center = y[nonzero] / v[nonzero]
        radius = best / abs(v[nonzero])
        gain = float((np.max(center - radius) + np.min(center + radius)) / 2)
    replay = float(np.max(abs(y - gain * v)))
    if not np.isclose(best, replay, rtol=1e-8, atol=1e-9):
        raise ArithmeticError("Whole-contrast minimax replay failed")
    return {
        "contrast_error_floor": best,
        "per_observation_error_floor": best / norm,
        "attaining_contrast_gain": gain,
        "replayed_max_error": replay,
        "support": [
            {"time": float(t[i]), "contrast": float(y[i]), "unit_response": float(v[i])}
            for i in dict.fromkeys(support)
        ],
    }


def witness_audit(rows, target, terms, witness, feedback: float) -> dict:
    """Check sign reversals and the exact full-history forcing signatures."""
    weights = {k: Fraction(v) for k, v in witness["weights"].items()}
    norm = sum(abs(v) for v in weights.values())
    members = [rows[k] for k in weights]
    times = {r["id"]: r["time"] for r in members}
    t = members[0]["time"]
    if len(t) < 2 or any(x != t for x in times.values()):
        raise ValueError("A contrast requires identical time grids")
    names = sorted(members[0]["supplied"])
    targets = [_samples(r["targets"][target]) for r in members]
    y = [
        sum(w * v for w, v in zip(weights.values(), zs, strict=True))
        for zs in zip(*targets, strict=True)
    ]
    if y[witness["index"]] != Fraction(witness["weighted_output_residual"]):
        raise ValueError("Recorded witness differs from training observations")
    extremes = (y.index(min(y)), y.index(max(y)))
    reversal = max(Fraction(0), min(-min(y), max(y)))
    classes, products = {}, []
    for term in terms:
        left, right = term["inputs"]
        ca, cb = map(Fraction, term["centers"])
        traces, unit = {}, np.zeros(len(t))
        for row in members:
            signals, key = row["supplied"], row["id"]
            traces[key] = nomination._product(
                tuple(v - ca for v in _samples(signals[left])),
                tuple(v - cb for v in _samples(signals[right])),
            )
            x = np.column_stack([signals[n] for n in names])
            unit += float(weights[key]) * solver._product_column(
                np.asarray(t, float), x, feedback, names, term
            )
        coefficients, _ = nomination._prefix(
            traces, witness | {"index": len(t) - 1}, times
        )
        polynomial = iter(coefficients)
        bernstein = [
            s
            for a, b, c in zip(polynomial, polynomial, polynomial, strict=True)
            for s in (a, a + b / 2, a + b + c)
        ]
        lo, hi = min(bernstein), max(bernstein)
        pivot = next((v for v in bernstein if v), Fraction(0))
        signature = tuple(v / pivot for v in bernstein) if pivot else ()
        rep, scale = classes.setdefault(signature, (term["inputs"], pivot))
        observed_bound = max(map(abs, y)) if not pivot else reversal
        if not pivot:
            unit.fill(0.0)  # Exact rational cancellation removes convolution roundoff.
        products.append(
            {
                "term": term,
                "proportional_to": rep,
                "exact_factor": str(pivot / scale) if scale else None,
                "bernstein_range_exact": [str(lo), str(hi)],
                "uniform_sign_certified": lo >= 0 or hi <= 0,
                "any_rate_contrast_floor_exact": str(observed_bound)
                if lo >= 0 or hi <= 0
                else None,
                "any_rate_per_observation_floor": _lower(observed_bound / norm)
                if lo >= 0 or hi <= 0
                else None,
                "fixed_rate": fixed_rate_floor(
                    t, [float(v) for v in y], unit, float(norm)
                ),
            }
        )
    profile_count = sum(bool(signature) for signature in classes)
    common = bool(terms) and profile_count <= 1
    common_bound = None
    if common and all(p["uniform_sign_certified"] for p in products):
        common_bound = max(map(abs, y)) if not profile_count else reversal
    return {
        "weights": witness["weights"],
        "weight_l1": float(norm),
        "contrast_extrema": [
            {"time": t[i], "observed": float(y[i]), "observed_exact": str(y[i])}
            for i in extremes
        ],
        "nonzero_forcing_profile_classes": profile_count,
        "one_common_forcing_profile": common,
        "all_terms_any_rate_contrast_floor_exact": None
        if common_bound is None
        else str(common_bound),
        "all_terms_any_rate_per_observation_floor": None
        if common_bound is None
        else _lower(common_bound / norm),
        "products": products,
    }


def audit(root: Path, public: Path, group: str, feedback: float) -> dict:
    """Read the fitting receipt and its designated public training observations."""
    if group not in {"even", "odd"} or not np.isfinite(feedback):
        raise ValueError(
            "Expected a registered fitting group and finite fixed feedback"
        )
    plan = sealed_read(root / "plan.json")
    receipt = sealed_read(root / group / "fitting.json")
    train = public / "train.json"
    digest = hashlib.sha256(train.read_bytes()).hexdigest()
    if (
        plan["protocol"] != "witness-nonlinear-1"
        or receipt["plan"] != plan["artifact_sha256"]
        or digest != plan["public_inputs"]["train.json"]
    ):
        raise ValueError("Fitting receipt, public training file or protocol differs")
    g = receipt["group"]
    fitting_ids = set(g["events"])
    if len(fitting_ids) != len(g["events"]) or not all(
        k.startswith("train_") for k in fitting_ids
    ):
        raise ValueError("Invalid fitting event inventory")
    data = read_seal(train)
    if data["name"] != "train":
        raise ValueError("Expected the public training partition")
    rows = {
        r["trajectory_id"]: {
            "id": r["trajectory_id"],
            "time": r["time"],
            "targets": r["targets"],
            "supplied": r["external_inputs"] | r["auxiliaries"],
        }
        for r in data["rows"]
        if r["trajectory_id"] in fitting_ids
    }
    if fitting_ids != rows.keys() or not rows:
        raise ValueError("Fitting events missing")
    target = plan["structure"]["target"]
    proposal = nomination.nominate_terms(
        list(rows.values()), target, sorted(next(iter(rows.values()))["supplied"])
    )
    if proposal != g["nomination"]:
        raise ValueError("Fitting-event term nomination differs")
    return {
        "protocol": "witness-contrast-curve-audit-1",
        "post_hoc": True,
        "assumptions": (
            "Shared affine scalar target dynamics, with any existing linear input-"
            "driven memory and shared initialization that cancel in the weighted "
            "contrast. Centered products enter the target directly with shared "
            "gains. Their joint sign bound requires exact proportionality over "
            "every interval and a one-signed common forcing. The exponential "
            "response kernel is positive for every real feedback. Individual "
            "observation bounds divide by the L1 norm of the witness weights."
        ),
        "fixed_rate_method": (
            "Floating-point minimax on all fitting knots; support and attaining "
            "gain are provided for numerical replay."
        ),
        "plan": plan["artifact_sha256"],
        "fitting_receipt": receipt["artifact_sha256"],
        "public_train_sha256": digest,
        "group": group,
        "fitting_events": sorted(rows),
        "feedback": feedback,
        "target": target,
        "ranked_term": proposal["selected"],
        "witnesses": [
            witness_audit(
                rows, target, [c["term"] for c in proposal["candidates"]], w, feedback
            )
            for w in proposal["witnesses"]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--public", required=True, type=Path)
    parser.add_argument("--group", choices=("even", "odd"), default="even")
    parser.add_argument("--feedback", type=float, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.root, args.public, args.group, args.feedback)
    output = args.output or args.root / "contrast-audit.json"
    record = sealed_write(output, result)
    print(
        json.dumps(
            {"output": str(output), "artifact_sha256": record["artifact_sha256"]}
        )
    )


if __name__ == "__main__":
    main()
