"""Post-study diagnostic for missing causal inputs, independent of the invitation.

The certificate is conditional on a deterministic, unique forward solution with
fixed shared preparation. It does not apply to mixed fallback routes. An edge is
treated as usable even if its fitted coefficient is zero. Each target is charged
once for groups indistinguishable after dropping *all* its unreachable inputs.
Do not add the overlapping individual-input bounds.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from math import isfinite, nextafter
from pathlib import Path

from autoformalism.research.integrated_forecast import inputs
from scripts.feedback_paths import graph, integrate
from scripts.function_revision import field, runner
from scripts.independent_verifier.training import Training
from scripts.model_discovery import forecast


def _numbers(values) -> tuple[float, ...]:
    result = tuple(float(x) for x in values)
    if not all(map(isfinite, result)):
        raise ValueError("Nonfinite design or observation")
    return result


def _key(row: dict, omitted: frozenset[str]) -> tuple:
    """Require exactly equal clocks, observed starts and every retained channel."""
    q = inputs(row)
    result = [_numbers(q["time"])]
    for role in ("initial", "inputs", "auxiliaries", "covariates"):
        result.append(
            tuple(
                (k, _numbers(v if role in ("inputs", "auxiliaries") else [v]))
                for k, v in sorted(q[role].items())
                if role == "initial" or k not in omitted
            )
        )
    return tuple(result)


def _groups(t: Training, aliases: tuple[str, ...]) -> list[list[int]]:
    names = frozenset(t.brief.keys[key] for key in aliases)
    groups = defaultdict(list)
    for i, row in enumerate(t.rows):
        groups[_key(row, names)].append(i)
    return list(groups.values())


def _score(t: Training, y: str, aliases: tuple[str, ...]) -> dict:
    """Pointwise within-group variance, weighted by group size and target SD."""
    target = t.brief.keys[y]
    scale = float(t.data.info["sd"][target])
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Undefined training SD")
    total = Fraction()
    matched = 0
    witnesses = []
    for group in _groups(t, aliases):
        if len(group) < 2:
            continue
        if len({_key(t.rows[i], frozenset()) for i in group}) < 2:
            continue
        matched += 1
        curves = [_numbers(t.rows[i]["targets"][target][1:]) for i in group]
        squared = Fraction()
        for sample in zip(*curves, strict=True):
            x = [Fraction(v) for v in sample]
            center = sum(x) / len(group)
            squared += sum((v - center) ** 2 for v in x)
        if squared:
            total += squared / len(curves[0])
            witnesses.append(group)
    bound = total / (len(t.rows) * Fraction(scale) ** 2)
    return {
        "matched_groups": matched,
        "positive_groups": witnesses,
        "nmse_floor": _down(bound),
    }


def _down(x: Fraction) -> float:
    """Round toward zero when serializing the exact nonnegative bound."""
    value = float(x)
    return nextafter(value, 0.0) if value > x else value


def inspect(t: Training, model: dict, addition: dict | None = None) -> dict:
    """Inspect one unmodified graph or its explicit function extension.

    Only clean, dense, common-preparation training packets are in scope.
    Zero or unavailable evidence does not exclude the need for another input.
    All returned group indices refer to training rows. No forecast or fit is run.
    """
    if t.noisy or not t.measured.all():
        return {"status": "unsupported_observations"}
    if t.brief.task.initialization != "common_hidden_preparation":
        return {"status": "unsupported_initialization"}
    base = graph.restore(t.brief, model)
    edges = base.edges
    if addition is not None:
        # The deployed extension checks both axes against the existing graph.
        field.validate(integrate.Field.build(t.brief, base), addition)
    for group in _groups(t, ()):
        for y in t.brief.y:
            name = t.brief.keys[y]
            if len({_numbers(t.rows[i]["targets"][name]) for i in group}) > 1:
                return {"status": "inconsistent_clean_repeats"}
    results = {}
    for y in t.brief.y:
        absent = tuple(s for s in t.brief.u if not graph.paths(edges, s, y))
        joint = _score(t, y, absent)
        individual = {
            s: joint.copy() if len(absent) == 1 else _score(t, y, (s,)) for s in absent
        }
        results[y] = {"joint": joint, "unreachable": individual}
    bounds = [Fraction(r["joint"]["nmse_floor"]) for r in results.values()]
    return {
        "status": "positive" if any(bounds) else "no_positive_bound",
        "nmse_floor": _down(sum(bounds) / len(bounds)),
        "targets": results,
    }


def discovery(packet: Path, root: Path, pin: str) -> dict:
    """Read a sealed pre-extension model and the same public training data."""
    t, result = forecast.model(packet, root, pin)
    selected = runner._ordinary(result)
    model = selected["fit"]["option"].get("model") if selected else None
    report = inspect(t, model) if model else {"status": "unsupported_parent"}
    return {"model": pin, "keys": t.brief.keys, **report}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("pin")
    args = parser.parse_args()
    result = discovery(args.packet, args.root, args.pin)
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
