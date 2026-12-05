"""Find exact superposition witnesses for a shared affine ODE using fitting events."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, pairwise
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import construction_affine_family_consistency as affine
from autoformalism.research.ordered_driver_certificate import _lower
from autoformalism.research.scalar_family_screen import _samples
from scripts import run_turn_constrained_memory as trial

WIDTH = 4
ASSUMPTIONS = (
    "Shared affine state and output equations with common coefficients, "
    "supplied forcing entering affinely, and a common hidden preparation. "
    "An affine initializer of the recorded initial arguments also suffices. "
    "If initial arguments agree, any shared deterministic initializer of them "
    "preserves this witness. Input-dependent coefficients, nonlinear output maps, "
    "or independent fitted hidden initials fall outside this certificate."
)


def _find_group(members: list[dict], names: list[str], target: str) -> dict:
    """Search inclusion-minimal relations on up to four equal-grid events."""
    ids = [r["id"] for r in members]
    n = len(ids)
    time = members[0]["time"]
    y = [_samples(r["targets"][target]) for r in members]
    if any(len(v) != len(time) for v in y):
        raise ValueError("Target length differs from time grid")
    # Sum of weights zero cancels shared offsets and common hidden initials.
    equations = {tuple(Fraction(1) for _ in members), tuple(v[0] for v in y)}
    initial = [[v[0] for v in y]]
    for name in names:
        traces = [_samples(row["supplied"][name]) for row in members]
        if any(len(v) != len(time) for v in traces):
            raise ValueError("Supplied history length differs from time grid")
        equations.update(zip(*traces, strict=True))
        initial.append([v[0] for v in traces])
    # Reduce once before checking the candidate subsets. Every knot equation is
    # represented; a match of only initial and final input values is insufficient.
    basis, pivots = affine._rref([list(e) for e in sorted(equations)], n)
    basis = basis[: len(pivots)]
    record = {"events": ids, "rank": len(pivots), "nullity": n - len(pivots)}
    checked, relations, best, greatest = 0, 0, None, Fraction(0)
    if n > len(pivots):
        for width in range(2, min(WIDTH, n) + 1):
            for idx in combinations(range(n), width):
                checked += 1
                sub = [[r[i] for i in idx] for r in basis]
                null = affine._null_vectors(sub, width)
                if len(null) != 1 or not all(null[0]):
                    continue
                relations += 1
                weights = [w / null[0][-1] for w in null[0]]
                obs = [y[i] for i in idx]
                errors = [
                    sum(w * v for w, v in zip(weights, values, strict=True))
                    for values in zip(*obs, strict=True)
                ]
                at = max(range(len(errors)), key=lambda t: abs(errors[t]))
                bound = abs(errors[at]) / sum(map(abs, weights))
                if bound > greatest:
                    greatest = bound
                    best = {
                        "weights": {
                            ids[i]: str(w) for i, w in zip(idx, weights, strict=True)
                        },
                        "time": time[at],
                        "index": at,
                        "observed_target": {
                            ids[i]: members[i]["targets"][target][at] for i in idx
                        },
                        "weighted_output_residual": str(errors[at]),
                        "initial_arguments_identical": all(
                            len({v[i] for i in idx}) == 1 for v in initial
                        ),
                        "lower_bound_exact": str(bound),
                        "max_error_lower_bound": _lower(bound),
                    }
    return record | {
        "subsets_examined": checked,
        "relations": relations,
        "witness": best,
    }


def search(fitting: list[dict], target: str, names: list[str]) -> list[dict]:
    """Find exact forcing relations on matching time grids."""
    groups = defaultdict(list)
    ids = [r["id"] for r in fitting]
    if (
        not fitting
        or len(fitting) > 8
        or len(set(ids)) != len(ids)
        or any(not isinstance(k, str) or not k.startswith("train_") for k in ids)
        or len(set(names)) != len(names)
    ):
        raise ValueError(
            "Expected one to eight distinct training events and unique inputs"
        )
    for row in sorted(fitting, key=lambda r: r["id"]):
        grid = _samples(row["time"])
        if not grid or any(b <= a for a, b in pairwise(grid)):
            raise ValueError("Expected strictly increasing nonempty time grids")
        if set(row["supplied"]) != set(names) or set(row["targets"]) != {target}:
            raise ValueError("All supplied inputs and the observed target are required")
        groups[grid].append(row)
    result = []
    for group in groups.values():
        try:
            result.append(_find_group(group, names, target))
        except affine._Unsupported as exc:
            result.append({"events": [r["id"] for r in group], "unresolved": str(exc)})
    return result


def experiment(root: Path, public: Path) -> dict:
    """Audit the eight fitting events independently of the promotion experiment."""
    source = read_seal(public / "specification.json")
    units, reason = trial.prior.contract(
        source, (public / "proposer_prompt.txt").read_text()
    )
    policy = {
        "protocol": "affine-forcing-superposition-1",
        "maximum_width": WIDTH,
        "assumptions": ASSUMPTIONS,
        "code": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(affine.__file__))
        },
    }
    if reason:
        return sealed_write(
            root / "summary.json", policy | {"status": "unsupported", "reason": reason}
        )
    rows = trial.prior.fixed.pilot.load_rows(public, "train")
    ids = trial._panels(rows)["fitting"]
    fitting = [rows[k] for k in ids]
    target = source["targets"][0]
    groups = search(fitting, target, source["external_inputs"])
    plan = sealed_write(
        root / "plan.json",
        policy
        | {
            "fitting_events": ids,
            "training_evidence": trial.prior.fixed.content_hash(fitting),
            "public_contract": trial.prior.fixed.content_hash(source),
        },
    )
    return sealed_write(
        root / "summary.json",
        {
            "plan": plan["artifact_sha256"],
            "status": "partial"
            if any("unresolved" in g for g in groups)
            else "complete",
            "target": target,
            "unit": units[target],
            "groups": groups,
            "max_error_lower_bound": max(
                (
                    g["witness"]["max_error_lower_bound"]
                    for g in groups
                    if g.get("witness")
                ),
                default=0.0,
            ),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    with _lock(args.root):
        print(json.dumps(experiment(args.root, args.public), indent=2))


if __name__ == "__main__":
    main()
