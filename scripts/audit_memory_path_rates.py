"""Compare fitting-contrast capacity at the shared rate pairs actually tried."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import witness_memory_product as solver
from autoformalism.research import witness_path_capacity as capacity
from autoformalism.research import witness_term_nomination as nomination
from autoformalism.research.ordered_driver_certificate import _lower
from autoformalism.research.scalar_family_screen import _samples
from autoformalism.staged_topology import content_hash
from scripts.run_public_cstr_discovery import checkpoint


def shared_slots(group: dict, menus: dict, term: dict) -> list[int]:
    """Verify the fitted family and menu agree on exactly which cells were tried."""
    slots = {}
    for route in ("both", "guided"):
        items = [
            (k, v)
            for k, v in group["families"].items()
            if v["route"] == route and v["term"] == term
        ]
        if len(items) != 1:
            raise ValueError("Expected one fitted family for this route and term")
        name, family = items[0]
        indices = family["indices"]
        listed = [s for s in menus[route] if s.startswith(name + "/")]
        if (
            not indices
            or len(set(indices)) != len(indices)
            or any(
                type(i) is not int or not 0 <= i < len(group["rates"]) for i in indices
            )
            or [f"{name}/{i:03}" for i in indices] != listed
        ):
            raise ValueError("Fitted family and menu indices differ")
        slots[route] = indices
    if slots["both"] != slots["guided"]:
        raise ValueError("The two fitted families had different budgets")
    return slots["both"]


def three_point_bounds(c, x):
    """Bracket error using two observed extrema and one other timestamp at a time.

    If row i equals L times the minimum-time row plus H times the maximum-time
    row, the same relation holds for all two-gain predictions. It gives a lower
    bound for a uniform error budget and, when signs allow, for the half-amplitude
    inequalities. Rational arithmetic uses the binary64 tabulated unit responses.
    """

    def det(a, b):
        return a[0] * b[1] - a[1] * b[0]

    rows = [_samples(row) for row in x]
    y = _samples(c.observed)
    scales = np.max(abs(x), axis=0)
    scaled = x / np.where(scales, scales, 1.0)
    first = int(np.argmax(np.max(abs(scaled), axis=1)))
    second = int(np.argmax(abs(det(scaled[first], scaled.T))))
    best = {"free": Fraction(0), "half_amplitude": Fraction(0)}
    support = {}
    for lo, hi in (c.extrema, (first, second)):
        base = det(rows[lo], rows[hi])
        if not base:
            continue
        for i, row in enumerate(rows):
            lmin, hmax = det(row, rows[hi]) / base, det(rows[lo], row) / base
            err = abs(y[i] - lmin * y[lo] - hmax * y[hi]) / (1 + abs(lmin) + abs(hmax))
            if err > best["free"]:
                best["free"], support["free"] = err, (lo, hi, i, lmin, hmax)
            if (lo, hi) != c.extrema or not y[lo] < 0 < y[hi]:
                continue
            bound = (lmin * y[lo] + hmax * y[hi]) / 2
            # At lo a prediction is <= ylo/2; at hi it is >= yhi/2.
            err = (
                bound - y[i]
                if lmin <= 0 <= hmax
                else y[i] - bound
                if hmax <= 0 <= lmin
                else Fraction(0)
            )
            if err > best["half_amplitude"]:
                best["half_amplitude"], support["half_amplitude"] = (
                    err,
                    (lo, hi, i, lmin, hmax),
                )
    return {
        k: {
            "lower_bound": _lower(val),
            "timestamp_indices": list(support[k][:3]) if k in support else [],
            "row_multipliers_exact": [str(s) for s in support[k][3:]]
            if k in support
            else [],
        }
        for k, val in best.items()
    }


def _cell(c, poly, a, d, nmse_denominator):
    columns = solver.response_columns(c.time, poly, a, d)
    lower = three_point_bounds(c, columns)
    out = {}
    for k, guided in (("free", False), ("half_amplitude", True)):
        try:
            # Same profilers used by capacity_audit()['paths']['joint'] and
            # ['guided_joint']. An unresolved companion must not erase either result.
            matrix = columns if guided else columns[:, [0, 1]]
            fit = capacity._profile(c, matrix, guided=guided)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as e:
            fit = {"status": "numerically_unresolved", "reason": str(e)}
        # Cauchy-Schwarz bounds sum of squared errors over the witness events
        # at a single knot. Round conservatively for the tabulated forward map.
        nmse_floor = None
        if fit["status"] == "verified":
            floor = max(
                0.0, fit["dual_lower_bound"] - 1e-8 * max(1.0, fit["dual_lower_bound"])
            )
            nmse_floor = _lower(Fraction(floor) ** 2 / nmse_denominator)
        out[k] = fit | {
            "three_timestamp_certificate": lower[k],
            "fitting_nmse_floor": nmse_floor,
        }
    return {"feedback": a, "decay": d, "profiles": out}


def summarize(rows):
    """Keep verified minima and bounds across unresolved rate cells distinct."""
    out = {}
    for mode in ("free", "half_amplitude"):
        verified = []
        lower = []
        counts = Counter()
        for row in rows:
            p = row["profiles"][mode]
            counts[p["status"]] += 1
            if p["status"] == "verified":
                verified.append((p["contrast_error_floor"], row, p))
            lower.append(
                max(
                    p.get("dual_lower_bound", 0.0),
                    p["three_timestamp_certificate"]["lower_bound"],
                )
            )
        info = {
            "rate_indices_exceeding_fitting_nmse_0_10": [
                row["index"]
                for row in rows
                if (row["profiles"][mode]["fitting_nmse_floor"] or 0.0) > 0.10
            ],
            "status_counts": dict(counts),
            "best_verified": None,
            "lower_bound_across_tested_rates": min(lower),
        }
        if verified:
            cost, row, p = min(verified, key=lambda r: r[0])
            info["best_verified"] = {
                k: row[k] for k in ("index", "feedback", "decay")
            } | {
                "contrast_error_floor": cost,
                "per_observation_error_floor": p["per_observation_error_floor"],
                "worst_time": p["worst_time"],
                "attained_extrema": p["minimax_at_extrema"],
            }
        out[mode] = info
    return out


def _polynomial(c, term, witness):
    left, right = term["inputs"]
    ca, cb = map(Fraction, term["centers"])
    polys = {
        k: nomination._product(
            tuple(v - ca for v in _samples(r["supplied"][left])),
            tuple(v - cb for v in _samples(r["supplied"][right])),
        )
        for k, r in c.rows.items()
    }
    val, _ = nomination._prefix(
        polys,
        witness | {"index": len(c.time) - 1},
        {k: r["time"] for k, r in c.rows.items()},
    )
    return np.asarray(val, float).reshape(-1, 3)


def experiment(root: Path, public: Path, output: Path, group_name: str = "even"):
    """Read a fitting receipt and training targets only for its eight fitting IDs."""
    if group_name not in {"even", "odd"}:
        raise ValueError("Unknown fitting group")
    plan = sealed_read(root / "plan.json")
    fit = sealed_read(root / group_name / "fitting.json")
    train_digest = hashlib.sha256((public / "train.json").read_bytes()).hexdigest()
    if (
        plan["protocol"] != "witness-memory-paths-1"
        or plan["guided_fraction"] != 0.5
        or fit["plan"] != plan["artifact_sha256"]
        or plan.get("public_train_sha256") != train_digest
    ):
        raise ValueError("Incompatible rate experiment or fitting receipt")
    for mod in (capacity, nomination, solver):
        path = Path(mod.__file__)
        if plan["code"].get(path.name) != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Fitting dependency differs: {path.name}")
    group = fit["group"]
    ids = set(group["events"])
    data = read_seal(public / "train.json")
    if (
        data["name"] != "train"
        or len(ids) != len(group["events"])
        or any(not k.startswith("train_") for k in ids)
    ):
        raise ValueError(
            "Expected distinct fitting event IDs in the training partition"
        )
    rows = [
        {
            "id": r["trajectory_id"],
            "time": r["time"],
            "targets": r["targets"],
            "supplied": r["external_inputs"] | r["auxiliaries"],
        }
        for r in data["rows"]
        if r["trajectory_id"] in ids
    ]
    if {r["id"] for r in rows} != ids or not rows or len(rows[0]["targets"]) != 1:
        raise ValueError("Incomplete or non-scalar fitting panel")
    target = next(iter(rows[0]["targets"]))
    scale = float(
        np.std(
            np.concatenate(
                [r["targets"][target] for r in sorted(rows, key=lambda r: r["id"])]
            )
        )
    )
    if not scale > 0 or scale != group["scale"]:
        raise ValueError("Fitting scale disagrees with training observations")
    proposal = nomination.nominate_terms(rows, target, list(rows[0]["supplied"]))
    if proposal != group["nomination"]:
        raise ValueError("Fitting data do not reproduce the original nomination")
    identity = sealed_write(
        output / "plan.json",
        {
            "protocol": "witness-memory-path-rate-audit-1",
            "post_hoc": True,
            "fitting_receipt": fit["artifact_sha256"],
            "fit_plan": plan["artifact_sha256"],
            "public_train_sha256": train_digest,
            "audit_code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "group": group_name,
            "fitting_events": sorted(ids),
            "target": target,
        },
    )
    results = []
    if group["witnesses"]:
        term = proposal["nominated"][0]
        indices = shared_slots(group, fit["menus"], term)
        for n, w in enumerate(group["witnesses"]):
            c = capacity.prepare_contrast(rows, target, w)
            poly = _polynomial(c, term, w)
            nmse_den = (
                len(rows)
                * len(c.time)
                * Fraction(float(group["scale"])) ** 2
                * sum(v * v for v in c.weights.values())
            )
            trials = []
            for i in indices:
                a, d = group["rates"][i]
                key = content_hash([identity["artifact_sha256"], w, term, i, a, d])
                cell = checkpoint(
                    output / f"witness-{n:02}" / "rates",
                    f"{i:03}",
                    key,
                    lambda a=a, d=d, c=c, poly=poly, den=nmse_den: _cell(
                        c, poly, a, d, den
                    ),
                )
                trials.append({"index": i, **cell})
            trigger = next(t for t in group["triggers"] if t["weights"] == w["weights"])
            results.append(
                {
                    "weights": w["weights"],
                    "weight_l1": c.norm,
                    "nmse_denominator": float(nmse_den),
                    "term": term,
                    "all_products_one_forcing_profile": trigger[
                        "one_common_forcing_profile"
                    ],
                    "indices": indices,
                    "rates": summarize(trials),
                }
            )
    return sealed_write(
        output / "summary.json",
        {
            "plan": identity["artifact_sha256"],
            "status": "complete" if results else "no_trigger",
            "scope": (
                "Relaxed contrast-only minimax on tabulated numerical responses. "
                "Full trajectory, quiet and turn constraints can increase error."
            ),
            "witnesses": results,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--public", required=True, type=Path)
    parser.add_argument("--group", choices=("even", "odd"), default="even")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.root / args.group / "contrast-rate-audit"
    result = experiment(args.root, args.public, output, args.group)
    print(
        json.dumps(
            {"status": result["status"], "summary": str(output / "summary.json")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
