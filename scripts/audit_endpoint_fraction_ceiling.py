"""Bound both reversal amplitudes under fitting-event endpoint, turn and quiet rows."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.linalg import qr
from scipy.optimize import linprog

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import witness_endpoint_fit as ep
from autoformalism.research.affine_direction_certificate import _outward
from autoformalism.research.construction_affine_family_consistency import (
    _rref,
    _Unsupported,
)
from scripts import run_memory_fraction_search as prior


def _dual(matrix, rhs, objective, indices):
    """Solve the proposed dual support exactly, and verify cancellation and signs."""
    indices = list(map(int, indices))
    if not indices or len(indices) > len(objective) + 1:
        return None
    n = len(indices)
    rows = [[Fraction(matrix[i, j]) for i in indices] for j in range(len(objective))]
    augmented = [[*v, Fraction(c)] for v, c in zip(rows, objective, strict=True)]
    reduced, pivots = _rref(augmented, n)
    weights = [Fraction(0)] * n
    for row, pivot in zip(reduced[: len(pivots)], pivots, strict=True):
        weights[pivot] = row[-1]
    if min(weights) < 0 or any(
        sum(w * v for w, v in zip(weights, row, strict=True)) != c
        for row, c in zip(rows, objective, strict=True)
    ):
        return None
    value = sum(w * Fraction(rhs[i]) for w, i in zip(weights, indices, strict=True))
    return value, [(i, str(w)) for i, w in zip(indices, weights, strict=True) if w]


def _complete(matrix, rhs, objective, suggested):
    """Cancel all remaining dual residuals using two-sided endpoint/quiet rows."""
    y = {int(i): Fraction(suggested[i]) for i in np.flatnonzero(suggested > 0)}
    if objective[-1]:
        norm = sum(w * Fraction(matrix[i, -1]) for i, w in y.items())
        if norm <= 0:
            return None
        y = {i: w / norm for i, w in y.items()}
    residual = [
        Fraction(c) - sum(w * Fraction(row[i]) for i, w in y.items())
        for row, c in zip(matrix.T, objective, strict=True)
    ]
    if any(residual):
        index = {tuple(row): i for i, row in enumerate(matrix)}
        pairs = [
            (i, index[tuple(-row)])
            for i, row in enumerate(matrix)
            if tuple(-row) in index and i < index[tuple(-row)]
        ]
        if not pairs:
            return None
        basis = matrix[[i for i, _ in pairs]]
        scale = np.maximum(np.max(abs(basis), axis=0), 1e-100)
        _, _, order = qr((basis / scale).T, mode="economic", pivoting=True)
        # Numerical pivots choose a well-conditioned support, then verify exactly.
        pairs = [pairs[i] for i in order[: 3 * len(objective)]]
        eq = [[Fraction(row[i]) for i, _ in pairs] for row in matrix.T]
        aug = [[*row, z] for row, z in zip(eq, residual, strict=True)]
        reduced, pivots = _rref(aug, len(pairs))
        for row, j in zip(reduced[: len(pivots)], pivots, strict=True):
            correction = row[-1]
            i = pairs[j][int(correction < 0)]
            y[i] = y.get(i, 0) + abs(correction)
    if any(
        sum(w * Fraction(row[i]) for i, w in y.items()) != c
        for row, c in zip(matrix.T, objective, strict=True)
    ):
        return None
    bound = sum(w * Fraction(rhs[i]) for i, w in y.items())
    return bound, [(i, str(w)) for i, w in sorted(y.items()) if w]


def _proposal(matrix, rhs, c, *, farkas=False):
    """Use HiGHS to suggest a dual support, then reconstruct or complete it."""
    scale = np.max(abs(matrix), axis=0)
    scale[scale == 0] = 1.0
    res = linprog(
        -c / scale, A_ub=matrix / scale, b_ub=rhs, bounds=(None, None), method="highs"
    )
    if not res.success:
        return int(res.status), None
    y = -res.ineqlin.marginals
    try:
        proof = _dual(matrix, rhs, c, np.flatnonzero(y > 0))
        if proof is None:
            proof = (
                _complete(matrix[:, :-1], rhs, c[:-1], y)
                if farkas
                else _complete(matrix, rhs, c, y)
            )
    except (_Unsupported, ArithmeticError, np.linalg.LinAlgError):
        proof = None
    return 0, proof


def certificate(matrix, rhs, labels):
    """Maximize the last free coordinate with linear inequalities M @ x <= rhs.

    Certified means a nonnegative exact rational combination of the given binary64
    rows eliminates every free parameter. Infeasibility additionally requires a
    strictly negative upper bound on zero. LP status alone is inconclusive.
    """
    matrix, rhs = np.asarray(matrix, float), np.asarray(rhs, float)
    if (
        matrix.ndim != 2
        or not matrix.size
        or rhs.shape != (len(matrix),)
        or len(labels) != len(rhs)
        or not np.isfinite(matrix).all()
        or not np.isfinite(rhs).all()
    ):
        raise ValueError("Invalid inequality matrix, right-hand sides or labels")
    c = np.zeros(matrix.shape[1])
    c[-1] = 1
    lp, proof = _proposal(matrix, rhs, c)
    out = {"lp_status": lp, "status": "unresolved", "upper_fraction": None}
    if lp == 2:
        # Minimize the largest scaled violation. A negative upper bound on -slack
        # gives a Farkas certificate even without reusing the primal LP decision.
        scale = np.maximum(np.max(abs(matrix), axis=0), 1e-100)
        sizes = np.maximum(np.linalg.norm(matrix / scale, axis=1), 1.0)
        relaxed = np.column_stack((matrix, -sizes))
        _, proof = _proposal(
            relaxed, rhs, np.r_[np.zeros(matrix.shape[1]), -1.0], farkas=True
        )
        if proof is None or proof[0] >= 0:
            return out
        out["status"] = "certified_infeasible"
    elif proof is not None:
        out.update(
            status="certified_upper", upper_fraction=_outward(proof[0], upper=True)
        )
    else:
        return out
    value, terms = proof
    result = out | {
        "dual_sum_exact": str(value),
        "multipliers": [{"index": i, "row": labels[i], "weight": w} for i, w in terms],
    }

    if not verify_certificate(matrix, rhs, result):
        raise ArithmeticError("Failed to verify dual receipt on original rows")
    return result


def verify_certificate(matrix, rhs, receipt):
    """Check the saved nonnegative row combination without invoking a solver."""
    terms = receipt["multipliers"]
    ws = {v["index"]: Fraction(v["weight"]) for v in terms}
    if (
        not ws
        or len(terms) != len(ws)
        or min(ws) < 0
        or max(ws) >= len(rhs)
        or min(ws.values()) <= 0
    ):
        return False
    status = receipt["status"]
    if status not in ("certified_upper", "certified_infeasible"):
        return False
    objectives = [0] * (matrix.shape[1] - 1) + [int(status == "certified_upper")]
    if any(
        sum(w * Fraction(row[i]) for i, w in ws.items()) != target
        for row, target in zip(matrix.T, objectives, strict=True)
    ):
        return False
    b = sum(w * Fraction(rhs[i]) for i, w in ws.items())
    return b == Fraction(receipt["dual_sum_exact"]) and (
        b < 0
        if status == "certified_infeasible"
        else b <= Fraction(receipt["upper_fraction"])
    )


def _cell(problem, term, rates, endpoints, bounds):
    _, _, design, offset, A, _ = ep._design(problem, *rates, term)
    canceled = ep.product._validate_bounds(problem, bounds)
    if not all(canceled):
        raise ValueError("Expected verified affine cancellation at both signed extrema")
    h, minima = ep._rows(
        problem, endpoints, design, offset, bounds, canceled, term, *rates
    )
    _, matrix, rhs = ep.quiet._joint_design(A, h, minima, design, offset, problem.quiet)
    labels = [
        f"{r['event']}/{r['feature']}/{side}"
        for r in endpoints
        for side in ("low", "high")
    ]
    for i, r in enumerate(problem.turns, start=len(labels)):
        # The original rollout gate tolerates at most this relative shortfall.
        rhs[i] = np.nextafter(rhs[i] - 1e-8 * r["minimum_change"], -np.inf)
        labels.append(f"{r['event']}/turn/{r['first']}-{r['last']}")
    fraction = np.zeros(len(rhs))
    for i, r in enumerate(bounds, start=len(labels)):
        rhs[i] = 0.0
        # Downward rounding gives the variable fraction a conservative margin.
        fraction[i] = np.nextafter(
            r["minimum_change"] * (1 - prior.screen.FIT_MARGIN_SLACK), 0.0
        )
        labels.append(f"contrast/{'rise' if r['sign'] > 0 else 'fall'}/{r['index']}")
    for r in problem.quiet:
        for side in ("point_low", "point_high", "range_low", "range_high"):
            labels.extend(
                f"{r['event']}/quiet/{side}/{i}"
                for i in range(len(r["observed_values"]))
            )
    return certificate(np.column_stack((-matrix, fraction)), -rhs, labels)


def experiment(root, public, history, source, *, group_name="even", replay=False):
    """Diagnose the specified fitting group using its original training receipts."""
    old, upstream = prior._verify_sources(public, history, source)
    if group_name not in ("even", "odd"):
        raise ValueError("Unknown fitting group")
    record = sealed_read(source / group_name / "fitting.json")
    group = record["group"]
    data = prior.paths.prior.fixed.pilot.load_rows(public, "train")
    rec, fitting, rates, parent, _ = prior.paths._source(
        history, upstream, group_name, data
    )
    if (
        record["plan"] != old["artifact_sha256"]
        or group["source_receipt"] != rec["artifact_sha256"]
        or [e["id"] for e in fitting] != group["events"]
        or rates != group["rates"]
        or any(
            group[k] != rec["group"][k]
            for k in ("quiet", "turns", "nomination", "scale")
        )
    ):
        raise ValueError("Signed rate roster differs from the protected fitting panel")
    roster = sealed_write(
        root / "plan.json",
        {
            "protocol": "linear-endpoint-fraction-audit-1",
            "source": record["artifact_sha256"],
            "train_sha256": old["public_train_sha256"],
            "group": group_name,
            "fitting_events": group["events"],
            "code": {
                Path(f).name: prior._hash(Path(f))
                for f in (__file__, ep.__file__, prior.__file__)
            },
            "scope": "Tabulated fitting rows; NMSE and nonlinear shapes are relaxed.",
        },
    )
    structure = upstream["structure"]
    p = prior.paths.solver.prepare(
        parent["model"],
        fitting,
        group["turns"],
        group["quiet"],
        driver=structure["driver"],
    )
    endpoints = ep.endpoint_constraints(p, parent["fitting"])
    target = structure["target"]
    cs = [
        prior.paths.capacity.prepare_contrast(fitting, target, w)
        for w in group["witnesses"]
    ]
    bounds = prior.signed_bounds(cs, target, 1.0)
    rows = []
    for j, term in enumerate(group["nomination"]["nominated"] if bounds else []):
        for i in prior.rates_audit.shared_slots(group, record["menus"], term):
            name = f"{j:02}-{i:03}"
            if replay and not (root / "cells" / f"{name}.json").exists():
                raise ValueError("Missing ceiling certificate during replay")
            key = prior.paths.digest(
                [roster["artifact_sha256"], term, rates[i], endpoints, bounds]
            )
            out = prior.paths.prior.fixed.pilot.checkpoint(
                root / "cells",
                name,
                key,
                lambda t=term, r=rates[i]: _cell(p, t, r, endpoints, bounds),
            )
            rows.append(
                {
                    "term": term["inputs"],
                    "term_index": j,
                    "rate_index": i,
                    "rates": rates[i],
                    "result": out,
                    "receipt": name,
                }
            )
    certified = [
        r["result"]["upper_fraction"]
        for r in rows
        if r["result"]["status"] == "certified_upper"
    ]
    counts = Counter(r["result"]["status"] for r in rows)
    return sealed_write(
        root / "summary.json",
        {
            "plan": roster["artifact_sha256"],
            "status": "complete",
            "counts": dict(counts),
            "rows": rows,
            "grid_upper_fraction": max(certified)
            if certified and not counts["unresolved"]
            else None,
        },
    )


def audit_live_cells(root: Path, matched_group: Path) -> dict:
    """Check which previously attempted fitting cells these certificates could skip."""
    summary, plan = (sealed_read(root / n) for n in ("summary.json", "plan.json"))
    roster, search = (
        sealed_read(matched_group / n) for n in ("roster.json", "search.json")
    )
    records = search["arms"]["constrained"]
    if (
        summary["plan"] != plan["artifact_sha256"]
        or plan["source"] != roster["source_fitting"]
        or plan["fitting_events"] != roster["events"]
        or roster["artifact_sha256"] != search["roster"]
        or set(records) != set(roster["live"])
        or len(roster["live"]) != len(records)
    ):
        raise ValueError("Matched fitting provenance or enabled cells differ")
    by_cell = {(r["term_index"], r["rate_index"]): r["result"] for r in summary["rows"]}
    excluded = {}
    for key, value in records.items():
        term, rate, level = key.split("/")
        fraction = Fraction(level.replace("-", "/"))
        proof = by_cell[int(term), int(rate)]
        if proof["status"] == "certified_infeasible" or (
            fraction > 0
            and proof["status"] == "certified_upper"
            and fraction > Fraction(proof["upper_fraction"])
        ):
            if "fit_nmse" in value:
                raise ValueError("Certified exclusion would remove a verified fit")
            excluded[key] = value["status"]
    return sealed_write(
        root / "matched-audit.json",
        {
            "audit": summary["artifact_sha256"],
            "matched_search": search["artifact_sha256"],
            "live": len(roster["live"]),
            "excluded": len(excluded),
            "retained": len(records) - len(excluded),
            "excluded_fit_statuses": dict(Counter(excluded.values())),
            "excluded_verified_fits": 0,
            "excluded_ids": sorted(excluded),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "public", "history", "source"):
        parser.add_argument("--" + k, required=True, type=Path)
    parser.add_argument("--group-name", choices=("even", "odd"), default="even")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--matched-group", type=Path)
    args = vars(parser.parse_args())
    matched = args.pop("matched_group")
    result = experiment(**args)
    if matched is not None:
        audit_live_cells(args["root"], matched)
    print(
        json.dumps({k: result[k] for k in ("status", "counts", "grid_upper_fraction")})
    )


if __name__ == "__main__":
    main()
