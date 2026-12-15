"""Post-hoc gain-only test on the primary deterministic winner and square control."""

from __future__ import annotations

import argparse
import hashlib
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.research import readout_discovery as d
from scripts import report_protected_readout as report

pilot = report.run
f = pilot.f


def fit(design, offset, observed, sd, caps, limits) -> tuple:
    """Keep the original event budgets and limit both signs of the worst residual.

    Rows after the fitting events are intervention removals. Order is checked
    on all pairs again at independent replay. Solver failure is inconclusive.
    """
    n, width = observed.shape
    m = observed.size
    if (
        n != len(caps)
        or width < 2
        or len(design) < m
        or offset.shape != (len(design),)
        or not limits
        or not all(0 <= i < n and 0 <= v < np.inf for i, v in limits.items())
        or not 0 < sd < np.inf
    ):
        raise ValueError("Invalid training limits")
    indices = np.arange(m).reshape(n, width)
    use = indices[:, 1:].ravel()
    bound = np.array([limits[i] for i in limits])[:, None]
    guard = indices[list(limits), 1:].ravel()
    bias = observed.ravel() - offset[:m]
    first = observed[:, 0]
    gap = first[:, None] - first
    hi, lo = np.where(
        gap
        > 64 * np.finfo(float).eps * np.maximum(np.abs(first[:, None]), np.abs(first))
    )
    left, right = indices[hi, 0], indices[lo, 0]
    lower = 0.5 * gap[hi, lo] - (offset[left] - offset[right])
    c = np.vstack(
        [
            np.eye(design.shape[1]),
            design,
            design[left] - design[right],
            design[guard],
            -design[guard],
        ]
    )
    floor = np.r_[offset[:m], np.zeros(len(offset) - m)] + d.MARGIN_SD * sd
    band = np.broadcast_to(bound, (len(limits), width - 1)).ravel()
    rhs = np.r_[
        np.zeros(design.shape[1]),
        floor - offset,
        lower + (lower > 0) * (1e-8 * sd),
        bias[guard] - band,
        -bias[guard] - band,
    ]
    a, y = design[use] / sd, bias[use] / sd
    gains, _ = d.solve(a, y, c, rhs, caps)
    gains = np.maximum(gains, 0)
    losses = np.mean(((a @ gains - y).reshape(n, -1)) ** 2, axis=1)
    if (
        not np.isfinite(gains).all()
        or min(gains[1:]) <= 1e-10 * sd
        or min(c @ gains - rhs) < -1e-8
        or max(losses - caps) > pilot.policy.TOLERANCE
    ):
        raise ArithmeticError("Unverified gain fit")
    return gains, losses


def _check(case, shot, reference, record, budget):
    (parent, _, extra, total), *_ = pilot.s.branch(case, shot)
    e = d.build(parent, record["spec"])
    e.set_resolution(16)
    ids = [r.trajectory_id for r in e.rows]
    caps = pilot.policy.tighten(ids, total, budget, "protected")
    records = e.records + [e.model.record(r) for r in extra]
    rd = d.Readout(e, "U", records)
    if rd.keys != d.GAINS or len(set(rd.lengths)) != 1:
        raise ValueError("Unexpected disposal model")
    params = record["fit"]["parameters"]
    offset, design = rd._design(e.model.run(records, e.vector(params)))
    before = report.differences(reference, record, budget)
    target = report.differences(reference, reference, budget)
    limits = {ids.index(k): target[k]["max_abs_error"] for k in budget["hard"]}
    try:
        gains, losses = fit(
            design, offset, rd.obs.reshape(len(ids), -1), e.scales["U"], caps, limits
        )
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        return {"status": "unresolved", "reason": str(exc)}
    updated = params | dict(zip(rd.keys, gains.tolist(), strict=True))
    trial = pilot.s.review(
        case,
        shot,
        record["spec"],
        {"parameters": updated, "nmse": float(losses.mean())},
    )
    if not trial["curves"]:
        return {"status": "unresolved", "issues": trial["issues"]}
    after = report.differences(reference, trial, budget)
    check = pilot.verify_events(trial, losses, ids, caps)
    if (
        check["over_cap"]
        or trial["initial"]["margin_misses"]
        or any(after[ids[i]]["max_abs_error"] > v + 1e-8 for i, v in limits.items())
        or not all(trial["infusion"].values())
        or "event" in trial["issues"]
    ):
        raise ValueError("Gain-only replay failed")
    return {
        "status": "verified_numerically",
        "before": record["per_target"]["U"],
        "after": trial["per_target"]["U"],
        "issues": trial["issues"],
        "limits": {ids[i]: v for i, v in limits.items()},
        "prior": {k: before[k] for k in budget["hard"]},
        "events": after,
        "review": trial,
    }


def run(root: Path) -> dict:
    """Keep this retrospective calculation separate from the sealed comparison."""
    plan = pilot.intake.prepare(root)
    source = f.sealed_read(root / "deterministic.json")
    policy = f.sealed_read(root / "policy.json")
    if (
        source["experiment"] != policy["artifact_sha256"]
        or policy["plan"] != plan["artifact_sha256"]
        or policy["code"] != pilot._code()
    ):
        raise ValueError("Changed numerical source")
    cases, shots, parents, *_ = pilot.intake.source()
    parent = source["parents"]["D32"]
    result = parent["protected"]
    inputs = {
        "source": source["artifact_sha256"],
        "code": {
            Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in (__file__, report.__file__)
        },
    }
    dest = root / "pointwise"
    rows = {}
    with f._lock(dest):
        for key in dict.fromkeys(
            ["square", result["arms"]["deterministic"]["best_new"]]
        ):
            if (
                key is None
                or parent["diagnostic_only"]
                or result["candidates"][key]["worst"] is None
            ):
                continue
            for start, record in result["candidates"][key]["starts"].items():
                name = f"{key}-{start}"
                row = f.checkpoint(
                    dest,
                    name,
                    f.content_hash([inputs, name]),
                    partial(
                        _check,
                        cases["D32"],
                        shots["D32"][start],
                        parents["D32"]["common"]["starts"][start],
                        report._review(root, record),
                        plan["parents"]["D32"]["limits"][start],
                    ),
                )
                rows[name] = {k: v for k, v in row.items() if k != "review"}
                print(name, row["status"], row.get("after"), row.get("reason"))
        return f.sealed_write(dest / "report.json", inputs | {"rows": rows})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=pilot.intake.ROOT)
    print(run(cli.parse_args().root)["artifact_sha256"])
