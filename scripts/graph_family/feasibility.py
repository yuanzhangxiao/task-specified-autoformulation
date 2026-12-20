"""Feasibility witnesses for recorded crossing differences. No forecast selection."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.orion_feedback import data
from scripts.orion_grouped import cold

from . import edits, feedback, optimize, predict, return_study


class _Limit(Exception):
    """Stop before charging an additional objective evaluation."""


def aligned(rows: list[dict], graph: dict, proof: dict):
    """Convert observed differences to rows in the post-start rollout matrix."""
    a, b = graph["orientation"]
    s = graph["scales"]
    samples = []
    offset = {}
    start = 0
    for row in rows:
        item = data.event(row, graph["input"], graph["target"], training=True)
        e = data.normalize(s, item)
        offset[row["trajectory_id"]] = start
        samples.append(data.Event(e.t, a * e.u, b * e.y))
        start += len(e.t) - 1
    idx = np.array(
        [
            [offset[r[key]] + r["sample"] - 1 for key in ("low", "high")]
            for r in proof["reversals"]
        ],
        dtype=int,
    )
    if idx.size == 0:
        raise ValueError("No order constraints to impose")
    return samples, idx


def resolve(
    rows: list[dict], model: dict, proof: dict, cap: int = optimize.CAP
) -> dict:
    """Search one bounded model. Independent integration certifies any witness."""
    graph = model["baseline"]
    edge = model["feedback"]
    receive = edge["state"]
    terms, params = predict.unpack(graph)
    point = np.r_[params, edge["gain"]]
    samples, idx = aligned(rows, graph, proof)
    panel = optimize.Panel(samples)
    grid = panel.fine
    active = optimize.live(point, data.start_evidence(samples)["decay"] is not None)
    if len(idx) > len(active):
        return {"qualified": False, "status": "Too many equalities for SLSQP"}
    low, high = edits.bounds(terms)
    bounds = np.column_stack(
        (np.r_[low, -edits.CAP][active], np.r_[high, edits.CAP][active])
    )
    here = None
    cached = None
    best = None
    calls = 0

    def evaluate(x):
        nonlocal here, cached, best, calls
        if here is not None and np.array_equal(here, x):
            return cached
        if calls >= cap:
            raise _Limit()
        p = point.copy()
        p[active] = x
        calls += 1
        out = feedback.simulate(grid, terms, receive, p, jac=True)
        err = out[:, 0] - panel.y
        jac = out[:, 1 + active]
        i, j = idx.T
        c = err[i] - err[j]
        dc = jac[i] - jac[j]
        e = err * grid.w
        loss = float(e @ e)
        discrepancy = float(np.max(abs(c)))
        # Compare whole-trajectory loss only inside a strict feasibility margin.
        rank = (max(0.0, discrepancy - feedback.TOL / 4), loss)
        if best is None or rank < best[0]:
            best = (rank, p, discrepancy)
        here = x.copy()
        cached = (loss, 2 * (e * grid.w) @ jac, c, dc)
        return cached

    try:
        result = minimize(
            lambda x: evaluate(x)[0],
            point[active],
            jac=lambda x: evaluate(x)[1],
            method="SLSQP",
            bounds=bounds,
            constraints={
                "type": "eq",
                "fun": lambda x: evaluate(x)[2],
                "jac": lambda x: evaluate(x)[3],
            },
            options={"ftol": 1e-10, "maxiter": cap},
        )
        status = str(result.message)
    except (ArithmeticError, ValueError, _Limit, np.linalg.LinAlgError) as err:
        status = type(err).__name__
    receipt = {"status": status, "calls": calls, "cap": cap, "qualified": False}
    if best is None:
        return receipt
    _, p, defect = best
    candidate = feedback.export(
        graph, {"point": p.tolist(), "terms": list(terms)}, receive
    )
    receipt.update(model=candidate, optimization_gap=defect)
    try:
        audit = feedback.check(panel, terms, receive, p)
        report = return_study.validation(candidate, rows, proof)
    except (ArithmeticError, ValueError) as err:
        return receipt | {"failure": str(err)}
    receipt.update(audit=audit, replay=report)
    if "failure" in audit or "failure" in report:
        return receipt
    diffs = [
        abs(pred["predicted_gap"] - row["gap"]) / graph["scales"]["output"]
        for row, pred in zip(proof["reversals"], report["response"], strict=True)
    ]
    receipt.update(verified_gap=max(diffs), qualified=max(diffs) <= feedback.TOL)
    return receipt


def run(root: Path, public: Path, full: Path, fit: Path):
    cold.separate(root, [public, full, fit])
    rows, original = return_study.locked_decision(fit, public, full)
    code = {
        "solver": return_study.identity(),
        "extra": content_hash(Path(__file__).read_text()),
    }
    config = {"training_decision": original["artifact_sha256"], "cap": optimize.CAP}
    proof = original["observation"]
    with _lock(root):
        key = locks.pin(root, config, code)
        points = {}
        if proof["status"] == "return_path_required_for_tolerance":
            for k in original["menus"]["feedback"]:
                trial = original["trials"][k]
                if "model" not in trial:
                    points[k] = {
                        "qualified": False,
                        "status": "No verified initial point",
                    }
                    continue
                job = partial(resolve, rows, trial["model"], proof)
                points[k] = locks.stage(root, k, key, job)
                print(
                    k,
                    points[k]["status"],
                    points[k].get("calls"),
                    points[k].get("verified_gap"),
                    points[k].get("replay", {}).get("mean"),
                    flush=True,
                )
        return sealed_write(
            root / "results.json",
            {
                "plan": key,
                "points": points,
                "training_only": True,
                "eligible_for_selection": False,
            },
        )


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    for label in ("root", "public", "full", "fit"):
        arg.add_argument("--" + label, required=True, type=Path)
    print(run(**vars(arg.parse_args()))["artifact_sha256"])


if __name__ == "__main__":
    main()
