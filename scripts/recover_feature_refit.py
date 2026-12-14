"""Continue unsettled feature fits with fixed scales from prediction sensitivities."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import assess_feature_refit as assessment
from scripts import run_feature_refit as pilot
from scripts.run_public_cstr_discovery import checkpoint

ROOT = pilot.ROOT / "continuation-2"
SOURCE = "9b4373da7937e5d189139e1a11bd444921a2ec4d855b432ff4027e4e8ef4b102"
LIMIT = 280


def rescale(model, screen):
    """Change optimizer units once, preserving physical bounds and the feature."""
    if screen["unreliable"] or not screen.get("columns"):
        raise ValueError("Unresolved joint sensitivities")
    ratio = np.array(
        [
            np.clip(0.4 / max(screen["columns"][k]["prediction_rms"], 1e-8), 0.2, 100.0)
            if k in screen["columns"]
            else 1.0
            for k in model.names
        ]
    )
    model.units *= ratio
    model.lo /= ratio
    model.hi /= ratio
    return dict(zip(model.names, ratio.tolist(), strict=True))


def _roundoff(model):
    """Avoid treating vanishing exponential tails as active equalities.

    Use one tenth of the existing replay tolerance in physical units.
    Preserve strict positivity, offset and compositional floors verbatim.
    """
    for floor in model.floors:
        for j, name in enumerate(model.e.names):
            if model.e.contract["target_domains"][name] == "nonnegative":
                floor[j, floor[j] == 0] = -1e-11


def _terminal(model, shot):
    """Recheck the actual solver stop, including a tight objective tie."""
    if not shot["success"] or shot["terminal"] is None:
        return shot
    z = model.encode(model.e.vector(shot["terminal"]))
    m = model.evaluate(z)[2][:, 0]
    if m[1:].min() >= -1e-8 and m[0] <= shot["feature_mse"] + 1e-8:
        return shot | {"parameters": shot["terminal"], "feature_mse": float(m[0])}
    return shot


def _continue(case, prior, screen):
    model = pilot.problem(*case)
    earlier = _terminal(model, prior)
    if earlier["success"] and earlier["terminal"] == earlier["parameters"]:
        return earlier | {"resumed": False}
    factors = rescale(model, screen)
    _roundoff(model)
    # Permit slightly infeasible warm starts. If the failed branch is far
    # outside the feasible region, halve toward its own original parent.
    z = model.encode(model.e.vector(prior["terminal"] or prior["parameters"]))
    for i in range(16):
        step = z / (2**i)
        try:
            slack = model.evaluate(step)[2][1:, 0]
        except ArithmeticError:
            continue
        if slack.min() >= -0.02:
            break
    else:
        raise ValueError("Unable to restore a near-feasible start")
    start = dict(zip(model.e.keys, model.decode(step).tolist(), strict=True))
    shot = _terminal(model, model.solve(start, limit=LIMIT))
    if shot["feature_mse"] is None or prior["feature_mse"] + 1e-8 < shot["feature_mse"]:
        shot.update(parameters=prior["parameters"], feature_mse=prior["feature_mse"])
    return shot | {
        "resumed": True,
        "halvings": i,
        "unit_factors": factors,
        "start": start,
        "calls": model.calls,
        "jacobians": model.jacobians,
    }


def _job(args):
    root, name, case, prior, screen, digest = args
    shot = checkpoint(
        root / "runs",
        name,
        content_hash([digest, name]),
        partial(_continue, case, prior, screen),
    )
    print(name, shot["resumed"], shot["stop"], shot["feature_mse"], flush=True)
    return name, content_hash(shot)


def run(root: Path, workers: int):
    """Require the preceding sealed diagnostic, and keep every branch separate."""
    source = assessment.run(pilot.ROOT, workers)
    if source["artifact_sha256"] != SOURCE:
        raise ValueError("Changed source assessment")
    with _lock(root):
        cases = pilot.pilot.intake()
        previous = sealed_read(pilot.ROOT / "search.json")
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "feature-continuation-2",
                "source": SOURCE,
                "limit": LIMIT,
                "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
        )
        tasks = []
        for k, case in cases.items():
            for start in pilot.STARTS:
                name = f"{k}-{start}"
                old = pilot.receipt(pilot.ROOT, previous, name)
                tasks.append(
                    (
                        root,
                        name,
                        case,
                        old,
                        source["results"][k]["sensitivity"],
                        plan["artifact_sha256"],
                    )
                )
        with ProcessPoolExecutor(workers) as pool:
            runs = dict(pool.map(_job, tasks))
        frozen = sealed_write(
            root / "search.json", {"plan": plan["artifact_sha256"], "runs": runs}
        )
        weighted = sealed_read(pilot.pilot.ROOT / "summary.json")
        if weighted["artifact_sha256"] != pilot.SUMMARY:
            raise ValueError("Different weighted reference")
        results = {}
        for k, case in cases.items():
            shots = {s: pilot.receipt(root, frozen, f"{k}-{s}") for s in pilot.STARTS}
            shots["sensitivity"] = source["results"][k]["sensitivity"]
            earlier = {
                str(w): weighted["results"][f"{k}-{w}"] for w in pilot.pilot.WEIGHTS
            }
            earlier["initial_constrained"] = source["results"][k]["replay"]
            results[k] = checkpoint(
                root / "review",
                k,
                content_hash([frozen, k]),
                partial(assessment._assess, *case, shots, earlier),
            )
        return sealed_write(
            root / "summary.json",
            {"search": frozen["artifact_sha256"], "results": results},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    summary = run(args.root, args.workers)
    for k, value in summary["results"].items():
        print(k, value["evidence"]["status"], value["feedback"]["text"])
    print(summary["artifact_sha256"])
