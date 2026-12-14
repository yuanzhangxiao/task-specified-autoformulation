"""Fit paired training starts until a numerical or predictive stopping decision."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import rate_stopping as policy
from autoformalism.staged_topology import content_hash
from scripts import assess_adaptive_revision as audit
from scripts import run_adaptive_revision as runner
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/orion-rate-stopping-20261213-v2")


def identity() -> dict:
    sources = [Path(__file__), Path(policy.__file__)]
    return (
        audit.identity()
        | audit.review.identity()
        | {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    )


def _checkpoint(root, category, name, upstream, compute):
    path = root / category
    if (root / "frozen.json").exists() and not (path / f"{name}.json").is_file():
        raise ValueError(f"Missing frozen {category} record for {name}")
    return checkpoint(path, name, content_hash(upstream), compute)


def _select(obj, inputs, initial, shots, trace):
    """Protect the original incumbent. A numerical limit cannot trigger revision."""
    old = audit.qualification._arm(
        obj, inputs[1], "protected", [[s] for s in initial], None
    )
    last = trace[-1]["decision"]
    fit, details = audit._verify(obj, inputs, shots)
    decision = audit.review.decision(old, fit, details)
    regressions = []
    if fit["passed"]:
        before = old["metrics"]["by_event"]
        after = fit["metrics"]["by_event"]
        regressions = sorted(
            k
            for k in before
            if after[k] > policy.POLICY["event_factor"] * before[k] + 1e-12
        )
    keep = (
        last["action"] in ("retain", "interior", "resolution_limit")
        and decision["both_responses_stable"]
        and not regressions
    )
    stable = keep and last["action"] != "resolution_limit"
    return {
        "fit_ids": [row["trajectory_id"] for row in inputs[2]],
        "selected": "continued" if keep else "prior",
        "fit": (fit if keep else old)["fit"],
        "rate_support": last["rate_support"] if stable else "undetermined",
        "feedback": {
            "eligible_for_peak_review": stable and decision["persistent_early"],
            "early_doses": decision["agreed_early_doses"] if stable else [],
            "event_regressions": regressions,
            "stable": stable,
        },
        "prior_loss": old["loss"],
        "continued_loss": fit.get("loss"),
        "branches": details,
        "trace": trace,
    }


def _job(args):
    root, digest, key, (inputs, initial) = args
    obj = runner.search.prepare(*inputs, runner.search.SETTINGS["seed"])
    previous = initial
    trace = []
    for steps in runner.STEPS:
        shots = []
        for i, parent in enumerate(previous):
            name = f"{key}-{i}-{steps}"
            stage = partial(
                runner.adaptive.stage,
                obj,
                inputs[1],
                parent,
                steps,
                runner.LIMIT,
                release=True,
            )
            shots.append(_checkpoint(root, "runs", name, [digest, name, parent], stage))
        # A resumed solver stage does not mutate the in-memory search engine.
        if obj.engine.substeps != steps:
            obj.engine.set_resolution(steps)
        result = _checkpoint(
            root,
            "decisions",
            f"{key}-{steps}",
            [digest, key, previous, shots],
            partial(policy.advance, obj, inputs[1], previous, shots),
        )
        trace.append({"shots": [content_hash(s) for s in shots], "decision": result})
        print(key, steps, result["action"], result["reason"], flush=True)
        if result["action"] != "refine":
            break
        previous = shots
    fit = _checkpoint(
        root,
        "fits",
        key,
        [digest, key, trace],
        partial(_select, obj, inputs, initial, shots, trace),
    )
    if fit["trace"] != trace:
        raise ValueError("Different stopping history")
    return key, sealed_read(root / "fits" / f"{key}.json")["artifact_sha256"]


def run(root: Path, workers: int) -> dict:
    """Give each worker one equation and only its fitting events."""
    if not 1 <= workers <= 3:
        raise ValueError("Expected 1 to 3 workers")
    with _lock(root):
        cohort, omitted, _ = runner.intake()
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "revision-rate-stopping-1",
                "source": [runner.SEARCH, runner.retry.SOURCE, runner.RETRY],
                "code": identity(),
                "inputs": {k: content_hash(v) for k, v in cohort.items()},
                "omitted": omitted,
                "settings": runner.search.SETTINGS,
                "calls_per_stage": runner.LIMIT,
                "steps": list(runner.STEPS),
                "thresholds": policy.POLICY,
            },
        )
        digest = plan["artifact_sha256"]
        with ProcessPoolExecutor(workers) as pool:
            fits = dict(
                pool.map(_job, [(root, digest, k, v) for k, v in cohort.items()])
            )
        if identity() != plan["code"]:
            raise ValueError("Changed fitting code")
        return sealed_write(root / "frozen.json", {"plan": digest, "fits": fits})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
