"""Compare frozen early stops to the completed 32-substep continuation."""

from __future__ import annotations

import argparse
import hashlib
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import discovery_checks as checks
from autoformalism.research.revision_feasibility import removals
from autoformalism.staged_topology import content_hash
from scripts import assess_adaptive_revision as audit
from scripts import run_adaptive_revision as runner
from scripts import run_stopping_revision as trial
from scripts.run_public_cstr_discovery import checkpoint

REFERENCE = "01a7480e32760a597dba7cebb3ceab1c800b30b389f0826d6b7baf9072b8c54a"


def _work(obj, histories, trace):
    """Scheduled RK4 steps. Charge the new checks against solver savings.

    A successful single-point qualification replays the factual set three
    times (endpoint, direction audit, matched response), each time once for
    errors and once for domains. Each active meal gets a paired replay. Each
    input toggle gets both errors and domains. All use g and 2g substeps.
    Exclude checks already in both arms and retrospective assessment.
    """
    n = len(trace)
    if not 1 <= n <= len(runner.STEPS) or len(histories) != 2:
        raise ValueError("Missing paired history")
    for i, history in enumerate(histories):
        if len(history) != len(runner.STEPS) or any(
            row["shots"][i] != content_hash(shot)
            for row, shot in zip(trace, history[:n], strict=True)
        ):
            raise ValueError("Branch differs from full continuation")
    rows = obj.engine.rows
    factual = sum(len(r.time) - 1 for r in rows)
    meals = sum(len(r.time) - 1 for r in removals(obj))
    lengths = np.array([len(r.time) for r in rows])
    intervals = dict(
        zip(np.cumsum(lengths).tolist(), (lengths - 1).tolist(), strict=True)
    )
    toggles = sum(intervals[on.stop] for on, *_ in obj.pairs)
    extra = 0
    for row in trace:
        d = row["decision"]
        probes = sum("qualification" in p for p in d["probes"])
        grid = 2 * d["steps"]
        extra += grid * (
            (d["replays"] + 2 * d["finer_replays"]) * factual
            + probes * 6 * (3 * factual + meals + toggles)
        )

    def budget(length):
        calls = steps = 0
        for history in histories:
            for s in history[:length]:
                calls += s["calls"]
                steps += s["calls"] * (factual + meals) * s["grid"][0]
        return {"calls": calls, "solver_steps": steps}

    return {"early": budget(n), "full": budget(len(runner.STEPS)), "extra_steps": extra}


def _score(inputs, arms, rows):
    """Use the same 32/64 solver and the same training scales for every replay."""
    contract, item, _ = inputs
    if arms["early"]["scales"] != arms["full"]["scales"]:
        raise ValueError("Inconsistent training scales")
    curves = {}
    result = {}
    for name, fit in arms.items():
        record = checks.replay(
            item["spec"],
            fit | {"rk4_substeps": runner.STEPS[-1]},
            rows,
            "train",
            contract,
        )
        curves[name] = record.pop("curves")
        result[name] = record
    if any(r["reasons"] for r in result.values()):
        return {"scores": result, "difference": None}
    # Report the largest pointwise change and every event's NMSE, even when
    # opposite changes cancel in the aggregate.
    scales = arms["full"]["scales"]
    changes = {}
    for a, b in zip(curves["early"], curves["full"], strict=True):
        changes[a["trajectory_id"]] = {
            "early": checks.error([a], scales)[0],
            "full": checks.error([b], scales)[0],
            "max_abs": {
                k: float(np.max(abs(np.subtract(a["predicted"][k], b["predicted"][k]))))
                for k in scales
            },
        }
    return {"scores": result, "difference": changes}


def _compare(inputs, earlier, reference, histories, held):
    obj = runner.search.prepare(*inputs, runner.search.SETTINGS["seed"])
    ids = [r["trajectory_id"] for r in inputs[2]]
    if (
        ids != earlier["fit_ids"]
        or ids != reference["fit_ids"]
        or set(ids).intersection(r["trajectory_id"] for r in held)
        or not reference["reviews"]["adaptive"]["both_responses_stable"]
    ):
        raise ValueError("Incompatible comparison")
    arms = {"early": earlier["fit"], "full": reference["arms"]["adaptive"]["fit"]}
    trace = earlier["trace"]
    return {
        "selected": earlier["selected"],
        "rate_support": earlier["rate_support"],
        "feedback": earlier["feedback"],
        "decisions": [r["decision"] for r in trace],
        "work": _work(obj, histories, trace),
        "train": _score(inputs, arms, inputs[2]),
        "omitted": _score(inputs, arms, held),
    }


def run(root: Path, workers: int) -> dict:
    """Open the old full histories and omitted training rows only after freezing."""
    frozen = trial.run(root, workers)
    with _lock(root):
        cohort, omitted, tasks = runner.intake()
        earlier = runner.support._fits(root, frozen["artifact_sha256"])
        reference = runner.support._fits(runner.ROOT, REFERENCE)
        manifest = sealed_read(runner.ROOT / "search.json")
        old = sealed_read(runner.ROOT / "assessment-plan.json")
        if (
            sealed_read(runner.ROOT / "frozen.json")["plan"] != old["artifact_sha256"]
            or old["search"] != manifest["artifact_sha256"]
            or old["code"] != audit.identity()
            or omitted != old["omitted"]
        ):
            raise ValueError("Inconsistent reference")
        plan = sealed_write(
            root / "assessment-plan.json",
            {
                "frozen": frozen["artifact_sha256"],
                "reference": REFERENCE,
                "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "grid": list(runner.adaptive.replay_grid(runner.STEPS[-1])),
            },
        )
        results = {}
        for key, (inputs, initial) in cohort.items():
            histories = [
                audit._history(runner.ROOT, manifest, key, i, s, "adaptive")
                for i, s in enumerate(initial)
            ]
            item = inputs[1]
            ids = omitted[item["panel"]]
            held = [r for r in tasks[item["task"]] if r["trajectory_id"] in ids]
            if sorted(r["trajectory_id"] for r in held) != sorted(ids):
                raise ValueError("Different omitted training events")
            results[key] = checkpoint(
                root / "assessment",
                key,
                content_hash([plan, key, held]),
                partial(
                    _compare, inputs, earlier[key], reference[key], histories, held
                ),
            )
        return sealed_write(
            root / "summary.json", {"plan": plan["artifact_sha256"], "results": results}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=trial.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
