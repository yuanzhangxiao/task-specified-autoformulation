"""Release supported parameters of a restricted response without losing its phases.

Training diagnostic only. Decisions remain locked and no forecast is exported.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import candidate_fitting as fit
from autoformalism.research import fit_protection, guarded_fit, response_shape
from autoformalism.research.feature_refit import _square
from autoformalism.research.training_route_refit import PER_TARGET, windows
from autoformalism.staged_topology import content_hash
from scripts import run_integrated_training as training
from scripts.run_public_cstr_discovery import checkpoint


def _phase_limits(report: dict):
    for pair in report["response_shape"]["pairs"]:
        for name, errors in pair["phase_errors"].items():
            yield (
                pair,
                name,
                PER_TARGET * errors["rmse"] ** 2 + fit_protection.ROUND_OFF,
            )


class _Preserve(fit_protection.ProtectedSearch):
    """Hold each normalized phase MSE to the same relative margin as each target."""

    def __init__(self, engine, reference, rare, budget):
        super().__init__(
            engine,
            reference,
            rare,
            budget,
            shape=response_shape.operator(engine, reference),
        )
        self.blocks = []
        for pair, phase, limit in _phase_limits(reference):
            (window,) = windows(engine, {"target": pair["target"], "pairs": [pair]})
            j, on, off, _, _, height = window
            region = response_shape._phases(engine.obs[j, on] - engine.obs[j, off])[
                phase
            ]
            self.blocks.append((j, on, off, region, height**2 * limit))
        if not self.blocks:
            raise ValueError("Missing informative required response")

    def additional_guards(self, errors):
        guards = []
        for j, on, off, region, cap in self.blocks:
            slack = -_square((errors[j, on] - errors[j, off])[region]) / cap
            slack[0] += 1
            guards.append(slack)
        return tuple(guards)


def _check(engine, params):
    result = engine.replay({"parameters": params})
    if not result:
        return None
    report = fit._describe(engine, *result)
    report["response_shape"] = response_shape.assess(report, result[1]["curves"])
    return report


def _losses(ref, trial):
    lost = fit_protection.violations(ref, trial)
    for (pair, name, cap), (after, n, _) in zip(
        _phase_limits(ref), _phase_limits(trial), strict=True
    ):
        if name != n or any(
            pair[k] != after[k] for k in ("on", "off", "target", "driver", "start")
        ):
            raise ValueError("Changed response identity")
        if after["phase_errors"][name]["rmse"] ** 2 > cap:
            lost.append(f"{pair['on']}/{pair['target']}/{name}")
    return sorted(set(lost))


def _attempt(engine, ref, rare, budget, start):
    shot = _Preserve(engine, ref, rare, budget).run(start)
    params = shot["parameters"]
    trial = _check(engine, params) if params else None
    item = {
        "shot": shot,
        "objective": shot["feature_mse"],
        "terminal_matches": shot["terminal_matches"],
        "steps": engine.substeps,
    }
    if not trial:
        return item | {"violations": ["no usable checkpoint"]}
    interval = guarded_fit.check(engine, params)
    return item | {
        "report": trial,
        "training_nmse": trial["nmse"],
        "interval": interval,
        "violations": _losses(ref, trial) + interval["reasons"],
    }


def _load(record):
    task = record["task"]
    text, train, data = training._input(task, [])
    c = record["contract"]
    if (
        record["data"] != data
        or record["status"] != "diagnostic_only"
        or record["review"]["status"] != "verified"
        or training.prose_reader.incumbent(text, train)[1] != c
    ):
        raise ValueError("Unverified training receipt")
    s, f = record["spec"], record["fit"]
    training.integrated_forecast._verify(c, s, f)
    replay = fit.gates.replay(s, f, train, "train", c)
    if (
        replay["reasons"]
        or replay["curves"] != record["curves"]
        or replay["nmse"] != record["nmse"]
    ):
        raise ValueError("Restricted replay differs")
    return c, train, s | {"formula": s["formula"] | {"parameters": f["parameters"]}}


def _one(job):
    path, key, record, index, budget, steps, warm = job
    c, train, s = _load(record)
    support = fit.analyze_support(c, s, train)
    e = fit._Engine(c, s, train, support, 100)
    e.set_resolution(steps)
    params = s["formula"]["parameters"]
    original = record["fit"]["rk4_substeps"]
    ref = _check(e, params)
    if (
        not ref
        or ref["reasons"]
        or ref["response_shape"]["status"] != "adequate"
        or guarded_fit.check(e, params)["reasons"]
    ):
        raise ValueError("Unsupported response reference")
    if steps != original:
        e.set_resolution(original)
        locked = _check(e, params)
        e.set_resolution(steps)
    else:
        locked = ref
    start = warm or dict(zip(e.keys, e.starts[index].tolist(), strict=True))
    label = f"grid{steps}-start{index}"
    print(path.name, label, flush=True)
    result = checkpoint(
        path,
        label,
        content_hash([key, record, start, steps, budget, index]),
        lambda: _attempt(e, ref, support["rare_events"], budget, start),
    )
    item = result | {
        "reference": ref,
        "start": index,
        "initial": start,
        "free": int(e.free.sum()),
    }
    if "report" in item and steps != original:
        e.set_resolution(original)
        matched = _check(e, item["shot"]["parameters"])
        lost = _losses(locked, matched) if matched else ["original replay failed"]
        item["violations"] = sorted(set(item["violations"] + lost))
    return item


def _summarize(rows):
    agree = rows[0]["initial"] != rows[1]["initial"] and fit._agreement(rows, 2)
    return {
        "agreement": agree,
        "calls": sum(x["shot"]["calls"] for x in rows),
        "attempts": rows,
    }


def run(source: Path, root: Path, workers: int):
    """Keep a restricted incumbent unless both starts confirm a protected update."""
    panel = sealed_read(source)
    if root.resolve().is_relative_to(source.resolve().parent):
        raise ValueError("Keep the source diagnostics separate")
    policy = training._policy(2, 1500, guarded=True)
    candidates = panel["candidates"]
    if not candidates or any(
        not name.replace("-", "_").isidentifier() for name in candidates
    ):
        raise ValueError("Expected safe candidate names")
    with _lock(root), ProcessPoolExecutor(max_workers=workers) as pool:
        code = training._identity()
        plan = sealed_write(
            root / "plan.json",
            {
                "training_only": True,
                "export": False,
                "source": panel["artifact_sha256"],
                "script": content_hash(Path(__file__).read_text()),
                "code": code,
                "policy": policy,
            },
        )
        key = plan["artifact_sha256"]
        results = {k: [] for k in candidates}
        for stage, limit in enumerate(("calls_per_start", "retry_calls_per_start")):
            jobs = []
            for k, x in candidates.items():
                previous = results[k]
                if previous and previous[-1]["agreement"]:
                    continue
                starts = [None, None]
                if previous:
                    starts = [
                        a["shot"]["parameters"] if not a["violations"] else None
                        for a in previous[-1]["attempts"]
                    ]
                    if starts[0] == starts[1]:
                        starts = [None, None]
                jobs.extend(
                    (
                        root / k,
                        key,
                        x,
                        i,
                        policy[limit],
                        x["fit"]["rk4_substeps"] * 2**stage,
                        starts[i],
                    )
                    for i in range(2)
                )
            pairs = list(pool.map(_one, jobs))
            for j in range(0, len(jobs), 2):
                results[jobs[j][0].name].append(_summarize(pairs[j : j + 2]))
        summary = {}
        for k, history in results.items():
            record = sealed_write(
                root / k / "record.json", {"plan": key, "history": history}
            )
            summary[k] = {
                "record": record["artifact_sha256"],
                "calls": sum(r["calls"] for r in history),
                "status": "protected_agreement"
                if history[-1]["agreement"]
                else "unresolved_keep_restricted",
            }
        if training._identity() != code:
            raise ValueError("Training implementation changed")
        return sealed_write(
            root / "summary.json",
            {"plan": key, "diagnostic_only": True, "results": summary},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    args = cli.parse_args()
    print(run(args.source, args.root, args.workers))
