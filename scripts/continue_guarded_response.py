"""Release supported parameters of a restricted response without losing its phases.

Training diagnostic only. Decisions remain locked and no forecast is exported.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import candidate_fitting as fit
from autoformalism.research import fit_protection, guarded_fit, response_shape
from autoformalism.research import intervention_guards as guards
from autoformalism.research.feature_refit import EVENT_FACTOR, _square
from autoformalism.research.training_route_refit import PER_TARGET, windows
from autoformalism.staged_topology import content_hash
from scripts import audit_joint_domain
from scripts import run_integrated_training as training
from scripts.run_public_cstr_discovery import checkpoint

PROTECTIONS = ("phases", "directions", "effects")


def _phase_pairs(report: dict) -> dict[tuple, dict]:
    """Keep the original solver order but compare replays by pair identity."""
    indexed = {}
    for pair in report["response_shape"]["pairs"]:
        key = tuple(pair[k] for k in ("on", "off", "target", "driver", "start"))
        if key in indexed or not pair["phase_errors"]:
            raise ValueError("Ambiguous response identity")
        indexed[key] = pair
    return indexed


def _phase_limit(errors: dict) -> float:
    """Use the same squared-error allowance for fitting and replay."""
    return PER_TARGET * errors["rmse"] ** 2 + fit_protection.ROUND_OFF


def _phase_limits(report: dict):
    for pair in _phase_pairs(report).values():
        for name, errors in pair["phase_errors"].items():
            yield pair, name, _phase_limit(errors)


class _Preserve(fit_protection.ProtectedSearch):
    """Hold each normalized phase MSE to the same relative margin as each target."""

    def __init__(
        self, engine, reference, rare, budget, protection="phases", parent=None
    ):
        if protection not in PROTECTIONS:
            raise ValueError("Unknown response protection")
        self.removals = (
            guards.Removals(engine, reference) if protection == "effects" else None
        )
        super().__init__(
            engine,
            reference,
            rare,
            budget,
            shape=response_shape.operator(engine, reference),
            extra=self.removals.rows if self.removals else (),
        )
        self.bounds = {}
        if parent is not None:
            # A revision cannot spend a second 10% relative to an intermediate.
            self.caps = np.minimum(
                self.caps, fit_protection.search_caps(engine, parent)
            )
            self.budgets = np.minimum(
                self.budgets,
                np.array(
                    [
                        EVENT_FACTOR
                        * np.mean(list(parent["events"][row.trajectory_id].values()))
                        + 1e-12
                        for row in engine.rows
                    ]
                ),
            )
        reserve = 0.0
        if protection != "phases":
            self.bounds = guards.bounds(engine, reference)
            for name, rule in self.bounds.items():
                i = self.names.index(name)
                origin = self.origin[self.active[i]]
                edge = (rule["sign"] * rule["minimum"] - origin) / self.units[i]
                if rule["sign"] == 1:
                    self.lo[i] = edge
                else:
                    self.hi[i] = edge
            # Tighten the search only. The original receipt stays available
            # even when a worst-event lock has no room for this reserve.
            reserve = guards.RESERVE
            self.caps *= 1 - reserve
        self.blocks = []
        for pair, phase, limit in _phase_limits(reference):
            (window,) = windows(engine, {"target": pair["target"], "pairs": [pair]})
            j, on, off, _, _, height = window
            region = response_shape._phases(engine.obs[j, on] - engine.obs[j, off])[
                phase
            ]
            self.blocks.append((j, on, off, region, height**2 * limit * (1 - reserve)))
        if not self.blocks:
            raise ValueError("Missing informative required response")

    def paired_guards(self, outputs):
        return self.removals.guards(outputs) if self.removals else ()

    def additional_guards(self, errors):
        guards = []
        for j, on, off, region, cap in self.blocks:
            slack = -_square((errors[j, on] - errors[j, off])[region]) / cap
            slack[0] += 1
            guards.append(slack)
        return tuple(guards)


def _check(engine, params, *, search=None):
    result = engine.replay({"parameters": params})
    if not result:
        return None
    report = fit._describe(engine, *result)
    report["response_shape"] = response_shape.assess(report, result[1]["curves"])
    if search is not None:
        report["score"] = fit._score(engine, result[1]["curves"], search)
    return report


def _losses(ref: dict, trial: dict) -> list[str]:
    """Match phases by name because sealing a reference sorts its JSON keys."""
    lost = fit_protection.violations(ref, trial)
    before, after = _phase_pairs(ref), _phase_pairs(trial)
    if before.keys() != after.keys():
        raise ValueError("Changed response identity")
    for key, pair in before.items():
        phases = after[key]["phase_errors"]
        if pair["phase_errors"].keys() != phases.keys():
            raise ValueError("Changed response identity")
        for name, errors in pair["phase_errors"].items():
            if phases[name]["rmse"] ** 2 > _phase_limit(errors):
                lost.append(f"{pair['on']}/{pair['target']}/{name}")
    return sorted(set(lost))


def _attempt(engine, ref, rare, budget, start, protection, parent=None):
    search = _Preserve(engine, ref, rare, budget, protection, parent)
    shot = search.run(start)
    params = shot["parameters"]
    trial = _check(engine, params, search=search) if params else None
    item = {
        "shot": shot,
        "objective": shot["feature_mse"],
        "terminal_matches": shot["terminal_matches"],
        "steps": engine.substeps,
        "direction_bounds": search.bounds,
        "counterfactuals_per_call": len(search.removals.rows) if search.removals else 0,
    }
    if not trial:
        return item | {"violations": ["no usable checkpoint"]}
    interval = guarded_fit.check(engine, params)
    lost = _losses(ref, trial) + interval["reasons"]
    if protection == "effects":
        lost.extend(guards.losses(engine, ref, trial))
    if parent is not None:
        lost.extend("parent/" + k for k in fit_protection.violations(parent, trial))
    score = trial.pop("score")
    return item | {
        "report": trial,
        "training_nmse": trial["nmse"],
        "score": score,
        "interval": interval,
        "violations": sorted(set(lost)),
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


def _parents(joint, source, candidates):
    """Bind the restricted arm to the exact whole-training parent decision."""
    parents = {}
    for name, record in candidates.items():
        task = record["task"]
        if not task.replace("-", "_").isidentifier():
            raise ValueError("Invalid training task")
        choice = sealed_read(source.parent.parent / task / "full/choice.json")
        decision = sealed_read(joint / task / "full/decision.json")
        if (
            choice["joint"] != decision["artifact_sha256"]
            or choice["artifact_sha256"] != record["origin"]
        ):
            raise ValueError("Different training decision")
        matches = [
            (i, arm)
            for i, branch in enumerate(decision["branches"])
            for arm in choice["trials"].get(branch["parent"]["id"], {}).get("arms", [])
            if arm["passed"] and name == branch["parent"]["id"] + "-" + arm["name"]
        ]
        if len(matches) != 1:
            raise ValueError("Expected one passing restricted arm")
        index, arm = matches[0]
        c, _, spec, first, retry = audit_joint_domain.load_parent(joint, task, index)
        if (
            c != record["contract"]
            or arm["spec"] != record["spec"]
            or arm["starts"][arm["best"]]["shot"]["parameters"]
            != record["fit"]["parameters"]
        ):
            raise ValueError("Restricted solution differs from parent handoff")
        entry = decision["branches"][index]["parent"]
        fit = (retry if entry["recovery"] == "recovered" else first)["fit"]
        parents[name] = (spec, fit)
    return parents


def _baseline(parent, contract, train, steps):
    if parent is None:
        return None
    spec, fitted = parent
    _, report = training.edits.score._matched(
        {"contract": contract, "train": train}, spec, fitted, steps
    )
    if not report:
        raise ValueError("Original parent replay failed")
    return report


def _one(job, *, protection="phases", parents=None):
    path, key, record, index, budget, steps, warm = job
    c, train, s = _load(record)
    parent = parents[path.name] if parents else None
    return continue_start(
        path,
        content_hash([key, record]),
        c,
        train,
        s,
        record["fit"]["rk4_substeps"],
        index,
        budget,
        steps,
        warm,
        protection=protection,
        parent=parent,
    )


def continue_start(
    path: Path,
    key: str,
    c: dict,
    train: list,
    s: dict,
    original: int,
    index: int,
    budget: int,
    steps: int,
    warm: dict | None,
    *,
    protection: str,
    parent: tuple | None,
    seed: int = 100,
) -> dict:
    """Continue on the caller's training complement without loading any other data."""
    support = fit.analyze_support(c, s, train)
    e = fit._Engine(c, s, train, support, seed)
    e.set_resolution(steps)
    params = s["formula"]["parameters"]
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
    before = _baseline(parent, c, train, steps)
    result = checkpoint(
        path,
        label,
        content_hash(
            [
                key,
                c,
                train,
                s,
                parent,
                original,
                seed,
                start,
                steps,
                budget,
                index,
                protection,
            ]
        ),
        lambda: _attempt(
            e, ref, support["rare_events"], budget, start, protection, before
        ),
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
        if matched and protection == "effects":
            lost.extend(guards.losses(e, locked, matched))
        if matched and parent:
            old = _baseline(parent, c, train, original)
            lost.extend("parent/" + k for k in fit_protection.violations(old, matched))
        item["violations"] = sorted(set(item["violations"] + lost))
    return item


def _summarize(rows):
    agree = rows[0]["initial"] != rows[1]["initial"] and fit._agreement(rows, 2)
    return {
        "agreement": agree,
        "calls": sum(x["shot"]["calls"] for x in rows),
        "attempts": rows,
    }


def run(
    source: Path,
    root: Path,
    workers: int,
    *,
    protection="phases",
    joint: Path | None = None,
):
    """Keep a restricted incumbent unless both starts confirm a protected update."""
    if protection not in PROTECTIONS:
        raise ValueError("Unknown response protection")
    panel = sealed_read(source)
    if root.resolve().is_relative_to(source.resolve().parent):
        raise ValueError("Keep the source diagnostics separate")
    policy = training._policy(2, 1500, guarded=True)
    candidates = panel["candidates"]
    if not candidates or any(
        not name.replace("-", "_").isidentifier() for name in candidates
    ):
        raise ValueError("Expected safe candidate names")
    parents = _parents(joint, source, candidates) if joint else None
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
                "protection": protection,
                "parents": content_hash(parents) if parents else None,
                "parent_loader": content_hash(
                    Path(audit_joint_domain.__file__).read_text()
                )
                if parents
                else None,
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
            runner = (
                _one
                if protection == "phases" and not parents
                else partial(_one, protection=protection, parents=parents)
            )
            pairs = list(pool.map(runner, jobs))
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
    cli.add_argument("--protection", choices=PROTECTIONS, default="phases")
    cli.add_argument(
        "--joint", type=Path, help="Protect the original joint training parents too"
    )
    args = cli.parse_args()
    print(
        run(
            args.source,
            args.root,
            args.workers,
            protection=args.protection,
            joint=args.joint,
        )
    )
