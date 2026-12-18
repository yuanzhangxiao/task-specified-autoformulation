"""Test additional, explicit time-window protections on the same nominated block."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.feature_refit import _square
from autoformalism.staged_topology import content_hash
from scripts import run_equation_sensitivity as study
from scripts import sensitivity_refit as refit
from scripts.run_public_cstr_discovery import checkpoint

EXTRA_EPS = 1e-11


class Protected(refit.Focused):
    """Keep pair level RMSE, final-fifth RMSE and selected contrast window."""

    def __init__(self, packet, original, evidence, keys, focus, budget):
        super().__init__(packet, original, evidence, keys, focus, budget)
        pair = study.previous.review.matched(evidence, evidence["selection"])["pair"]
        self.ends = []
        for row in self.e.rows:
            if row.trajectory_id == pair["on"]:
                continue
            start = self.now.events[row.trajectory_id].start
            t = np.asarray(row.time)
            self.ends.append(start + np.flatnonzero(t >= t[-1] - (t[-1] - t[0]) / 5))
        self.pair = self.now._slices(pair, pair["start"])
        self.anchor = {
            key: v[0] for key, v in self.extra_losses(self.reference).items()
        }

    def extra_losses(self, errors):
        """Use elapsed time and equal weights for events with different grids."""
        values = {"window": _square(self.now.objective(errors) * self.now.unit)}
        for j, name in enumerate(self.e.names):
            values["late/" + name] = np.mean(
                [_square(errors[j, t]) for t in self.ends], axis=0
            )
            values["pair/" + name] = _square(
                np.concatenate([errors[j, s] for s in self.pair])
            )
        return values

    def additional_guards(self, errors):
        guards = list(super().additional_guards(errors))
        for k, v in self.extra_losses(errors).items():
            slack = -v
            slack[0] += self.anchor[k] + EXTRA_EPS / 4
            guards.append(slack / max(self.anchor[k], 1e-9))
        return tuple(guards)


def measured(metrics, window, focus, scales):
    """Use independent scorer metrics on the two-grid replay."""
    return (
        {"window": (window / scales[focus]) ** 2}
        | {
            "late/" + k: (metrics["unexposed"][k]["late_rmse"] / v) ** 2
            for k, v in scales.items()
        }
        | {
            "pair/" + k: (metrics["paired"][k]["level_rmse"] / v) ** 2
            for k, v in scales.items()
        }
    )


def _solve(job):
    out, pin, packet, original, evidence, choice, budget, start = job
    return checkpoint(
        out,
        "extra-" + str(start),
        content_hash([pin, start]),
        lambda: refit.solver.optimize(
            Protected(
                packet,
                original,
                evidence,
                choice["chosen"]["keys"],
                choice["focus"],
                budget,
            ),
            start,
        ),
    )


def _metrics(e, packet, curves, pair, limit):
    stats = study.previous.coupled_metrics.assess(
        packet["train"], curves, e.scales, pair
    )
    checks = limit.compare(curves)
    return {
        "window_rmse": checks["window_rmse"],
        "metrics": stats,
        "violations": checks["violations"],
    }


def _audit(job):
    out, pin, packet, original, evidence, choice, budget, shots = job
    keys = choice["chosen"]["keys"]
    review = refit.inspect(
        (
            out,
            pin,
            packet,
            original,
            evidence,
            choice["focus"],
            "extra",
            keys,
            budget,
            shots,
        )
    )
    e = refit.solver.refit_feedback.engine_for(packet)
    pair = study.previous.review.matched(evidence, evidence["selection"])["pair"]
    limit = refit.solver.anchors(e, evidence, original["curves"], packet["curves"])[1]
    before = _metrics(e, packet, packet["curves"], pair, limit)

    def losses(r):
        return measured(
            r["metrics"], r["window_rmse"], evidence["selection"]["target"], e.scales
        )

    baseline = losses(before)
    for row in review["attempts"]:
        if "metrics" not in row:
            continue
        row["violations"] = row["violations"] + [
            k for k, v in losses(row).items() if v > baseline[k] + EXTRA_EPS
        ]
    agreement = refit.audit.protected_response._agreed(review["attempts"], budget)
    return {
        "agreement": agreement,
        "before": before,
        "attempts": review["attempts"],
        "focus": choice["focus"],
        "step_verified": agreement
        and max(r["score"] for r in review["attempts"])
        < choice["loss"] - choice["threshold"],
    }


def rescreen(packet, original, evidence, choice):
    """Check whether the extra margins redirect the search to another block.

    Keep the same residual rows and coordinate scaling. Only the additional
    optimizer slacks change. As in the first screen, nonlinear replay is
    required to confirm any new nomination.
    """
    engine = refit.solver.refit_feedback.engine_for(packet)
    free = [k for k, take in zip(engine.keys, engine.free, strict=True) if take]
    search = Protected(
        packet, original, evidence, free, choice["focus"], 20 + 4 * len(free)
    )
    errors, _, matrix = search.evaluate(np.zeros(len(free)), True)
    if (
        np.max(abs(search.reference[..., 0] - errors[..., 0])) > 1e-10
        or not np.isfinite(matrix).all()
        or np.min(matrix[1:, 0]) < 0
    ):
        return {"status": "withheld", "reason": "Invalid protected anchor"}
    gap = refit.directional_gap(search, errors)
    if gap is None or max(gap[-2:]) > 1e-4:
        return {"status": "withheld", "reason": "Unresolved derivative"}
    es = refit.sensitivity
    _, _, metrics = es.levels(
        errors,
        engine.names,
        search.now.events,
        focus=choice["focus"],
        selected=choice["events"],
    )
    for key, j, a, b, _, phases in search.now.regions:
        diff = errors[j, a] - errors[j, b]
        metrics.append(es.Objective(key + "/waveform", diff))
        metrics.extend(es.Objective(key + "/" + k, diff[v]) for k, v in phases.items())
    result = es.rank(
        packet["spec"],
        packet["fit"],
        free,
        metrics,
        search.lo,
        search.hi,
        base=choice["base"]["keys"],
        slacks=matrix[1:],
    )
    if result.get("metrics") != choice["metrics"] or result["edges"] != choice["edges"]:
        raise ValueError("Changed equation or metric graph")
    return result


def reset_groups(packet, original, evidence, choice, params):
    """Restore each added coefficient group in isolation, without reoptimizing."""
    e = refit.solver.refit_feedback.engine_for(packet)
    pair = study.previous.review.matched(evidence, evidence["selection"])["pair"]
    limit = refit.solver.anchors(e, evidence, original["curves"], packet["curves"])[1]
    results = []
    for group in choice["chosen"]["add"]:
        edge = next(row for row in choice["edges"] if row["owners"] == group)
        reverted = params | {k: packet["fit"]["parameters"][k] for k in edge["keys"]}
        replay = e.replay({"parameters": reverted})
        row = (
            _metrics(e, packet, replay[1]["curves"], pair, limit)
            if replay
            else {"status": "infeasible"}
        )
        results.append(row | {"restored": group})
    return results


def run(args):
    plan = sealed_read(args.source / "plan.json")
    tab = sealed_read(args.source / "summary.json")
    coverage = sealed_read(args.feedback / "coverage.json")
    if (
        plan["implementation"] != study.implementation()
        or not plan["training_only"]
        or plan["changes_decisions"]
        or coverage["artifact_sha256"] != plan["coverage"]
        or any(v != tab[k] for k, v in plan.items() if k != "artifact_sha256")
    ):
        raise ValueError("Unverified sensitivity run")
    policy = {
        "training_only": True,
        "changes_decisions": False,
        "source": tab["artifact_sha256"],
        "implementation": content_hash(Path(__file__).read_text()),
        "extra_epsilon": EXTRA_EPS,
    }
    jobs = []
    results = {}
    with _lock(args.out), ProcessPoolExecutor(max_workers=args.workers) as pool:
        sealed_write(args.out / "plan.json", policy)
        for label, row in tab["results"].items():
            comparison = row.get("comparison", {})
            if not comparison.get("status", "").startswith("gain_over_"):
                continue
            tag, variant = label.rsplit("/", 1)
            folder = args.out / label
            original = study.previous.load_feedback_fit.load(args.locks, tag)
            packet = (
                original
                if variant == "original"
                else study.previous.load_coupled_fit.expanded(original, args.expanded)
            )
            item = next(r for r in coverage["rows"] if r["label"] == tag)
            evidence, advice = study.previous._verify(
                args.feedback / tag, original, item
            )
            screen = sealed_read(args.source / label / "screen.json")
            budget = plan["budget"]
            key = content_hash(
                [
                    {k: v for k, v in plan.items() if k != "artifact_sha256"},
                    label,
                    packet,
                    original,
                    evidence,
                    advice,
                    budget,
                ]
            )
            joint = comparison["joint"]
            endpoints = sealed_read(args.source / label / (joint + "-replay.json"))[
                "result"
            ]
            choice = screen["result"]
            if (
                key != screen["upstream"]
                or row["screen"] != content_hash(choice)
                or content_hash(endpoints) != row["attempts"][joint]["review"]
                or not refit.audit.protected_response._agreed(
                    endpoints["attempts"], budget
                )
            ):
                raise ValueError("Different training subset or unverified reference")
            pin = content_hash([policy, key, row])
            inputs = (folder, pin, packet, original, evidence, choice, budget)
            tasks = [pool.submit(_solve, (*inputs, i)) for i in (0, 1)]
            jobs.append((label, inputs, tasks))
            restored = checkpoint(
                folder,
                "restored",
                pin,
                lambda p=packet,
                o=original,
                ev=evidence,
                c=choice,
                rows=endpoints["attempts"]: [
                    reset_groups(p, o, ev, c, r["shot"]["parameters"]) for r in rows
                ],
            )
            review = checkpoint(
                folder,
                "rescreen",
                pin,
                lambda p=packet, o=original, ev=evidence, c=choice: rescreen(
                    p, o, ev, c
                ),
            )
            results[label] = {
                "restored": content_hash(restored),
                "rescreen": content_hash(review),
                "rescreen_status": review["status"],
                "alternative": (review.get("chosen") or {}).get("add"),
            }
        for label, inputs, tasks in jobs:
            shots = [t.result() for t in tasks]
            data = checkpoint(
                inputs[0],
                "comparison",
                content_hash([inputs[1], shots]),
                lambda x=inputs, s=shots: _audit((*x, s)),
            )
            results[label].update(
                agreement=data["agreement"],
                step_verified=data["step_verified"],
                scores=[a.get("score") for a in data["attempts"]],
                comparison=content_hash(data),
            )
            print(label, results[label], flush=True)
        return sealed_write(args.out / "summary.json", policy | {"results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "feedback", "locks", "expanded", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    print(run(parser.parse_args())["artifact_sha256"])
