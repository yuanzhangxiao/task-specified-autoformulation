"""Audit refit decisions on the training side of two archived campaigns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.optimize import lsq_linear

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import conditional_coefficients as affine
from scripts import nonlinear_cases
from scripts import refit_opportunity as gates
from scripts.run_public_cstr_discovery import checkpoint

RADIUS = 0.25
SCOPES = ("full", "local", "block", "local_block")


def _offer(v: dict, case: dict) -> gates.Screen:
    q = gates.Screen(v["spec"], case["rows"], case["scales"], v["substeps"])
    if not np.isclose(q.loss, v["before"], atol=1e-10, rtol=1e-8):
        raise ValueError("Changed training loss at start")
    return q


def _group(v: dict) -> str:
    return content_hash(["starting_pattern", v["truth"]])


def _screen(q: gates.Screen, v: dict, best: dict) -> dict:
    free = v["free"]
    block = affine.choose(q.spec, free)
    scopes = {
        "full": q.bound(free),
        "local": q.bound(free, box=nonlinear_cases.local_box(v, RADIUS)),
    }
    if block:
        box = nonlinear_cases.local_box(v | {"free": block}, RADIUS)
        scopes.update(block=q.bound(block), local_block=q.bound(block, box=box))
    for bound in scopes.values():
        for name, group in [("overall", "overall"), ("pattern", _group(v))]:
            bound[name] = gates.decide(
                bound, best[group], competition=group, nmse_only=True
            )
    return {
        "id": v["id"],
        "before": q.loss,
        "target_nmse": q.losses,
        "proofs": q.proofs,
        "reach": q.reach,
        "scopes": scopes,
    }


def _bounded(q: gates.Screen, scope: dict) -> dict:
    """Solve the box-constrained affine subproblem and check actual rollout."""
    keys, box = scope["free"], scope["box"]
    ref = q.residuals(q.initial).ravel()
    widths = [box[k][1] - q.initial[k] for k in keys]
    design = np.column_stack(
        [q.residuals(q.initial | {k: box[k][1]}).ravel() - ref for k in keys]
    )
    lower = [(box[k][0] - q.initial[k]) / w for k, w in zip(keys, widths, strict=True)]
    fit = lsq_linear(design, -ref, bounds=(lower, np.ones(len(keys))), method="bvls")
    x = q.initial.copy()
    for k, w, d in zip(keys, widths, fit.x, strict=True):
        x[k] = float(np.clip(x[k] + w * d, *box[k]))
    actual = q.residuals(x).ravel()
    if not fit.success or not np.allclose(
        actual, ref + design @ fit.x, rtol=1e-7, atol=1e-9
    ):
        raise ValueError("Bounded affine control failed independent replay")
    return x


def _verify(q: gates.Screen, point: dict, scope: dict) -> float:
    """Check each replay against only the certificate that covers it."""
    if scope["start"] != q.start:
        raise ValueError("Trial belongs to a different start")
    for k, v in point.items():
        if k not in scope["free"] and q.initial[k] != v:
            raise ValueError("Changed a frozen coefficient")
        if scope["box"] is not None:
            lo, hi = scope["box"][k]
            if not lo <= v <= hi:
                raise ValueError("Outside declared search box")
    per = q.score(point)
    for y, loss in per.items():
        if y in scope["unchanged"] and not np.isclose(
            loss, q.losses[y], rtol=1e-10, atol=1e-12
        ):
            raise ValueError("Frozen target moved")
        if loss + gates.PAD < scope["by_target"][y]:
            raise ValueError("Contradicted a target bound")
    loss = fmean(per.values())
    if loss + gates.PAD < scope["floor"]:
        raise ValueError("Contradicted an aggregate bound")
    return loss


def _control(q: gates.Screen, v: dict, plan: dict) -> dict:
    """Use outcomes only after the decision checkpoint. No candidate promotion."""
    scopes = plan["scopes"]
    after = _verify(q, v["recovered"], scopes["full"])
    if not np.isclose(after, v["after"], atol=1e-10, rtol=1e-8):
        raise ValueError("Changed archived recovery")
    local = scopes["local"]
    inside = all(lo <= v["recovered"][k] <= hi for k, (lo, hi) in local["box"].items())
    if inside:
        _verify(q, v["recovered"], local)
    outcome = {"full": after, "ended_in_box": inside}
    if "block" in scopes:
        trial = affine.profile(
            q.spec, q.rows, q.scales, q.steps, scopes["block"]["free"]
        )
        if trial["status"] not in ("replayed", "unchanged"):
            raise ValueError("Missing affine control")
        point = _bounded(q, scopes["local_block"])
        outcome.update(
            block=_verify(q, trial["parameters"], scopes["block"]),
            local_block=_verify(q, point, scopes["local_block"]),
        )
        _verify(q, point, local)
    return outcome


def audit_fold(path: Path, case: dict, key: str) -> dict:
    """Evaluate every control even if a screening rule would exclude it."""
    if not case["variants"]:
        return {"abstention": case["reason"]}
    # Strip recovery receipts entirely from the pre-fit stage.
    starts = [
        {
            k: v[k]
            for k in ("id", "truth", "before", "spec", "substeps", "scope", "free")
        }
        for v in case["variants"]
    ]
    data = {k: case[k] for k in ("rows", "scales")}
    best = {}
    for v in starts:
        q = _offer(v, data)
        for group in ("overall", _group(v)):
            if group not in best or q.loss < best[group].loss:
                # Feasible for the numerical contest only. No scientific filter.
                best[group] = q.incumbent(group, eligible=True)
    if len({v["substeps"] for v in starts}) != 1:
        raise ValueError("Incomparable scoring grids")
    plans = []
    for i, v in enumerate(starts):
        name = path / str(i)
        upstream = content_hash(
            [key, data, starts[i], best["overall"].start, best[_group(v)].start]
        )
        plans.append(
            checkpoint(
                name, "screen", upstream, lambda v=v: _screen(_offer(v, data), v, best)
            )
        )
    observations = []
    for i, (v, plan) in enumerate(zip(case["variants"], plans, strict=True)):
        outcome = checkpoint(
            path / str(i),
            "control",
            content_hash([key, plan, v]),
            lambda v=v, plan=plan: _control(_offer(v, data), v, plan),
        )
        observations.append(outcome)
    return _summary(starts, plans, observations, best)


def _summary(starts: list, plans: list, observations: list, best: dict) -> dict:
    """Verify the minima and count patterns a single NMSE contest would erase."""
    lost = 0
    for group in ("overall", *sorted(set(best) - {"overall"})):
        slots = [i for i, v in enumerate(starts) if group in ("overall", _group(v))]
        mode = "overall" if group == "overall" else "pattern"
        if mode == "pattern" and all(
            plans[i]["scopes"]["full"]["overall"]["exclude"] for i in slots
        ):
            lost += 1
        for scope in ("full", "block", "local_block"):
            # All initial points stay available, including empty blocks.
            losses = [observations[i].get(scope, plans[i]["before"]) for i in slots]
            for i, loss in zip(slots, losses, strict=True):
                if (
                    scope in plans[i]["scopes"]
                    and plans[i]["scopes"][scope][mode]["exclude"]
                    and (loss <= best[group].loss or loss <= min(losses))
                ):
                    raise ValueError("Screen lost a winner or tie")
    results = {}
    for scope in SCOPES:
        records = [p["scopes"][scope] for p in plans if scope in p["scopes"]]
        results[scope] = {
            "count": len(records),
            **{
                mode: sum(b[mode]["exclude"] for b in records)
                for mode in ("overall", "pattern")
            },
        }
    for name, parent in (
        ("local", "full"),
        ("block", "full"),
        ("local_block", "block"),
    ):
        results[name]["broader_open"] = sum(
            s[name]["overall"]["exclude"] and not s[parent]["overall"]["exclude"]
            for s in (p["scopes"] for p in plans)
            if name in s
        )
    results["full"].update(patterns=len(best) - 1, patterns_lost_overall=lost)
    results["local"]["outside"] = sum(not o["ended_in_box"] for o in observations)
    results["local_block"]["improved_one_percent"] = sum(
        "local_block" in o and o["local_block"] < 0.99 * p["before"]
        for o, p in zip(observations, plans, strict=True)
    )
    return {"incumbent": best["overall"].loss, "results": results}


def run(
    out: Path,
    *,
    source: Path,
    archive: Path,
    orion: Path,
    previous: Path,
    search: Path | None = None,
    pilot: Path | None = None,
) -> dict:
    """Bind every experiment to its inputs, code, packages and fixed radius."""
    if (search is None) != (pilot is None):
        raise ValueError("Provide both finalist archives")
    for path in (source, archive, orion, previous, search, pilot):
        if path and (
            out.resolve().is_relative_to(path.resolve())
            or path.resolve().is_relative_to(out.resolve())
        ):
            raise ValueError("Separate input archives from the audit output")
    cases = nonlinear_cases.load(archive, source, orion, previous)
    scripts = Path(__file__).resolve().parent
    dependencies = (
        "run_refit_opportunity",
        "refit_opportunity",
        "refit_start_controls",
        "analyze_revision_graph",
        "conditional_coefficients",
        "nonlinear_cases",
        "nonlinear_rollout",
        "flux_certificate",
        "history_certificate",
        "shared_response_bound",
        "joint_affine_bound",
        "fit_skip_replay",
        "run_progress_fitting",
        "specification_contrast",
    )
    with _lock(out):
        plan = sealed_write(
            out / "plan.json",
            {
                "training_only": True,
                "diagnostic_only": True,
                "radius": RADIUS,
                "implementation": nonlinear_cases.recovery_census.implementation(),
                "scripts": {
                    k: content_hash((scripts / f"{k}.py").read_text())
                    for k in dependencies
                },
                "finalists": search is not None,
                "inputs": content_hash(cases),
            },
        )
        key = plan["artifact_sha256"]
        folds = {}
        for label, case in cases.items():
            folds[label] = checkpoint(
                out / label,
                "summary",
                key,
                lambda label=label, case=case: audit_fold(out / label, case, key),
            )
            print(label, len(case["variants"]), flush=True)
        first = [q["results"] for q in folds.values() if "results" in q]
        totals = (
            {s: {k: sum(q[s][k] for q in first) for k in first[0][s]} for s in SCOPES}
            if first
            else {}
        )
        summary = {"plan": key, "folds": folds, "total": totals}
        if search is not None:
            from scripts.refit_start_controls import audit

            summary["finalists"] = audit(search, pilot, out / "finalists")
        return sealed_write(out / "summary.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "archive", "source", "orion", "previous", "search", "pilot"):
        cli.add_argument(
            "--" + name, type=Path, required=name not in ("search", "pilot")
        )
    print(json.dumps(run(**vars(cli.parse_args()))["total"], indent=2))
