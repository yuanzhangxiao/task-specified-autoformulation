"""Time training-only checks, fits and selection forecasts on one CPU host."""

from __future__ import annotations

import argparse
import platform
from collections.abc import Callable
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import TypeVar

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import trajectory_nonnegative_fitting as bounded
from autoformalism.staged_topology import content_hash
from scripts import basin_family_stability as stability
from scripts import evidence_decision_panels as panels
from scripts import screen_t2_disposal_dependencies as screen
from scripts.construction_functions import file_hash
from scripts.matched_equation_experiment import _registered

ROOT = panels.OUTPUT / "decision-guarantees-20261129/costs"
REPEATS = 7
Answer = TypeVar("Answer")


def timed(fn: Callable, *args, **kwargs) -> tuple:
    """Time one actual computation on loaded inputs with a monotonic wall clock."""
    start = perf_counter_ns()
    result = fn(*args, **kwargs)
    return result, (perf_counter_ns() - start) * 1e-9


def _repeat(fn: Callable[[], Answer]) -> tuple[Answer, list[float]]:
    """Keep every timing and check that the scientific answer is reproducible."""
    values = [timed(fn) for _ in range(REPEATS)]
    if any(v[0] != values[0][0] for v in values):
        raise ValueError("Nondeterministic diagnostic")
    return values[0][0], [v[1] for v in values]


def _resume(root, key, identity, fn):
    """Complete each checkpoint once; repeat interrupted timing from the start."""
    path = root / f"{key}.json"
    if path.exists():
        receipt = sealed_read(path)
        if receipt["identity"] != identity:
            raise ValueError(f"Different timing identity at {path}")
        return receipt
    return sealed_write(path, {"identity": identity, **fn()})


def _t2_check(panel, pkt):
    def check():
        return screen.screen_dependencies(
            pkt["graph"], pkt["train_rows"], interpolation=pkt["interpolation"]
        )

    result, seconds = _repeat(check)
    frozen = _registered(
        panels.disposal.DEFAULT / "screens" / f"{panel['panel_id']}.json",
        panel["screen"],
    )
    if result != frozen["screen"]:
        raise ValueError("Timed disposal screen differs from registered evidence")
    return {"kind": "one bundle for every source law", "joint_seconds": seconds}


def _basin_check(rows):
    intervals, preparation = _repeat(lambda: panels.dry_intervals(rows))
    marginal, fresh = {}, {}
    for family, (_, power) in panels.BASIN_FORMS.items():
        expected, marginal[family] = _repeat(
            lambda p=power: panels.dry_check(intervals, p, 0.0001)
        )
        result, fresh[family] = _repeat(
            lambda p=power: panels.dry_check(panels.dry_intervals(rows), p, 0.0001)
        )
        if result != expected:
            raise ValueError("Reused dry intervals changed the certificate")
    return {
        "kind": "one shared interval preparation plus a certificate per power",
        "preparation_seconds": preparation,
        "marginal_seconds": marginal,
        "fresh_seconds": fresh,
    }


def _t2_fit(plan, panel, pkt, other_rows, alias):
    name = panels.T2_FORMS[alias]
    c = panel["candidates"][name]
    folder = panels.disposal.DEFAULT / "fits" / panel["panel_id"] / name
    _, _, previous, previous_digest = panels.disposal.load_endpoint(
        panels.disposal.DEFAULT, plan, panel, name
    )
    best = _registered(folder / "best.json", previous_digest)
    attempts = [
        _registered(folder / f"{s}.json", d)["result"]
        for s, d in best["starts"].items()
    ]
    target = plan["nonnegative_targets"]

    def refit():
        outcomes = []
        for start, v in c["starts"].items():
            form = c["formula"] | {"parameters": v}
            res = bounded.fit_nonnegative(
                c["graph"],
                form,
                pkt["train_rows"],
                targets=target,
                **plan["per_start_budget"],
            )
            outcomes.append((start, form, res))
        qualified = [t for t in outcomes if t[2]["status"] == "fitted"]
        winner = min(qualified, key=lambda t: t[2]["training_nmse"], default=None)
        return winner, sum(item[2]["evaluations"] for item in outcomes)

    (winner, count), seconds = timed(refit)
    scoring = []
    for assignment in panel["choice_rotations"]:
        selection = [other_rows[n] for n in assignment["selection_ids"]]
        panels._valid_ids(
            panel["fit_ids"], [e["trajectory_id"] for e in selection], 8, 4
        )
        if winner:
            _, form, result = winner
            forecasts, t = timed(
                lambda events=selection, form=form, result=result: [
                    panels.disposal.prior._forecast(c["graph"], form, result, e, target)
                    for e in events
                ]
            )
            scoring.append(
                {
                    "events": assignment["selection_ids"],
                    "seconds": t,
                    "statuses": [f["status"] for f in forecasts],
                }
            )
    return {
        "fit_seconds": seconds,
        "fit_evaluations": count,
        "fit_status": "fitted" if winner else "failed",
        "archive_fit_seconds": sum(a["seconds"] for a in attempts),
        "archive_evaluations": sum(a["evaluations"] for a in attempts),
        "archive_fit": previous_digest,
        "archive_training_nmse": previous["training_nmse"] if previous else None,
        "local_training_nmse": winner[2]["training_nmse"] if winner else None,
        "selection": scoring,
    }


def _basin_fit(i, alias, rows, held):
    plan, _, model, previous = panels._basin_endpoint(i, alias)
    panels._valid_ids([r["trajectory_id"] for r in rows], [held["trajectory_id"]], 5, 1)
    result, seconds = timed(
        panels.basin.fit_formula,
        plan["graph"],
        model["formula"],
        rows,
        **plan["budget"],
    )
    selection = []
    if panels.basin._admissible(result):
        score, t = timed(
            stability._held_score, plan["graph"], model["formula"], result, held
        )
        selection.append(
            {
                "events": [held["trajectory_id"]],
                "seconds": t,
                "statuses": [score["status"]],
            }
        )
    return {
        "fit_seconds": seconds,
        "fit_evaluations": result["evaluations"],
        "fit_status": result["status"],
        "archive_fit_seconds": previous["result"]["seconds"],
        "archive_evaluations": previous["result"]["evaluations"],
        "archive_fit": previous["artifact_sha256"],
        "archive_training_nmse": previous["result"]["training_nmse"],
        "local_training_nmse": result["training_nmse"],
        "selection": selection,
    }


def ratio_summary(records: list[tuple[float, dict]]) -> dict:
    """Estimate p>check/fit for a fixed planned fit with equivalent qualification."""
    all_fit, all_select, all_check, all_archive, ratios = [], [], [], [], []
    for check_seconds, fit in records:
        seconds = fit["fit_seconds"]
        # The policy buys only one rotation per episode. A reused fit appears once.
        select = (
            median([s["seconds"] for s in fit["selection"]])
            if fit["selection"]
            else 0.0
        )
        if (
            any(not isfinite(t) or t < 0 for t in (check_seconds, seconds, select))
            or seconds <= 0
        ):
            raise ValueError("Invalid measured time")
        all_fit.append(seconds)
        all_select.append(select)
        all_check.append(check_seconds)
        all_archive.append(fit["archive_fit_seconds"])
        ratios.append(check_seconds / (seconds + select))
    return {
        "unique_fits": len(records),
        "median_local_fit_seconds": median(all_fit),
        "median_archive_fit_seconds": median(all_archive),
        "median_local_selection_seconds": median(all_select),
        "median_fresh_check_seconds": median(all_check),
        "median_break_even_probability": median(ratios),
        "observed_break_even_range": [min(ratios), max(ratios)],
    }


def run(root: Path) -> dict:
    """Time the registered families on distinct training folds and reuse receipts."""
    plan = _registered(panels.disposal.DEFAULT / "plan.json", panels.DISPOSAL_PLAN)
    basin_training = _registered(panels.INPUTS / "train.json", panels.TRAIN)["train"][
        panels.BASIN
    ]
    events = {row["trajectory_id"]: row for row in basin_training}
    with _lock(root):
        reg = sealed_write(
            root / "plan.json",
            {
                "protocol": "same-host-action-cost-1",
                "t2_plan": panels.DISPOSAL_PLAN,
                "basin_rankings": panels.BASIN_RANKINGS,
                "basin_training": panels.TRAIN,
                "t2_families": panels.T2_FORMS,
                "basin_families": list(panels.BASIN_FORMS),
                "screen_repetitions": REPEATS,
                "fit_repetitions": 1,
                "budget": (
                    "Original per-family solver and starts, one disjoint selection "
                    "rotation per episode."
                ),
                "boundary": (
                    "Already-loaded training inputs and model formulas. "
                    "Wall seconds exclude file I/O, scheduling, operator startup, "
                    "and policy planning."
                ),
                "machine": {
                    "system": platform.system(),
                    "release": platform.release(),
                    "arch": platform.machine(),
                    "python": platform.python_version(),
                    **{p: version(p) for p in ("numpy", "scipy", "casadi")},
                },
                "code": {
                    Path(m).name: file_hash(Path(m))
                    for m in (
                        __file__,
                        panels.__file__,
                        screen.__file__,
                        bounded.__file__,
                        stability.__file__,
                        panels.disposal.prior.__file__,
                        panels.rollout.__file__,
                    )
                },
            },
        )
        ident = reg["artifact_sha256"]
        groups, receipts = {}, {}

        def save(panel_id, domain, get_check, get_fit):
            key = f"{domain}/{panel_id}"
            sc = _resume(root, f"{key}/screen", ident, get_check)
            receipts[key + "/screen"] = sc["artifact_sha256"]
            for a in ("simple", "extended"):
                rec = _resume(
                    root, f"{key}/{a}", ident, lambda family=a: get_fit(family)
                )
                receipts[key + "/" + a] = rec["artifact_sha256"]
                check = median(
                    sc["joint_seconds"] if domain == "t2" else sc["fresh_seconds"][a]
                )
                groups.setdefault(f"{domain}/{a}", []).append((check, rec))

        for p in plan["panels"]:
            pkt = _registered(
                panels.disposal.SOURCE / "packets" / f"{p['panel_id']}.json",
                p["packet"],
            )
            other = _registered(
                panels.disposal.SOURCE / "packets" / f"{p['other_packet_id']}.json",
                p["other_packet"],
            )
            if content_hash(other["train_rows"]) != p["opposite_sha256"]:
                raise ValueError("Mismatched selection pool")
            train = {row["trajectory_id"]: row for row in other["train_rows"]}
            save(
                p["panel_id"],
                "t2",
                lambda p=p, pkt=pkt: _t2_check(p, pkt),
                lambda a, p=p, pkt=pkt, train=train: _t2_fit(plan, p, pkt, train, a),
            )
        for i in range(6):
            design, _, _, _ = panels._basin_endpoint(i, "simple")
            rows = [events[e] for e in design["training"]]
            held = events[design["held"]]
            save(
                f"fold{i}",
                "basin",
                lambda rows=rows: _basin_check(rows),
                lambda a, i=i, rows=rows, held=held: _basin_fit(i, a, rows, held),
            )
        return sealed_write(
            root / "summary.json",
            {
                "plan": ident,
                "receipts": receipts,
                "by_family": {k: ratio_summary(v) for k, v in groups.items()},
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    print(run(parser.parse_args().root)["artifact_sha256"])
