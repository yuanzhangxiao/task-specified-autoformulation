"""Fit a nominated edit against the best protected losses of its controls.

The only inputs are frozen training packets and the pre-refit screen. Never
consume an earlier challenger's fit, residuals or choice of problem rows.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import audit_selective_edits as audit
from scripts.run_public_cstr_discovery import checkpoint

screen = audit.screen
study = audit.study


def tighten(search, curves: list[dict]) -> None:
    """Intersect training guards, retaining the search's numerical reserve.

    Pooled scores are equal-weight averages of individual guarded rows and
    thus inherit their limit. Check them independently once more on replay.
    """
    errors = search.now.errors(curves)
    for k, loss in search.now.losses(errors).items():
        search.protected[k] = min(
            search.protected[k], float(loss[0]) + audit.solver.EPS / 2
        )
    for k, loss in search.extra_losses(errors).items():
        search.anchor[k] = min(search.anchor[k], float(loss[0]))


def _solve(args: tuple, controls: list, start: int) -> dict:
    folder, pin, packet, original, evidence, choice, budget = args

    def optimize():
        search = audit.extra.Protected(
            packet,
            original,
            evidence,
            choice["chosen"]["keys"],
            choice["focus"],
            budget,
        )
        for curves in (original["curves"], *controls):
            tighten(search, curves)
        return audit.solver.optimize(search, start)

    return checkpoint(
        folder, f"aligned-{start}", content_hash([pin, controls, start]), optimize
    )


def _controls(data: dict, review: dict) -> list | None:
    """Never fit against an unresolved or non-replayable control."""
    if not review["agreement"]:
        return None
    engine = audit.solver.refit_feedback.engine_for(data["packet"])
    controls = []
    for row in review["attempts"]:
        replay = engine.replay({"parameters": row["shot"]["parameters"]})
        if not replay or replay[0] != row["report"]["fit"]:
            raise ValueError("Inconsistent control replay")
        controls.append(replay[1]["curves"])
    return controls


def run(source: Path, probes: Path, out: Path, workers: int) -> dict:
    parents = sealed_read(source / "parents.json")
    menu = sealed_read(probes / "summary.json")
    if (
        menu["parents"] != parents["artifact_sha256"]
        or menu["code"] != screen.code()
        or not all(
            p["training_only"] is True and p["changes_decisions"] is False
            for p in (parents, menu)
        )
        or parents["records"].keys() != menu["results"].keys()
    ):
        raise ValueError("Unverified training inputs")
    policy = {
        "protocol": "control-aligned-edits-1",
        "training_only": True,
        "changes_decisions": False,
        "parents": menu["parents"],
        "screen": menu["artifact_sha256"],
        "code": content_hash(
            [Path(p).read_text() for p in (__file__, study.__file__, audit.__file__)]
        ),
    }
    jobs = []
    results = {}
    with _lock(out), ProcessPoolExecutor(max_workers=workers) as pool:
        pin = sealed_write(out / "plan.json", policy)["artifact_sha256"]
        for label, digest in parents["records"].items():
            data = screen.packet_at(source, label, digest)
            scores = menu["results"][label]
            edit = study._prepare(data, scores, menu["menus"][label])
            if edit is None:
                results[label] = {"status": "keep_incumbent", "reason": "No nomination"}
                continue
            entry = {"edit": edit, "pin": content_hash([pin, label, digest, edit])}
            args = study.inputs(out, label, entry, "control", data)
            tasks = [pool.submit(audit.extra._solve, (*args, i)) for i in (0, 1)]
            jobs.append((label, data, entry, args, tasks))
        comparisons = []
        for label, data, entry, args, tasks in jobs:
            control = study.review(args, [t.result() for t in tasks])
            controls = _controls(data, control)
            if not controls:
                results[label] = {
                    "status": "keep_incumbent",
                    "reason": "Unconfirmed control",
                }
                continue
            entry["pin"] = content_hash([entry["pin"], control, controls])
            args = study.inputs(out, label, entry, "challenger", data)
            tasks = [pool.submit(_solve, args, controls, i) for i in (0, 1)]
            comparisons.append((label, data, entry, args, tasks, control))
            print(label, "control confirmed", flush=True)
        for label, data, entry, args, tasks, control in comparisons:
            trial = study.review(args, [t.result() for t in tasks])
            reviews = {"control": control, "challenger": trial}
            record = checkpoint(
                out / label,
                "comparison",
                content_hash([entry, reviews]),
                lambda d=data, e=entry["edit"], r=reviews: audit.compare(d, e, r),
            )
            results[label] = {
                "status": record["status"],
                "edit": record["edit"],
                "digest": content_hash(record),
                "issues": {
                    ref: record[ref]["reasons"]
                    for ref in ("against_lock", "against_parent")
                },
                "gain_over_control": record["against_lock"]["gain_over_control"],
                "gain_over_lock": record["against_lock"]["gain_over_incumbent"],
            }
            print(label, results[label], flush=True)
        return sealed_write(out / "summary.json", policy | {"results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "probes", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    run(a.source, a.probes, a.out, a.workers)
