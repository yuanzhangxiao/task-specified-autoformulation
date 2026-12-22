"""Test deletion at frozen single_edit coefficients on the original training run.

Admission refers to replay of this checkpoint, never to a refit, a replacement
of a sealed winner, or a claim that a mechanism is necessary in general.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts import orion_feature_contribution as removal
from scripts.coupled_revision import records, review, system
from scripts.feature_revision import cohort, experiment, features, fit, select
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.protected_rehearsal import audit, policy, shapes
from scripts.shape_screen import assemble

POLICY = "single_edit"


def _changes(group: dict, comparisons: list[tuple[dict, dict]]) -> dict:
    """Report identities as well as counts. Losses cannot cancel against gains."""
    wins, tests, losses = [], [], []
    for before, after in comparisons:
        a, b = features._passed(before)
        c, d = features._passed(after)
        wins.append(c - a)
        tests.append(d - b)
        losses.append(a - c)
    gains = features.gains(group, comparisons)
    return {
        "gains": gains,
        "new_complete": sorted(set.intersection(*wins)),
        "new_tests": sorted(set.intersection(*tests)),
        "lost_complete": sorted(set.union(*losses)),
    }


def _grid(group, before, after):
    """Measure one grid against its own incumbent."""
    return _changes(group, [(before, after)]) | {
        "nmse": after["nmse"],
        "baseline": before["nmse"],
        "delta": after["nmse"] - before["nmse"],
        "violations": features.guard(before, after),
        "protected_tests_lost": shapes.lost(before, after),
        "per_target": {
            n: {
                "baseline": v,
                "nmse": after["per_target"][n],
                "worst_before": max(e[n] for e in before["events"].values()),
                "worst_after": max(e[n] for e in after["events"].values()),
            }
            for n, v in before["per_target"].items()
        },
    }


def _assess(study, proof, group, refs, coarse, rule, grid, mode, *, saved=None):
    """Apply original numerical, scientific, earlier-anchor and focal checks."""
    if rule["parts"] != grid["fine"]:
        raise ValueError("Changed prediction grid")
    local = experiment._bind(study, proof, rule)
    check, other = fit.replay(local, rule["model"], grid)
    admission = features.audit(group, refs, check, coarse, other)
    out = {
        "cost": list(policy.cost(rule)),
        "model_sha256": content_hash(rule["model"]),
        "grid_gap_sd": check.get("gap"),
        "problems": check["problems"],
        "violations": admission["violations"],
        "passes": False,
        "independent": None,
        "grids": {},
    }
    if other is None or "report" not in check:
        return out
    fine = check["report"]
    if saved is not None:
        records.same(saved["report"], fine, "Changed selected report")
    pairs = [(coarse, other), (refs[-1], fine)]
    out.update(_changes(group, pairs))
    records.same(admission["gains"], out["gains"], "Different feature credit")
    out["grids"] = {
        k: _grid(group, *p) for k, p in zip(removal.GRIDS, pairs, strict=True)
    }
    out["earlier_violations"] = [
        sorted(set(review.lost(v, fine)) | set(shapes.lost(v, fine))) for v in refs[:-1]
    ]
    # Even a point rejected on loss or feature grounds can have a valid replay.
    if not check["problems"]:
        try:
            verified = audit._check(
                study,
                proof,
                [inputs(r) for r in study.rows],
                {"review": check},
                rule,
                grid,
            )
        except (
            ArithmeticError,
            ValueError,
            RuntimeError,
            np.linalg.LinAlgError,
        ) as exc:
            out["independent_failure"] = type(exc).__name__
            out["violations"] = sorted(set(out["violations"]) | {"independent_replay"})
            return out
        if saved is not None:
            for field in ("graph", "metrics", "equations"):
                records.same(verified[field], saved[field], "Changed selected " + field)
        out["independent"] = verified["metrics"]
        out["passes"] = select.passes(
            admission, mode, select.POLICIES[POLICY], refs[-1]["nmse"]
        )
    return out


def _compare(full: dict, reduced: dict) -> dict:
    """Check retention of the same focal events and all common complete gains."""
    if not full["passes"]:
        raise ValueError("Unverified structural selection")
    if reduced["independent"] is None:
        return {"status": "unresolved", "admissible_with_all_gains": False}
    lost = sorted(set(full["new_complete"]) - set(reduced["new_complete"]))
    missed = sorted(set(full["gains"]["events"]) - set(reduced["gains"]["events"]))
    return {
        "status": "assessed",
        "focal_events_lost": missed,
        "complete_gains_lost": lost,
        "individual_gains_lost": sorted(
            set(full["new_tests"]) - set(reduced["new_tests"])
        ),
        "removal_delta": {
            k: reduced["grids"][k]["nmse"] - full["grids"][k]["nmse"]
            for k in removal.GRIDS
        },
        "admissible_with_all_gains": reduced["passes"] and not lost and not missed,
    }


def _packet(panel, name, decision, group, selected):
    ref = panel.refs[name]
    saved, rows, proof, study, anchors = experiment.baseline(
        panel.root,
        panel.public,
        name,
        ref,
        panel.prior["plan"],
        panel.prior["tasks"][name],
    )
    grid = saved["prefix"]["grid"]
    if saved["artifact_sha256"] != decision["source"] or grid != decision["grid"]:
        raise ValueError("Different incumbent or replay grid")
    study, local, proof, parent, refs, coarse = experiment.restore(
        study, proof, saved, anchors, False
    )
    rule = selected["rule"]
    mode = selected["mode"]
    _, start, route, coords, steps = fit.coordinates(local, parent, group, mode)
    if (
        route != rule["route"]
        or system.shift(start, coords, steps, selected["z"]) != rule["model"]
    ):
        raise ValueError("Changed structural checkpoint")
    reduced = removal._remove(study.team.law, parent, selected)
    origin = saved["result"]["rule"]
    pruned = origin | {"model": reduced}
    cohort._check_cost(origin, pruned, "refit")
    args = study, proof, group, refs, coarse
    full = _assess(*args, rule, grid, mode, saved=decision["choices"][rule["choice"]])
    if full.get("gains") != selected["gains"] or full["cost"] != selected["cost"]:
        raise ValueError("Changed selected gains or complexity")
    removed = _assess(*args, pruned, grid, "refit")
    return {
        "choice": rule["choice"],
        "mode": mode,
        "kind": group["kind"],
        "target": study.team.law.targets[group["output"]],
        "events": [r["trajectory_id"] for r in rows],
        "targets": study.team.law.targets,
        "parts": {k: grid[k] for k in removal.GRIDS},
        "adjusted_parent_coordinates": [
            j
            for j, (a, b) in enumerate(
                zip(origin["model"]["point"], reduced["point"], strict=True)
            )
            if a != b
        ],
        "selected": full,
        "removed": removed,
        **_compare(full, removed),
    }


def _task(panel, dest, pin, name):
    tag = panel.refs[name]["public"]
    _, rows = assemble.read_public(panel.public / name, tag)
    _, decision, ranking, _ = cohort.case(panel, name)
    if len(rows) != decision["events"]:
        raise ValueError("Changed event count")
    picked = decision["decisions"].get(POLICY, {}).get("selected")
    if picked is None or picked["mode"] == "refit":
        return None
    if POLICY not in removal._picks(decision)[picked["rule"]["choice"]][1]:
        raise ValueError("Unbound structural selection")
    group = ranking["groups"][picked["index"]]
    key = content_hash([pin, tag, decision["artifact_sha256"]])
    return locks.stage(
        dest, tag, key, partial(_packet, panel, name, decision, group, picked)
    )


def diagnose(root: Path, source: Path, dest: Path) -> dict:
    """Verify all training decisions, then resume one sealed packet at a time."""
    public = root / "inputs"
    cold.separate(dest, [root, source])
    with _lock(dest):
        refs, prior, manifest = removal._source(
            root, public, source, cached=(dest / "plan.json").is_file()
        )
        panel = cohort.Panel(root, public, source, refs, prior, manifest, True, False)
        code = removal._identity() | {
            "prune": content_hash(Path(__file__).read_text()),
            "components_prune": {
                m.__name__: content_hash(Path(m.__file__).read_text())
                for m in (cohort, policy, audit, review, system)
            },
        }
        config = {
            "policy": POLICY,
            "manifest": manifest["artifact_sha256"],
            "refit": False,
        }
        pin = locks.pin(dest, config, code)
        tasks = {}
        for name in sorted(refs):
            result = _task(panel, dest, pin, name)
            if result is not None:
                tasks[refs[name]["public"]] = result
        if (refs, prior, manifest) != removal._source(
            root, public, source, cached=True
        ):
            raise ValueError("Changed source comparison")
        totals = {
            "packets": len(refs),
            "structural": len(tasks),
            "assessed": sum(t["status"] == "assessed" for t in tasks.values()),
            "retained_focal": sum(
                t.get("focal_events_lost") == [] for t in tasks.values()
            ),
            "retained_complete": sum(
                t.get("complete_gains_lost") == [] for t in tasks.values()
            ),
            "admitted": sum(t["removed"]["passes"] for t in tasks.values()),
            "admitted_with_all_gains": sum(
                t["admissible_with_all_gains"] for t in tasks.values()
            ),
        }
        return sealed_write(
            dest / "summary.json", {"plan": pin, "totals": totals, "tasks": tasks}
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "experiment", "dest"):
        parser.add_argument("--" + key, type=Path, required=True)
    a = parser.parse_args()
    result = diagnose(a.root, a.experiment, a.dest)
    print(
        json.dumps(
            {"digest": result["artifact_sha256"], **result["totals"]}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
