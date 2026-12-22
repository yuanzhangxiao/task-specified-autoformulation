"""Frozen-coefficient removal diagnostic for a completed feature comparison.

This measures dependence of a particular forecast on an addition. There is no
refitting, reselection or inference that a mechanism is scientifically necessary.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import numeric, protocol, records
from scripts.feature_revision import experiment, features, fit, select
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.protected_rehearsal import (
    alignment,
    continuation,
    predict,
    run,
    shapes,
    wiring,
)
from scripts.shape_screen import assemble

GRIDS = ("check", "fine")
# Descriptive flag only. Retain raw differences too, even below the two-grid
# resolution used by coupled_revision.review.
RESOLUTION_SD = 1e-5


def _remove(law, parent: dict, selected: dict) -> dict:
    """Undo exactly one insertion, using the selected values of every survivor."""
    rule = selected["rule"]
    model = rule["model"]
    if selected["mode"] == "term" and rule["route"] == parent["route"]:
        if not model["terms"]:
            raise ValueError("No appended correction")
        reduced = {"terms": model["terms"][:-1], "point": model["point"][:-1]}
    elif selected["mode"] == "route" and not parent["route"] and rule["route"]:
        # Remove the inserted gain and any filter time coordinate. For a lag,
        # this also maps pre-existing term axes back past the deleted state.
        reduced = wiring.convert(law, model, rule["route"]["kind"], None)
    else:
        raise ValueError("Expected one new term or one new route")
    original = parent["model"]
    if reduced["terms"] != original["terms"] or len(reduced["point"]) != len(
        original["point"]
    ):
        raise ValueError("Deletion failed to restore the parent structure")
    return reduced


def _picks(decision: dict) -> dict:
    """Group structural checkpoints by their unique slot and audit identifier."""
    picks = {}
    for policy, entry in sorted(decision["decisions"].items()):
        item = entry["selected"]
        if item is None or item["mode"] == "refit":
            continue
        name = item["rule"]["choice"]
        saved, policies = picks.setdefault(name, (item, []))
        if (
            item != saved
            or decision["choices"][name]["rule"] != item["rule"]
            or item["violations"]
            or item["mode"] not in ("term", "route")
        ):
            raise ValueError("Inconsistent selected checkpoint")
        policies.append(policy)
    return picks


def _replay(study, model, parts):
    curve = numeric.replay(study.team, model, parts)
    if not np.isfinite(curve.y).all():
        raise ArithmeticError("Nonfinite forecast")
    return curve.y, study.report(model, curve)


def _choice(study, local, proof, parent, before, group, selected, saved, grid):
    """Verify issued gains first. A failed removal never counts as a lost repair."""
    rule = selected["rule"]
    full = experiment._bind(study, proof, rule)
    without = _remove(study.team.law, parent, selected)
    column = group["output"]
    kind = group["kind"]
    names = [r["trajectory_id"] for r in study.rows]
    predictions = {}
    comparisons = []
    tests = {(k["row"], column, k["key"]) for k in group["focus"]}
    focal = sorted({i for i, _, _ in tests})
    for key in GRIDS:
        y, report = _replay(full, rule["model"], grid[key])
        predictions[key] = y
        comparisons.append((before[key], report))
        tests &= features._passed(report)[1] - features._passed(before[key])[1]
    records.same(
        comparisons[-1][1], saved["report"], "Selected trajectory report changed"
    )
    gains = features.gains(group, comparisons)
    if gains != selected["gains"]:
        raise ValueError("Selected repairs changed")
    repaired = {names[i] for i in gains["events"]}
    result = {
        "mode": selected["mode"],
        "kind": kind,
        "output": study.team.law.targets[column],
        "focal_events": sorted(repaired),
        "focal_tests": len(tests),
        "without_sha256": content_hash(without),
        "grids": {},
        "status": "failed",
        "changed_both": None,
        "lost_both": None,
        "lost_tests_both": None,
    }
    # The local study carries any previously inherited route. It never carries
    # the new one. Preserve retained coefficients even if the resulting model
    # would no longer be admissible as a forecast.
    reduced = {}
    starts = np.cumsum([0, *[len(r["time"]) for r in study.rows]])
    for key in GRIDS:
        try:
            with np.errstate(invalid="raise", over="raise", divide="raise"):
                y, report = _replay(local, without, grid[key])
                complete, passed = features._passed(report)
                lost = sorted(
                    names[i]
                    for i in gains["events"]
                    if (i, column, kind) not in complete
                )
                delta = abs(predictions[key][:, column] - y[:, column])
                by_event = np.maximum.reduceat(delta, starts[:-1]) / study.sd[column]
                result["grids"][key] = {
                    "parts": grid[key],
                    "max_abs": float(delta.max()),
                    "max_sd": float(by_event.max()),
                    "changed": bool(by_event.max() > RESOLUTION_SD),
                    "focal_sd": {names[i]: float(by_event[i]) for i in focal},
                    "lost": lost,
                    "lost_tests": [[names[i], k] for i, _, k in sorted(tests - passed)],
                    "nmse_without": report["nmse"],
                    "domain_flags": report["reasons"],
                }
                reduced[key] = y
        except (
            ArithmeticError,
            RuntimeError,
            ValueError,
            np.linalg.LinAlgError,
        ) as exc:
            result["grids"][key] = {
                "parts": grid[key],
                "failure": type(exc).__name__,
                "message": str(exc),
            }
    if len(reduced) < 2:
        return result
    with np.errstate(over="ignore", invalid="ignore"):
        gap = float(np.max(abs(reduced["check"] - reduced["fine"]) / study.sd))
    a, b = (result["grids"][k] for k in GRIDS)
    common = sorted(set(a["lost"]) & set(b["lost"]))
    return result | {
        "status": "ok" if gap <= RESOLUTION_SD else "grid_unresolved",
        "grid_gap_sd": gap if np.isfinite(gap) else None,
        "changed_both": a["changed"] and b["changed"],
        "changed_focal_events_both": [
            names[i]
            for i in focal
            if min(a["focal_sd"][names[i]], b["focal_sd"][names[i]]) > RESOLUTION_SD
        ],
        "lost_both": common,
        "lost_one_grid_only": sorted(set(a["lost"]) ^ set(b["lost"])),
        "lost_tests_both": [v for v in a["lost_tests"] if v in b["lost_tests"]],
    }


def _packet(root, public, name, ref, prior, decision):
    picks = _picks(decision)
    if not picks:
        return {}
    saved, _, proof, study, anchors = experiment.baseline(
        root, public, name, ref, prior["plan"], prior["tasks"][name]
    )
    if (
        saved["artifact_sha256"] != decision["source"]
        or saved["prefix"]["grid"] != decision["grid"]
    ):
        raise ValueError("Different parent or replay grid")
    study, local, proof, parent, refs, coarse = experiment.restore(
        study, proof, saved, anchors, False
    )
    before = {"check": coarse, "fine": refs[-1]}
    groups = features.groups(refs[-1])
    return {
        tag: _choice(
            study,
            local,
            proof,
            parent,
            before,
            groups[item["index"]],
            item,
            decision["choices"][tag],
            decision["grid"],
        )
        | {"policies": policies}
        for tag, (item, policies) in picks.items()
    }


def _source(root, public, source, *, cached):
    """Recheck the sealed chain without rerunning construction on resume."""
    refs = sealed_read(root / "source/parents.json")
    folder = root / "connected"
    prior = sealed_read(folder / "manifest.json")
    verified = sealed_read(folder / "verified.json")
    # Hashing the full historical construction stack is expensive. Verify it
    # on first use. Later reads must match that same comparison digest and
    # the current replay source pin before a cached result can be returned.
    code = (
        sealed_read(source / "plan.json")["code"] if cached else experiment.identity()
    )
    previous = sealed_read(folder / "plan.json")
    pin = cold.check_plan(
        source, experiment.config(verified["artifact_sha256"], True, False), code
    )
    manifest = sealed_read(source / "manifest.json")
    names = {p.name for p in public.iterdir() if p.is_dir()}
    if (
        previous["code"] != code["connected"]
        or previous["config"]["inputs"] != refs["artifact_sha256"]
        or previous["artifact_sha256"] != prior["plan"]
        or verified["plan"] != prior["plan"]
        or verified["manifest"] != prior["artifact_sha256"]
        or pin != manifest["plan"]
        or any(d["tasks"].keys() != names for d in (refs, prior, verified, manifest))
    ):
        raise ValueError("Different original comparison")
    return refs["tasks"], prior, manifest


def _identity():
    """Pin the diagnostic and its replay dependencies independently of fitting."""
    return {
        "diagnostic": content_hash(Path(__file__).read_text()),
        "replay": predict.implementation(),
        "review": records.sources("protocol", "records"),
        "components": {
            m.__name__: content_hash(Path(m.__file__).read_text())
            for m in (
                experiment,
                features,
                fit,
                select,
                shapes,
                alignment,
                continuation,
                run,
                assemble,
                locks,
                cold,
            )
        },
    }


def _task(root, public, source, dest, pin, name, ref, prior, manifest):
    """Check packet contents and original receipts even on a cache hit."""
    tag = ref["public"]
    _, rows = assemble.read_public(public / name, tag)
    folder, key = protocol.assignment(source, manifest["plan"], ref)
    decision = run.check_folder(folder, key, manifest["tasks"][name])
    spec = prior["tasks"][name]
    roster = sealed_read(root / "connected" / tag / "selection.json")
    if (
        roster["artifact_sha256"] != spec["selection"]
        or roster["revision"] != decision["source"]
        or tag != decision["public"]
        or len(rows) != decision["events"]
        or len(rows) != ref["count"]
        or (
            decision["decisions"]
            and decision["decisions"].keys() != select.POLICIES.keys()
        )
    ):
        raise ValueError("Changed packet or feature selection")
    binding = content_hash([pin, tag, decision["artifact_sha256"]])
    choices = locks.stage(
        dest, tag, binding, lambda: _packet(root, public, name, ref, prior, decision)
    )
    return {"public": tag, "decision": decision["artifact_sha256"], "choices": choices}


def diagnose(root: Path, public: Path, source: Path, dest: Path) -> dict:
    """Analyze an unrenamed --compare run, checkpointing one packet at a time."""
    cold.separate(dest, [root, public, source])
    with _lock(dest):
        refs, prior, manifest = _source(
            root, public, source, cached=(dest / "plan.json").is_file()
        )
        config = {
            "comparison": manifest["artifact_sha256"],
            "resolution_sd": RESOLUTION_SD,
        }
        code = _identity()
        pin = locks.pin(dest, config, code)
        tasks = {
            name: _task(root, public, source, dest, pin, name, ref, prior, manifest)
            for name, ref in sorted(refs.items())
        }
        if (refs, prior, manifest) != _source(
            root, public, source, cached=True
        ) or code != _identity():
            raise ValueError("Source changed during replay")
        choices = [c for t in tasks.values() for c in t["choices"].values()]
        ok = [c for c in choices if c["status"] == "ok"]
        totals = {
            "packets": len(tasks),
            "unique_structural_choices": len(choices),
            "status": dict(Counter(c["status"] for c in choices)),
            "changed_both": sum(c["changed_both"] for c in ok),
            "with_focal_loss_both": sum(bool(c["lost_both"]) for c in ok),
            "focal_repairs": sum(len(c["focal_events"]) for c in ok),
            "focal_losses_both": sum(len(c["lost_both"]) for c in ok),
        }
        return sealed_write(
            dest / "summary.json", {"plan": pin, "totals": totals, "tasks": tasks}
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="Connected rehearsal root"
    )
    parser.add_argument(
        "--public", type=Path, required=True, help="Public training packets"
    )
    parser.add_argument(
        "--experiment", type=Path, required=True, help="Original --compare destination"
    )
    parser.add_argument(
        "--dest", type=Path, required=True, help="Separate diagnostic directory"
    )
    args = parser.parse_args()
    summary = diagnose(args.root, args.public, args.experiment, args.dest)
    print(
        json.dumps(
            {
                "summary": str(args.dest / "summary.json"),
                "sha256": summary["artifact_sha256"],
                **summary["totals"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
