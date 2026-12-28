"""Apply the same revision loop to a fresh training packet and fitted candidates.

There is no experiment archive or reference answer in this interface. Use the
typed input envelope of scripts.flow_verifier.public. Computation is bounded
to a single selected parent. Decisions on scientific coverage remain separate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from scripts.flow_verifier import engine, public
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.graph_release.release import read_json
from scripts.independent_verifier import training

from . import (
    choices,
    decisions,
    edits,
    evidence,
    guard,
    invitations,
    library,
    priority,
    screen,
    solver,
)

POLICIES = (*priority.ARMS, guard.NAME)


def sources() -> dict:
    modules = [
        __file__,
        choices.__file__,
        decisions.__file__,
        edits.__file__,
        evidence.__file__,
        guard.__file__,
        invitations.__file__,
        library.__file__,
        priority.__file__,
        screen.__file__,
        solver.__file__,
    ]
    return {
        "verifier": public.implementation(),
        "revision": {Path(p).name: ids.sha(Path(p)) for p in modules},
        "fitter": {
            f.name: ids.sha(f)
            for f in sorted((ids.PROJECT / "scripts/joint_fitting").glob("*.py"))
        },
    }


def enrollment(t, ctx, items: dict) -> dict:
    """Recompute every binding finding and use content-based tie breaking."""
    mapped = {}
    for display, item in sorted(items.items()):
        name = "input-" + ids.content_hash(item)
        mapped.setdefault(name, []).append(display)
    fits = {k: items[aliases[0]] for k, aliases in mapped.items()}
    rows = {k: evidence.evaluate(t, ctx, v) for k, v in fits.items()}
    covered = ctx.program.covered
    selection = decisions.select(rows, covered)
    primary = selection["complete"]["primary"]["key"]
    return {
        "fits": fits,
        "aliases": mapped,
        "rows": rows,
        "covered": covered,
        "selection": primary,
        "refined": selection,
        "jobs": {primary: ["primary"]},
    }


def disposition(p: dict) -> str:
    """Never route a measurement, proof or interpretation gap as a model fault."""
    name = p["selection"]
    r = p["rows"][name]
    if r["grade"] == "supported":
        return "retain" if p["covered"] else "retain_partial_reading"
    if not decisions.requests(r["checks"]):
        return "needs_more_evidence"
    if "model" not in p["fits"][name]["option"]:
        return "revision_unavailable_for_readout"
    return "construct"


def record(dest: Path, name: str, data: dict, verify: bool) -> str:
    path = dest / (name + ".json")
    if verify:
        ids.read(path, ids.content_hash(locks.plain(data)))
        return ids.content_hash(locks.plain(data))
    return ids.write(path, locks.plain(data))[ids.DIGEST]


def construct(
    t, ctx, p: dict, dest: Path, pin: str, method: str, verify: bool
) -> tuple:
    """Use the same bounded menus and schedules as the matched comparison."""
    name = p["selection"]
    trial = p["fits"][name]
    parent = p["rows"][name]
    menu = library.options(library.Task.make(t, ctx.program), trial)
    previous = record(dest, "menu", {"plan": pin, "menu": menu}, verify)
    controls = invitations.continuation(t, trial)
    history = {}
    for i in range(priority.WAVES):
        if method == guard.NAME and history:
            spec = guard.update(t, ctx, parent, menu, controls, history)
        else:
            arm = "feedback" if method == guard.NAME else method
            spec = invitations.plan_wave(t, ctx, arm, parent, menu, controls, history)
        plan = record(dest, f"round-{i}-plan", {"previous": previous, **spec}, verify)
        result = {}
        for slot, v in sorted(spec["slots"].items(), reverse=verify):
            result[slot] = solver.run(
                t, ctx, pin, dest / "cache", v, parent, history, verify
            )
        if result.keys() & history.keys() or len(result) != 2 * priority.WIDTH:
            raise ValueError("Changed round budget")
        previous = record(dest, f"round-{i}", {"plan": plan, "records": result}, verify)
        history.update(result)
    return history, previous


def decision(p: dict, result: dict, records: dict):
    """Export the equations, evidence and any missing interpretation."""
    final = result["complete"]
    first = final["primary"]["key"]
    selected = {first}
    alt = result["declared"]["scientific"]
    if alt:
        selected.add(alt["key"])
    values = {}
    for name in sorted(selected):
        grade, trial = choices.extract(p, records, name)
        values[name] = {
            "fit": trial,
            "assessment": grade,
            "endorsed": p["covered"] and grade["grade"] == "supported",
        }
    after = values[first]["assessment"]
    before = p["rows"][p["selection"]]
    change = decisions.differences(before["checks"], after["checks"])
    if not change["protected"]:
        raise ValueError("Revised forecast lost a binding finding")
    return {
        "forecast": first,
        "supported_alternative": alt["key"] if alt else None,
        "full_recommendation": final["scientific"],
        "selected": values,
        "changes": change,
        "before": before,
        "forecast_supported": final["primary"]["supported"],
        "eligible": sum(bool(v["assessment"]) for v in records.values()),
        "retained": len(choices.protected(records)),
        "admitted_support": sum(
            v["grade"] == "supported" for v in choices.protected(records).values()
        ),
        "charged": len(records),
        "covered": p["covered"],
    }


def run(packet: Path, request: Path, dest: Path, *, method="feedback", verify=False):
    """Content pins bind every checkpoint, including the input reading and policy."""
    if method not in POLICIES or request.is_symlink() or not request.is_file():
        raise ValueError("Expected a known policy and a regular request")
    if dest.is_symlink() or dest.resolve().is_relative_to(packet.resolve()):
        raise ValueError("Keep checkpoints separate from the public packet")
    t = training.receive(packet)
    if t.noisy or not t.measured.all():
        raise ValueError("The revision experiment requires dense clean observations")
    files = {p.name: ids.sha(p) for p in packet.iterdir()}
    law = read_seal(packet / "observation.json")
    obj = read_json(request)
    public.check(obj, packet.name)
    ctx = engine.context(t, obj["reading"], law, obj["limits"])
    if verify and not (dest / "result.json").is_file():
        raise ValueError("No completed revision")
    method_info = sources()
    config = {"input": ids.content_hash(obj), "training": files, "method": method}
    with _lock(dest):
        if (dest / "plan.json").is_symlink():
            raise ValueError("Invalid plan")
        pin = locks.pin(dest, config, method_info)
        p = enrollment(t, ctx, obj["trials"])
        parent = p["selection"]
        step = disposition(p)
        start = record(
            dest, "assessed", {"plan": pin, "step": step, "initial": p}, verify
        )
        history = {}
        if step == "construct":
            history, start = construct(t, ctx, p, dest, start, method, verify)
            result = choices.merge(p, parent, history)
        else:
            result = p["refined"]
        final = decision(p, result, history)
        out = {
            "previous": start,
            "method": method,
            "action": step,
            "parent": parent,
            "aliases": p["aliases"],
            "decision": result["complete"]["decision"],
            "residuals": {
                line.citation: list(line.remaining)
                for line in ctx.program.lines
                if line.remaining
            },
            **final,
        }
        if (
            files != {p.name: ids.sha(p) for p in packet.iterdir()}
            or read_json(request) != obj
            or method_info != sources()
        ):
            raise ValueError("Changed training inputs or method")
        tag = record(dest, "result", out, verify)
        return ids.read(dest / "result.json", tag)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("request", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--method", choices=POLICIES, default="feedback")
    parser.add_argument("--verify", action="store_true")
    answer = run(**vars(parser.parse_args()))
    print(
        json.dumps(
            {
                k: answer[k]
                for k in (
                    "method",
                    "action",
                    "parent",
                    "forecast",
                    "charged",
                    "eligible",
                    "retained",
                    "admitted_support",
                    "decision",
                    "forecast_supported",
                    "covered",
                    ids.DIGEST,
                )
            },
            indent=2,
        )
    )
