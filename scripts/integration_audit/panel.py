"""Audit a sealed transfer panel through the training lock. No forecast readers."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from itertools import pairwise
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.independent_verifier import training
from scripts.scratch_transfer import registry

from . import effort, equality, menus, supports
from . import training as audit


def _attempt(folder: Path, slot: dict, *, plan: str | None = None) -> dict:
    """Match starts and audited endpoints, independent of slot labels."""
    later = plan is None
    seed = slot["seed"] if later else slot["initial"]
    if seed["model"] != slot["model"]:
        raise ValueError("Substituted fit graph")
    recipe = [slot["model"], seed["theta"], slot["addition"]]
    stamp = (
        slot["stamp"]
        if later
        else p.digest(
            {
                "plan": plan,
                "slot": slot["slot"],
                "model": slot["model"],
                "start": seed["theta"],
                "addition": slot["addition"],
                "source": slot["source"],
            }
        )
    )
    if not re.fullmatch("[0-9a-f]{64}", stamp):
        raise ValueError("Invalid numerical key")
    raw = p.load(folder / "fits" / (stamp + ".json"), slot["receipt"])
    if (
        raw["plan"] != stamp
        or raw["work"] != slot["work"]
        or raw["progress"] != slot["progress"]
    ):
        raise ValueError("Inconsistent trial inputs or costs")
    result = min(
        (v for v in raw["audits"] if not v["issues"]),
        key=lambda v: v["loss"],
        default=None,
    )
    if result != slot["result"]:
        raise ValueError("Numerical checkpoint disagreement")
    link = seed["link"] if later else seed
    return {
        "slot": slot["slot"],
        "start": p.digest(recipe),
        "numerics": p.digest([raw["work"], raw["progress"], raw["audits"]]),
        "input": link["source"] if link else None,
        "target": link["target"] if link else None,
        "receiver": (link.get("receiver", link["target"]) if link else None),
        "factors": (link.get("factors", [link["source"]]) if link else []),
        "loss": result and result["loss"],
        "reasons": slot["reasons"],
        "qualified": result is not None,
        "admitted": slot["admissible"],
        "checks": [
            {key: v.get(key) for key in ("issues", "mesh_max", "mesh_rms")}
            for v in raw["audits"]
        ],
        "calls": raw["work"]["calls"],
        "termination": raw["work"]["termination"],
        "forbidden_conflicts": [
            [r["source"], r["target"]]
            for r in (slot["review"] or {}).get("checks", [])
            if r.get("role") == "forbidden" and r.get("status") == "conflict"
        ],
    }


def duplicates(earlier: list[dict], later: list[dict]) -> list[dict]:
    """Same task only. Matching shapes or losses alone do not imply duplication."""
    return [
        {
            "first": a["slot"],
            "second": b["slot"],
            "calls": b["calls"],
            "identical": a["numerics"] == b["numerics"],
        }
        for a in earlier
        for b in later
        if a["start"] == b["start"]
    ]


def _stages(history, base, library, routed, combined):
    result = {}
    for label in ("initial", base["primary"]):
        if base["primary"] is None:
            result[label or "frozen"] = {"status": "unavailable"}
            continue
        stage = base["strategies"][label]
        selected = stage["selected"][stage["forecast"]]["fit"]
        result["frozen" if label == base["primary"] else label] = history.measure(
            selected["option"] | {"result": selected["result"]}
        )
    for arm, point in (
        ("library", library),
        ("routed", routed),
        ("combined", combined),
    ):
        result[arm] = history.measure(point["selected"])
    return result


def _case(
    history: audit.Histories,
    roots: tuple[Path, ...],
    pins: dict,
    rep: str,
    identity: dict,
) -> dict:
    first, middle, end = roots
    base = ids.read(first / "frozen/result.json", pins["models"]["frozen." + rep])
    library = ids.read(first / "library/result.json", pins["models"]["library." + rep])
    routed = p.load(middle / "models/routed.json", pins["models"]["routed." + rep])
    extra = p.load(middle / "result.json", routed["result"])
    assignment = p.load(middle / "assignment.json", extra["registration"])
    screen = p.load(middle / "screen.json", assignment["screen"])
    combined = p.load(end / "models/combined.json", pins["models"]["combined." + rep])
    compact = p.load(end / "models/compact.json", pins["models"]["compact." + rep])
    final = p.load(end / "result.json", pins["result"])
    panel = final["panel"]
    path = extra["decisions"]["routed"]
    expected = (
        "none" if routed["selected"] is None else "fit-" + p.digest(routed["selected"])
    )
    if (
        library["parent"] != base[ids.DIGEST]
        or extra["library"] != library[ids.DIGEST]
        or path["selected"] != routed["selected"]
        or routed["arm"] != "routed." + rep
        or combined["arm"] != "combined." + rep
        or compact["arm"] != "compact." + rep
        or final["parent"] != expected
        or combined["result"] != pins["result"]
        or compact["result"] != pins["result"]
        or compact["selected"] != combined["selected"]
        or final["decisions"]["combined"]["primary"] != combined["primary"]
        or any(r["inputs"] != identity for r in (base, library, routed, combined))
    ):
        raise ValueError("Different origins or mismatched winners")
    stages = _stages(history, base, library, routed, combined)
    if "bound" in screen["details"]:
        audit.agree(stages["library"], screen["details"]["bound"])
    if "before" in panel:
        audit.agree(stages["routed"], panel["before"])
    graph = [
        _attempt(middle, extra["slots"][k], plan=extra["registration"])
        for k in path["slots"]
        if extra["slots"][k]["source"] == "graph"
    ]
    comp = panel["arms"].get("compact", {})
    attempts = [_attempt(end, panel["slots"][k]) for k in comp.get("attempts", [])]
    parent = base["strategies"].get(base["primary"], {})
    focus = [v for v in stages["combined"].get("witnesses", []) if v["missing"]]
    pool = ids.read(first / "frozen/initial/pool.json", base["pool"])
    roster = ids.read(first / "frozen/initial/nominations.json", pool["nominations"])
    usage = effort.tally(
        effort.evidence(first / "frozen/initial/receipts", pool),
        selected=stages["initial"].get("model"),
    )
    edits = effort.tally(
        effort.revision(first / "frozen/revision", parent),
        selected=stages["frozen"].get("model"),
    )
    if usage.get("fits", 0) != pool["computed"] or edits.get("fits", 0) != parent.get(
        "charged", 0
    ):
        raise ValueError("Unreconciled fit count")
    return {
        "initial_work": usage,
        "revision_work": edits,
        "stages": stages,
        "queue": history.queue(roster["slots"], pool, focus),
        "menu": menus.examine(history, roster),
        "revision": parent.get("action"),
        "revision_slots": parent.get("charged", 0),
        "initial_changed": parent.get("changed", False),
        "gate": library.get("gate"),
        "library_slots": len(library["slots"]),
        "library_ask": bool((library.get("gate") or {}).get("ask")),
        "scope": screen["details"]["scope"],
        "language_slots": path["extra"]["language_starts"],
        "linked_slots": len(graph),
        "reduced": bool(
            comp.get("slot") and panel["slots"][comp["slot"]]["seed"]["cut"]
        ),
        "fallback_available": bool(combined["alternatives"]),
        "routing": screen["details"]["diagnostic"],
        "group": path["group"],
        "changed": path["changed"],
        "route_slots": len(path["slots"]),
        "compact_changed": comp.get("changed", False),
        "supported": combined["supported"],
        "link": panel.get("proposal") is not None,
        "graph": graph,
        "compact": attempts,
        "repeats": duplicates(graph, attempts),
    }


def summarize(rows: list[dict]) -> dict:
    """Counts are by charged assignment, never independent scientific replicates."""
    stages = {}
    for label in ("initial", "frozen", "library", "routed", "combined"):
        measured = [
            r["stages"][label]
            for r in rows
            if r["stages"][label]["status"] == "checked"
        ]
        counts = {
            k: sum(r[k] for r in measured)
            for k in ("material", "old_point", "old_mean", "inactive_only", "addition")
        }
        stages[label] = {"checked": len(measured), **counts}
    stats = {
        k: dict(Counter(r[k] or "none" for r in rows))
        for k in ("revision", "group", "routing", "scope")
    }
    stats["gates"] = dict(
        Counter((r["gate"] or {}).get("reason", "no_gate") for r in rows)
    )
    stats.update(
        {
            k: sum(r[k] for r in rows)
            for k in (
                "initial_changed",
                "revision_slots",
                "library_slots",
                "route_slots",
                "library_ask",
                "language_slots",
                "linked_slots",
                "reduced",
                "fallback_available",
                "changed",
                "link",
                "compact_changed",
                "supported",
            )
        }
    )
    repeats = [x for r in rows for x in r["repeats"]]
    queue = Counter()
    ideas = Counter()
    flow = Counter()
    origins = {}
    support = Counter()
    for r in rows:
        items = r["stages"]
        if all(v["status"] == "checked" for v in items.values()):
            for name, curr in items.items():
                if curr["old_point"]:
                    support[name + "_point"] += 1
                if curr["material"]:
                    support[name + "_material"] += 1
            sequence = ("initial", "frozen", "library", "routed", "combined")
            for src, dest in pairwise(sequence):
                before, after = items[src], items[dest]
                if before["material"] != after["material"]:
                    change = "entered" if after["material"] else "left"
                    level = (
                        "same_floor"
                        if abs(before["floor"] - after["floor"]) <= 1e-11
                        else "changed_floor"
                    )
                    flow[f"{src}_to_{dest}_{change}_{level}"] += 1
        if r["menu"]["status"] == "checked":
            for origin, values in r["menu"]["by_origin"].items():
                origins.setdefault(origin, Counter()).update(values)
            ideas.update(r["menu"]["counts"])
            ideas["checked_menus"] += 1
            first = r["menu"]["first_screened"]
            if first is None:
                ideas["no_screened_graph"] += 1
            elif first > r["menu"]["counts"]["picked"]:
                ideas["first_below_cut"] += 1
        queue.update(r["queue"]["counts"])
    return {
        "assignments": len(rows),
        "work": {
            k: dict(sum((Counter(r[k]) for r in rows), Counter()))
            for k in ("initial_work", "revision_work")
        },
        "queue": dict(queue),
        "menu": dict(ideas),
        "menu_origins": {k: dict(v) for k, v in origins.items()},
        "transitions": dict(flow),
        "root_check": dict(support),
        "stages": stages,
        "actions": stats,
        "graph_attempts": sum(bool(r["graph"]) for r in rows),
        "graph_changes": sum(bool(r["graph"]) and r["changed"] for r in rows),
        "repeated_graph_starts": len(repeats),
        "identical_audits": sum(x["identical"] for x in repeats),
        "associated_calls": sum(x["calls"] for x in repeats),
    }


def run(
    public: Path,
    base: Path,
    routed: Path,
    combined: Path,
    pin: str,
    dest: Path,
    *,
    verify=False,
):
    """Bind each training decision to an externally supplied training digest."""
    inputs = (public, base, routed, combined)
    if any(dest.resolve().is_relative_to(r.resolve()) for r in inputs):
        raise ValueError("Audit needs its own output directory")
    if not re.fullmatch("[a-f0-9]{64}", pin):
        raise ValueError("External training lock required")
    lock = p.load(combined / "training/lock.json", pin)
    records = registry.cases(public, lock["manifest"])
    checks = {
        f.name: p.sha(f)
        for f in (
            Path(__file__),
            Path(audit.__file__),
            Path(equality.__file__),
            Path(effort.__file__),
            Path(menus.__file__),
            Path(supports.__file__),
            Path(supports.old.__file__),
            Path(supports.proof.__file__),
            Path(menus.search.__file__),
        )
    }
    plan = p.save(dest / "plan.json", {"training": pin, "code": checks}, verify=verify)
    jobs = {}
    systems = {}
    for key, item in records.items():
        identity = registry.packet_identity(public, item)
        packet, _ = registry.public_paths(public, item)
        history = audit.Histories(training.receive(packet))
        systems[key] = {
            "mean_nmse": history.mean_loss,
            "roles": history.roles,
            "source_sets": history.catalogue.report(),
            "full_prefix": {
                k: history.project(k, history.roles_in) for k in history.t.brief.y
            },
        }
        reps = sorted(
            {arm.split(".")[1] for arm in lock["arms"] if arm.startswith("combined.")}
        )
        if not reps or not all(re.fullmatch("s[0-9]+", r) for r in reps):
            raise ValueError("Expected registered combined repetitions")
        for rep in reps:
            job = key + "/" + rep
            roots = tuple(v / "fits" / job for v in (base, routed, combined))
            payload = _case(history, roots, lock["jobs"][job], rep, identity)
            obj = {"plan": plan, "job": job, "result": payload}
            jobs[job] = p.save(dest / "training" / (job + ".json"), obj, verify=verify)
    if set(jobs) != {j for j, w in lock["jobs"].items() if w["primary"]}:
        raise ValueError("Incomplete roster")
    items = [
        p.load(dest / "training" / (j + ".json"), tag)["result"]
        for j, tag in jobs.items()
    ]
    summary = summarize(items)
    seal = p.save(
        dest / "report.json",
        {"plan": plan, "systems": systems, "jobs": jobs, "summary": summary},
        verify=verify,
    )
    return {"seal": seal, **summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("public", "base", "routed", "combined"):
        parser.add_argument(name, type=Path)
    parser.add_argument("training_pin")
    parser.add_argument("dest", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.public,
                args.base,
                args.routed,
                args.combined,
                args.training_pin,
                args.dest,
                verify=args.verify,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
