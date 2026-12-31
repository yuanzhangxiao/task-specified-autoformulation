"""Reconstruct costs, graph changes, input bounds and substitutions before scoring."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.scratch_transfer import evidence as earlier

from . import backup, menu, solver, statistics, study


def _attempts(ledger: dict, arm: str) -> list[dict]:
    if ledger["status"] != "eligible" or arm not in menu.ARMS:
        return []
    row = ledger["arms"][arm]
    order = row["attempts"]
    slots = [ledger["slots"][key] for key in order]
    if (
        len(set(order)) != len(order)
        or len(slots) != 3
        or any(
            key != s["slot"]
            or s["work"]["calls"] > 108
            or s["work"]["audits"] > 2
            or not s["admissible"] == (not s["reasons"])
            for key, s in zip(order, slots, strict=True)
        )
        or any(row[k] != sum(s["work"][k] for s in slots) for k in ("calls", "audits"))
    ):
        raise ValueError("Wrong attempt or audit counts")
    return slots


def _validate(ledger: dict, parent):
    if ledger["status"] != "eligible":
        if ledger["arms"] or ledger["slots"] or (parent and "model" in parent):
            raise ValueError("Invalid ineligibility")
        return
    d, c = (ledger["arms"][k]["attempts"] for k in ("direct", "compact"))
    if d[0] != c[0] or any(
        a != b and b != f"cut-{i}" for i, (a, b) in enumerate(zip(d, c, strict=True))
    ):
        raise ValueError("Incorrect shared or held starts")
    for arm in menu.ARMS:
        chosen = solver.choose(parent, _attempts(ledger, arm))
        if chosen != menu.choice(ledger, parent, arm):
            raise ValueError("Different graph selection")
    distinct = {r["receipt"]: r["work"] for r in ledger["slots"].values()}
    if len(distinct) != ledger["physical"]["starts"] or any(
        ledger["physical"][k] != sum(v[k] for v in distinct.values())
        for k in ("calls", "audits")
    ):
        raise ValueError("Incorrect charges on shared receipts")


def _cell(prior, baseline, report, arm, route, pin):
    ledger = report["panel"]
    label = "compact" if arm == "combined" else arm
    chosen = menu.choice(ledger, baseline, label) if label in menu.ARMS else baseline
    slots = _attempts(ledger, label)
    reserves = backup.verify(route)
    graph = bool(slots)
    linear = arm in ("invariant", "combined", "shield")
    archive = arm in ("backup", "shield", "combined")
    if (
        route["mode"] != arm
        or route["selected"] != chosen
        or (prior["formal"] and not route["supported"])
        or report["decisions"][arm]
        != {
            "supported": route["supported"],
            "primary": route["primary"],
            "replacements": reserves,
        }
        or (chosen and baseline and not backup.protects(baseline, chosen))
    ):
        raise ValueError("Uncommitted graph, substitution or lost protection")
    added_calls = sum(s["work"]["calls"] for s in slots)
    added_audits = sum(s["work"]["audits"] for s in slots)
    screens = 0
    if graph and label != "polish":
        screens = sum(r["rollout"] for r in ledger["cap"])
        if label == "compact":
            screens += sum(r["rollout"] for r in ledger["cuts"])
    return {
        "model": pin,
        "primary": route["primary"],
        "replacements": reserves,
        "training_nmse": chosen["result"]["loss"] if chosen else None,
        "size": list(solver.size(chosen)) if chosen else None,
        "decision": chosen["slot"] if chosen else None,
        "formal": route["supported"],
        "claims": earlier._check(chosen["review"]["checks"] if chosen else []),
        "changed": chosen != baseline,
        "reduced": bool(chosen != baseline and chosen.get("seed", {}).get("cut")),
        "link": bool(chosen != baseline and chosen.get("seed", {}).get("link")),
        "function": bool(chosen and chosen.get("addition")),
        "added_starts": len(slots),
        "added_calls": added_calls,
        "added_audits": added_audits,
        "total_starts": prior["starts"] + len(slots),
        "total_calls": prior["calls"] + added_calls,
        "screens": screens,
        "removals": sum(len(s["ablation"]) for s in slots),
        "linear_solves": report["numeric"]["work"]["linear_solves"] if linear else 0,
        "numeric_available": linear and report["numeric"]["fitted"] is not None,
        "archive_reviews": len(report["archive"]) if archive else 0,
        "archive_eligible": sum(k.startswith("fit-") for k in reserves),
        "eligible": graph,
        "qualified": sum(bool(s["result"]) for s in slots),
        "admissible": sum(s["admissible"] for s in slots),
        "rejections": dict(Counter(r for s in slots for r in s["reasons"])),
    }


def _job(root, protected, j, item, prior):
    home = root / "fits" / j.name
    report = p.load(home / "result.json", item["result"])
    timer = p.load(home / "work/continuation/complete.json", item["work"])
    prev = prior[f"routed.s{j.rep}"]
    parent = p.load(protected / "fits" / j.name / "models/routed.json", prev["model"])[
        "selected"
    ]
    if (
        report["assignment"] != item["assignment"]
        or backup.name(parent) != report["parent"]
    ):
        raise ValueError("Changed report lineage")
    ledger = report["panel"]
    _validate(ledger, parent)
    cells = {}
    for arm in backup.ARMS:
        label = f"{arm}.s{j.rep}"
        pin = item["models"][label]
        route = p.load(home / "models" / (arm + ".json"), pin)
        row = _cell(prev, parent, report, arm, route, pin)
        if (
            row["primary"] != item["primary"][label]
            or row["replacements"] != item["replacements"][label]
            or route["result"] != item["result"]
            or route["arm"] != label
        ):
            raise ValueError("Different route at training lock")
        cells[label] = row
    focus = ledger.get("before", {})
    status = ledger["status"]
    detail = {
        "status": status,
        "prior_size": list(solver.size(parent)) if parent else None,
        "loss": prev["training_nmse"],
        "floor": focus.get("bound"),
        "material": bool(focus.get("witnesses")),
        "added": bool(ledger.get("proposal")),
        "opportunity": len(ledger.get("cuts", [])),
        "numeric_status": report["numeric"]["status"],
        "numeric_omission": report["numeric"]["omission_loss"],
        "work": {
            **ledger.get("physical", {}),
            "archive": len(report["archive"]),
            "linear_solves": report["numeric"]["work"]["linear_solves"],
            "cpu_ns": timer["cpu_ns"],
            "interrupted": int(timer["interrupted"]),
        },
    }
    return cells, detail


def costs(cases, arm):
    samples = [v[k] for v in cases.values() for k in statistics.labels(arm)]
    keys = (
        "eligible",
        "changed",
        "formal",
        "reduced",
        "link",
        "function",
        "added_starts",
        "added_calls",
        "added_audits",
        "total_calls",
        "total_starts",
        "linear_solves",
        "screens",
        "removals",
        "archive_reviews",
        "archive_eligible",
        "numeric_available",
        "qualified",
        "admissible",
    )
    return {
        "models": len(samples),
        **{k: sum(r[k] for r in samples) for k in keys},
        "denials": dict(sum((Counter(r["rejections"]) for r in samples), Counter())),
    }


def run(
    panel: Path,
    reference: Path,
    protected: Path,
    root: Path,
    pin: str,
    earlier_pin: str,
):
    lock, prior, _, jobs = study.load_lock(panel, reference, protected, root, pin)
    source = ids.read(protected / "analysis/training.json", earlier_pin)
    if source["training"] != lock["prior"]:
        raise ValueError("Wrong prior effort")
    cases = source["cases"]
    diagnostics = {}
    for j in jobs:
        old = prior["jobs"][j.name]
        current = lock["jobs"][j.name]
        if any(cases[j.case][a]["model"] != v for a, v in old["models"].items()):
            raise ValueError("Unmatched predecessor")
        if j.rep is None:
            continue
        more, detail = _job(root, protected, j, current, cases[j.case])
        cases[j.case].update(more)
        diagnostics[j.name] = detail
    if any(set(v) != set(lock["arms"]) for v in cases.values()):
        raise ValueError("Missing model")
    physical = Counter()
    for d in diagnostics.values():
        physical.update(d["work"])
    body = {
        "training": pin,
        "prior_evidence": earlier_pin,
        "runtime": ids.sha(Path(__file__)),
        "cases": cases,
        "diagnostics": diagnostics,
        "physical_extra": dict(physical),
        "prior_costs": source["costs"],
        "costs": {m: costs(cases, m) for m in backup.ARMS},
        "service": source["service"],
        "collector": source["collector"],
    }
    tag = ids.write(root / "analysis/training.json", body)[ids.DIGEST]
    return {
        "evidence": tag,
        "jobs": len(jobs),
        "models": sum(map(len, cases.values())),
        "interrupted": physical["interrupted"],
        "elapsed_cpu_s": physical["cpu_ns"] / 1e9,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("panel", "reference", "protected", "root"):
        parser.add_argument(k, type=Path)
    parser.add_argument("pin")
    parser.add_argument("earlier_pin")
    print(json.dumps(run(**vars(parser.parse_args())), sort_keys=True))


if __name__ == "__main__":
    main()
