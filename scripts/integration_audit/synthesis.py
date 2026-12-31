"""Collect all training checkpoints into an inspectable audit without selecting.

Only previously reconstructed training records are read. The tables expose
every assignment and every early graph and late compact attempt separately.
Origin records are historical slot labels, not identities of model providers.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from scripts.discovery_llm import protocol as p

from . import inventory
from .panel import summarize

STAGES = ("initial", "frozen", "library", "routed", "combined")


def assignment(key: str, item: dict) -> dict:
    state = item["stages"]
    phases = {}
    for phase in STAGES:
        current = state[phase]
        for k in ("loss", "floor", "old_point", "old_mean", "material"):
            phases[f"{phase}_{k}"] = current.get(k)
    last = state["combined"]
    witnesses = [w for w in last.get("witnesses", []) if w["missing"]]
    menu = item["menu"]
    counts = menu.get("counts", {})
    charged = item["queue"]["counts"]
    work = item["initial_work"]
    return {
        "assignment": key,
        **phases,
        "initial_capped": work.get("selected_only_capped", 0),
        "no_second_qualified": work.get("selected_without_partner", 0),
        "two_losses_apart": work.get("selected_wide", 0),
        "joint_pool": counts.get("pool"),
        "joint_screened": counts.get("pool_screened", 0),
        "joint_selected_screened": counts.get("picked_screened", 0),
        "first_screened_rank": menu.get("first_screened"),
        "initial_charged": charged["charged"],
        "initial_contradicted": charged.get("legacy_contradiction"),
        "initial_includes_missing_roots": charged.get("declared")
        if witnesses
        else None,
        "any_active_supported_loss": item["queue"]["best_supported_active"],
        "primary_action": item["revision"],
        "ordinary_gate": (item["gate"] or {}).get("reason"),
        "route_branch": item["group"],
        "graph_attempts": len(item["graph"]),
        "link_proposed": item["link"],
        "compact_changed": item["compact_changed"],
        "repeated_starts": len(item["repeats"]),
        "supported": item["supported"],
        "final_identity": last.get("model"),
        "missing": " ".join(f"{w['input']}->{w['target']}" for w in witnesses),
        "max_missing_gap_sd": max((w["peak_sd"] for w in witnesses), default=None),
    }


def attempts(key: str, r: dict):
    for label in ("graph", "compact"):
        same = {x["second"] for x in r["repeats"] if x["identical"]}
        for x in r[label]:
            checks = x["checks"]
            yield {
                "assignment": key,
                "step": label,
                "slot": x["slot"],
                "link_factors": "*".join(x["factors"]),
                "link_receiver": x["receiver"],
                "affected_target": x["target"],
                "calls": x["calls"],
                "stop": x["termination"],
                "qualified": x["qualified"],
                "loss": x["loss"],
                "admitted": x["admitted"],
                "reasons": " ".join(x["reasons"]),
                "forbidden": " ".join(f"{u}->{y}" for u, y in x["forbidden_conflicts"]),
                "numerical_issues": " / ".join(
                    " ".join(c["issues"]) for c in checks if c["issues"]
                ),
                "best_mesh_max": min(
                    (c["mesh_max"] for c in checks if c["mesh_max"] is not None),
                    default=None,
                ),
                "duplicate_numerics": label == "compact" and x["slot"] in same,
            }


def remaining(rows: dict) -> dict:
    """Stratify without accessing forecast requests, losses or withheld inputs."""
    live = defaultdict(list)
    for key, r in rows.items():
        if r["stages"]["combined"].get("material"):
            live[key.split("/")[0]].append(r)

    def aggregate(group: list[dict]) -> dict:
        menu = Counter()
        origins = defaultdict(Counter)
        charged = Counter()
        best = []
        status = Counter()
        for r in group:
            menu.update(r["menu"].get("counts", {}))
            for label, items in r["menu"].get("by_origin", {}).items():
                origins[label].update(items)
            q = r["queue"]
            charged.update(q["counts"])
            if q["best_supported_active"] is not None:
                best.append(q["best_supported_active"])
            status["supported"] += int(r["supported"])
            status["no_joint_entry_screened"] += int(
                r["menu"]["status"] == "checked" and r["menu"]["first_screened"] is None
            )
            status["no_declared"] += int(not q["counts"].get("declared"))
            status["missing_roots_absent_from_descriptors"] += int(
                not any(
                    w["input"] in s
                    for w in r["stages"]["combined"]["witnesses"]
                    if w["missing"]
                    for s in r["menu"].get("descriptor_drivers", {}).values()
                )
            )
            for step in ("graph", "compact"):
                for trial in r[step]:
                    status[step + "_mesh_rejected"] += int(
                        not trial["qualified"]
                        and any(
                            "mesh discrepancy" in t["issues"] for t in trial["checks"]
                        )
                    )
                    status[step + "_forbidden"] += int(
                        bool(trial["forbidden_conflicts"])
                    )
        return {
            "assignments": len(group),
            "endpoints": len({r["stages"]["combined"]["model"] for r in group}),
            "queue": dict(charged),
            "best_supported_active": min(best, default=None),
            "menu": dict(menu),
            "origin": {k: dict(v) for k, v in origins.items()},
            "counts": dict(status),
        }

    return {
        "overall": aggregate([row for group in live.values() for row in group]),
        "systems": {name: aggregate(group) for name, group in live.items()},
    }


def run(source: Path, pin: str, dest: Path, *, verify=False) -> dict:
    if dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("Use a separate folder for the tables")
    report = p.load(source / "report.json", pin)
    rows = {}
    for key, tag in report["jobs"].items():
        if not re.fullmatch(r"[\w-]+/s\d+", key):
            raise ValueError("Invalid assignment")
        item = p.load(source / "training" / (key + ".json"), tag)
        if item["job"] != key or item["plan"] != report["plan"]:
            raise ValueError("Substituted checkpoint")
        rows[key] = item["result"]
    if not rows or report["summary"] != summarize(list(rows.values())):
        raise ValueError("Unreconciled counts")
    master = [assignment(k, v) for k, v in rows.items()]
    detail = [attempt for k, v in rows.items() for attempt in attempts(k, v)]
    header = {
        "report": pin,
        "tool": p.sha(Path(__file__)),
        "csv": p.sha(Path(inventory.__file__)),
    }
    plan = p.save(dest / "plan.json", header, verify=verify)
    result = {
        "plan": plan,
        "assignments": inventory.ensure_csv(dest / "assignments.csv", master, verify),
        "attempts": inventory.ensure_csv(dest / "attempts.csv", detail, verify)
        if detail
        else None,
        "remaining": remaining(rows),
    }
    return {
        "seal": p.save(dest / "review.json", result, verify=verify),
        "assignments": len(rows),
        "attempts": len(detail),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("source", type=Path)
    cli.add_argument("pin")
    cli.add_argument("dest", type=Path)
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    print(json.dumps(run(a.source, a.pin, a.dest, verify=a.verify), sort_keys=True))


if __name__ == "__main__":
    main()
