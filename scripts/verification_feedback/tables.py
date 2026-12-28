"""Reproducible flat files. Each headline estimate gives one vote per system."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.formal_evaluation import identity as ids

from . import guard, ledger, review


def errors(system: str, row: dict):
    """Join checked events by position, retaining all outputs."""
    cases, channels, models = [], [], []
    for label, v in sorted(row["policies"].items()):
        arm, method, purpose = label.split("/")
        info = {
            "system": system,
            "panel": arm,
            "method": method,
            "role": purpose,
            "fit": v["fit"],
            "id": v["name"],
        }
        summary = {
            "grade": v["grade"],
            "complete_reading": v["covered"],
            "endorsed": v["supported"],
        }
        for stage in ("train", "validation"):
            training = stage == "train"
            data = row[stage]
            series = data["nmse"][v["fit"] if training else label]
            summary[stage] = fmean(fmean(q.values()) for q in series)
            if training:
                review.close(summary[stage], v["loss"])
            else:
                summary["fallbacks"] = sum(x["fallback"] for x in data["audit"][label])
                summary["worst_event"] = max(fmean(q.values()) for q in series)
            for i, (y, mse) in enumerate(zip(data["observed"], series, strict=True)):
                meta = info | {"split": stage, "event": y["trajectory_id"]}
                for channel, loss in mse.items():
                    channels.append(meta | {"target": channel, "nmse": loss})
                meta["nmse"] = fmean(mse.values())
                if not training:
                    receipt = data["audit"][label][i]
                    meta.update(
                        {
                            k: receipt[k]
                            for k in (
                                "slot",
                                "fallback",
                                "command_outside",
                                "start_outside",
                                "status",
                            )
                        }
                    )
                cases.append(meta)
        models.append(info | summary)
    return cases, channels, models


def main_scores(models: list[dict], systems: set[str]) -> list[dict]:
    """Require exactly one operational forecast per system and arm."""
    grouped = defaultdict(dict)
    for r in models:
        if r["role"] == "forecast":
            group = grouped[(r["panel"], r["method"])]
            if r["system"] in group:
                raise ValueError("Duplicate operational forecast")
            group[r["system"]] = r
    out = []
    for (panel, method), index in sorted(grouped.items()):
        if index.keys() != systems or not systems:
            raise ValueError("Missing forecast")
        rows = list(index.values())
        out.append(
            {
                "panel": panel,
                "method": method,
                "systems": len(rows),
                "supported": sum(r["grade"] == "supported" for r in rows),
                "conflicting": sum(r["grade"] == "conflicting" for r in rows),
                "unresolved": sum(r["grade"] == "unresolved" for r in rows),
                "endorsed": sum(r["endorsed"] for r in rows),
                "fallbacks": sum(r["fallbacks"] for r in rows),
                "mean_train": fmean(r["train"] for r in rows),
                "mean_validation": fmean(r["validation"] for r in rows),
                "median_validation": median(r["validation"] for r in rows),
                "worst_system": max(r["validation"] for r in rows),
            }
        )
    return out


def scopes(rows):
    """Groups can overlap. Their sum has no interpretation."""
    return {
        "all": rows,
        "operational": [r for r in rows if r["operational"]],
        "best_conflicting": [r for r in rows if r["stratum"] == "conflicting"],
        "best_unresolved": [r for r in rows if r["stratum"] == "unresolved"],
        "missing_route": [r for r in rows if r["route"]],
    }


def summary(records: list[dict], *, capacity: bool) -> list[dict]:
    groups = defaultdict(list)
    for row in records:
        groups[(row["panel"], row["method"])].append(row)
    out = []
    for (panel, method), members in sorted(groups.items()):
        for scope, rows in scopes(members).items():
            if not rows:
                continue
            totals = {
                "panel": panel,
                "method": method,
                "group": scope,
                "systems": len({r["system"] for r in rows}),
                "parents": len({(r["system"], r["parent"]) for r in rows}),
            }
            if capacity:
                fields = (
                    "pass",
                    "competitive",
                    "first_competitive",
                    "fixed_band",
                    "updated_band",
                    "coarse_pass",
                    "full_endorsement",
                    "newly_passed",
                    "softened",
                    "eligible",
                    "admissions",
                    "passes",
                    "distinct_passes",
                    "competitive_starts",
                    "distinct_graphs",
                    "same_mechanism_control",
                    "graphs_common",
                    "first_common",
                    "first_in_all",
                    "common_starts",
                    "extra_options",
                    "extra_emitted",
                )
                totals.update(
                    {
                        "branches": sum(r["branch"] is not None for r in rows),
                        "best_new_graph": sum(
                            r["pass"] and not r["best_old_graph"] for r in rows
                        ),
                        "best_static_call": sum(
                            bool(r["best_in_static"]) for r in rows
                        ),
                    }
                )
            else:
                fields = (
                    "eligible",
                    "protected",
                    "passes",
                    "competitive",
                    "prior_vector",
                    "calls",
                    "window",
                    "whole",
                    "unstable",
                    "audit_integrations",
                    "endpoints_checked",
                    "at_cap",
                    "lost_checks",
                    "new_conflicts",
                    "in_static_calls",
                    "in_static_graphs",
                )
                totals.update(
                    {
                        "starts": len(rows),
                        "different_runs": len({r["recipe"] for r in rows}),
                        "different_structures": len(
                            {(r["packet"], r["graph"]) for r in rows}
                        ),
                        "from_intermediate": sum(r["via"] != "root" for r in rows),
                        "intermediate_pass": sum(
                            r["via"] != "root" and r["passes"] for r in rows
                        ),
                        "new_graph_pass": sum(
                            r["passes"] and not r["prior_graph"] for r in rows
                        ),
                        "rejected_eligible": sum(
                            r["eligible"] and not r["protected"] for r in rows
                        ),
                    }
                )
            out.append(totals | {field: total(rows, field) for field in fields})
    return out


def total(rows: list[dict], field: str) -> int:
    """A rejected numerical point receives no scientific assessment."""
    if field in {"lost_checks", "new_conflicts"}:
        if any((r[field] is not None) != r["eligible"] for r in rows):
            raise ValueError("Missing or unexpected scientific assessment")
        return sum(r[field] for r in rows if r["eligible"])
    return sum(r[field] for r in rows)


def runtime(root: Path, rows: list[dict]) -> list[dict]:
    """A shared result costs one charged start each time it is used."""
    out = {}
    for r in rows:
        key = r["recipe"]
        if key not in out:
            folder = guard.folder(root, r["packet"], key)
            file = folder / "times" / (key + ".json")
            timing = None
            if file.is_file():
                info = sealed_read(file)
                if (
                    info["fit"] != r["receipt"]
                    or not math.isfinite(info["seconds"])
                    or info["seconds"] < 0
                ):
                    raise ValueError("Wrong time record")
                timing = info["seconds"]
            out[key] = {
                "system": r["system"],
                "recipe": key,
                "receipt": r["receipt"],
                "charges": 0,
                "seconds": timing,
                "calls": r["calls"],
                "window": r["window"],
                "whole": r["whole"],
                "integrations_checked": r["audit_integrations"],
            }
        item = out[key]
        if item["receipt"] != r["receipt"] or item["system"] != r["system"]:
            raise ValueError("Mismatched cache key")
        item["charges"] += 1
    return [out[k] for k in sorted(out)]


def flatten(row: dict):
    return {
        k: json.dumps(v, sort_keys=True, separators=(",", ":"))
        if type(v) in (list, dict)
        else v
        for k, v in row.items()
    }


def write(dest: Path, tables: dict) -> dict:
    dest.mkdir(exist_ok=True, parents=True)
    files = {}
    for name, rows in sorted(tables.items()):
        headers = list(dict.fromkeys(k for v in rows for k in v))
        fp = io.StringIO(newline="")
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        writer.writerows(flatten(v) for v in rows)
        content = fp.getvalue().encode()
        path = dest / (name + ".csv")
        if path.exists() and content != path.read_bytes():
            raise ValueError(f"Changed {name} table")
        if not path.exists():
            tmp = path.with_suffix(".part")
            tmp.write_bytes(content)
            tmp.replace(path)
        files[path.name] = ids.sha(path)
    return files


def study(root: Path, pin: str):
    _, tables, packets = review.read(root, pin)
    event, targets, models = [], [], []
    for system, item in sorted(packets.items()):
        events, channels, models_here = errors(system, item)
        event.extend(events)
        targets.extend(channels)
        models.extend(models_here)
    tables.update(
        events=event,
        targets=targets,
        models=models,
        performance=main_scores(models, set(packets)),
        repairs=summary(tables["capacity"], capacity=True),
        work=summary(tables["attempts"], capacity=False),
        timing=runtime(root, tables["attempts"]),
    )
    if {r["method"] for r in tables["work"]} != set(ledger.ARMS):
        raise ValueError("Incomplete methods")
    dest = root / "tables"
    return ids.write(
        dest / "index.json",
        {
            "review": pin,
            "source": ids.sha(Path(__file__)),
            "files": write(dest, tables),
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pin")
    args = parser.parse_args()
    with _lock(args.root / "tables"):
        print(study(args.root, args.pin))
