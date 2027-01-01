"""Measure actual use of the checks in authenticated training records.

Counts on different arms may share calculations. A check reached, a candidate
considered, an accepted result and a changed decision are separate quantities.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids

from . import catalogue, experiment, local


def slot_counts(slot):
    counts = Counter()
    link = slot["link"] or {}
    if slot["original"]:
        counts["inherited_start"] += 1
        if slot["admitted"]:
            counts["inherited_admitted"] += 1
        return counts
    method = slot["method"] or {}
    if method:
        counts["guarded_solve"] += 1
        counts["paired_objective"] += bool(method["paired"])
        counts["isolated_solve"] += bool(method["held"])
        counts["active_bound_reported"] += bool(method["at_bounds"])
        counts["termination." + method["convergence"]] += 1
    if link:
        counts["link"] += 1
        if "carrier" in link:
            counts["generated"] += 1
            counts["via_simulated_carrier"] += link["source"] != link["carrier"]
            counts["via_existing_receiver"] += link["target"] != link["receiver"]
            counts["relay"] += link["timing"] == "memory"
            counts["at_capacity_deletion"] += bool(link["replaced"])
            counts["form." + link["mode"]] += 1
    work = slot["work"]
    if (
        work["calls"] > 108
        or work["audits"] > 2
        or len(slot["checks"]) != work["audits"]
    ):
        raise ValueError("Miscounted endpoint reviews")
    counts["productive_near_cap"] += bool(
        (slot["progress"] or {}).get("recent_material_progress")
        and work["calls"] == 108
    )
    for row in slot["checks"]:
        counts["new_endpoints"] += 1
        counts["admissible_endpoints"] += bool(row["admitted"])
        counts["extra_mesh_candidates"] += bool(row["precision"])
        counts["extra_mesh_replays"] += len(row["precision"])
        counts["cleared_after_refinement"] += bool(
            row["precision"] and not row["issues"]
        )
        counts["qualified_after_refinement"] += bool(
            row["precision"] and row["admitted"]
        )
        counts.update("reason." + k for k in set(row["reasons"]))
        counts.update("failure." + k for k in set(row["issues"] or []))
        for a in row["removal"]:
            counts["ablation_checks"] += 1
            counts["ablation_unavailable"] += a["loss_change"] is None
            counts["positive_ablation"] += a["passed"]
    return counts


def arm_counts(arm, incumbent):
    count = Counter()
    status = arm["scope"]["decision"]
    model = arm["identity"] is not None
    proof = arm["conditional"]
    if arm["support"] and not model:
        raise ValueError("Support with no primary")
    count.update(
        assignments=1,
        primary=int(model),
        supported=int(arm["support"]),
        identity_change=int(arm["identity"] != incumbent["identity"]),
        lost_support=int(incumbent["support"] and not arm["support"]),
        gained_support=int(arm["support"] and not incumbent["support"]),
        mesh_primary=int(arm["factor"] > 1),
        coordinates=arm["variables"],
    )
    count["status." + status] += 1
    count["declared_failure"] += bool(arm["scope"]["missing"])
    count["inactive_failure"] += bool(arm["dormant"])
    if proof["status"] == "checked":
        count["conditional_review"] += 1
        count["conditional_failure"] += bool(proof["pairs"])
    if model:
        count["silent"] += bool(arm["silent"])
    for k, v in arm["work"].items():
        count["work." + k] += v
    for slot in arm["slots"]:
        count.update(slot_counts(slot))
    return count


def early_counts(info):
    counts = Counter()
    counts.update(
        starts=info["starts"],
        calls=info["calls"],
        initial_empty=not info["steps"]["initial"]["starts"],
        initial_none_eligible=not info["steps"]["initial"]["eligible"],
        original_reused=info["reused"],
        regressions_any=bool(info["regressions"]),
    )
    for stage, stats in info["steps"].items():
        for k in ("starts", "calls"):
            counts[stage + "." + k] += stats[k]
    for stage, flag in info["flags"].items():
        counts[stage + "." + flag] += 1
    for stage, losses in info["regressions"].items():
        counts.update(stage + ".lost." + k for k in losses)
    counts["invite." + str(info["invitation"])] += 1
    counts["route." + str(info["route"])] += 1
    return counts


def summarize(records):
    by = defaultdict(Counter)
    early = defaultdict(Counter)
    interventions = defaultdict(Counter)
    actions, physical = Counter(), Counter()
    streams = defaultdict(Counter)
    for item in records:
        if set(item["arms"]) != set(experiment.ALL) or set(item["early"]) != set(
            catalogue.ARMS
        ):
            raise ValueError("Incomplete training receipt")
        init = item["initial"]
        choices = init["pools"]
        dropped, restored = 0, 0
        for name, x in init["streams"].items():
            for group in ("all", "slots", "refill"):
                for k, value in x[group].items():
                    streams[name][group + "." + k] += value
            dropped += sum(v for k, v in x["slots"].items() if k != "eligible")
            restored += sum(v for k, v in x["refill"].items() if k != "unfilled")
        n = choices["screen"]["starts"]
        if (
            n + dropped != choices["unchanged"]["starts"]
            or n + restored != choices["regenerate"]["starts"]
        ):
            raise ValueError("Unaccounted initial vacancy")
        physical.update(
            jobs=1,
            initial_new_starts=init["unique_new"],
            initial_new_calls=init["unique_calls"],
            dropped=dropped,
            refilled=restored,
            duration_ns=item["elapsed"]["cpu_ns"],
            interrupted=item["elapsed"]["interrupted"],
        )
        for k in ("calls", "slots", "audits"):
            physical["new_local_" + k] += item["distinct_local"][k]
        local_menu = item["local"]
        actions["decision." + local_menu["action"]] += 1
        actions["ranked"] += local_menu["candidates"]
        actions["ports"] += len(local_menu["ports"] or [])
        actions["trace_calls"] += local_menu["trace_calls"] or 0
        actions["funded"] += len(local_menu["leaders"])
        for k, v in (local_menu["declined"] or {}).items():
            actions["declined." + k] += v
        for label, arm in item["arms"].items():
            comparison = "reference" if label in local.ARMS else "unchanged"
            counts = arm_counts(arm, item["arms"][comparison])
            by[label].update(counts)
            if label in local.ARMS and local_menu["leaders"]:
                interventions[label].update(counts)
        for label, stage in item["early"].items():
            early[label].update(early_counts(stage))
    if not physical:
        raise ValueError("Empty panel")
    return {
        "execution": dict(physical),
        "streams": dict(streams),
        "local_search": dict(actions),
        "shortlist": dict(interventions),
        "by_policy": dict(by),
        "early": dict(early),
    }


def run(analysis: Path, pin: str, dest: Path, *, verify=False):
    if dest.resolve().is_relative_to(analysis.resolve()):
        raise ValueError("A separate analysis is required")
    index = p.load(analysis / "summary.json", pin)

    def read():
        for k, v in sorted(index["jobs"].items(), reverse=verify):
            item = p.load(analysis / "cases" / (k + ".json"), v)
            if item["job"] != k or item["analysis"] != index["analysis"]:
                raise ValueError("Assignment mismatch")
            yield item

    summary = summarize(read())
    return p.save(
        dest,
        {"inputs": pin, "program": ids.sha(Path(__file__)), **summary},
        verify=verify,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
