"""Post-decision analysis using training records only. Never used to select.

Compare an exact-reproduction exclusion with a loss budget. Reconstruct
what the order bound alone would have certified in invitation order and
against the best recorded training loss, without moving any fitting budget.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from scripts.feedback_paths import graph
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.joint_fitting import ledger

from . import bounds, deploy, diagnostics, order_limit, panel, training


def cutoff(loss: float | None) -> float | None:
    """Same reference band as the numerical selector for this experiment."""
    return None if loss is None else loss + max(0.0001, 0.05 * loss)


def outside(bound: Fraction, value: float | None) -> bool:
    """The numerical band includes ties. Compare to its actual stored endpoint."""
    return value is not None and bound > Fraction(value)


def audit_arm(
    task: ledger.Assignment,
    method: str,
    selected: dict,
    evidence: bounds.Observations,
    costs: dict[str, order_limit.Floor],
) -> list[dict]:
    """Audit each slot without removing representations from the science portfolio."""
    group = selected["groups"][method]
    names = task.rosters[method]
    registered = selected["models"]
    pool = {n: registered[n]["loss"] for n in [*names, "parent"] if n in registered}
    if not pool or set(pool) != set(group["qualified"]):
        raise ValueError("Different numerical pool")
    final = cutoff(min(pool.values()))
    if {n for n, v in pool.items() if v <= final} != set(group["band"]):
        raise ValueError("Changed band")
    parent = pool.get("parent")
    current = parent
    out = []
    for name in names:
        rec = task.records[name]
        model = graph.restore(task.brief, rec["option"]["model"])
        structural = bounds.screen(model, evidence)
        bound = order_limit.lower_bound(model, evidence, costs)
        before = cutoff(current)
        excluded = outside(bound, before)
        loss = pool.get(name)
        endpoints = [
            registered[k]["loss"] for k in (name, name + "+") if k in registered
        ]
        if any(bound > Fraction(v) for v in endpoints):
            raise ValueError("A numerical result beats the continuous-model bound")
        if excluded and name in group["band"]:
            raise ValueError("A numerical finalist would have been removed")
        out.append(
            {
                "arm": method,
                "slot": name,
                "graph": model.key,
                "exact_match_excluded_by_original_screen": bool(structural["excluded"]),
                "within_event_bound": structural["lower_bound"],
                "original_reversals": len(structural["reversals"]),
                "bound": float(bound),
                "exact_fraction": str(bound),
                "parent_threshold": cutoff(parent),
                "threshold_before_slot": before,
                "final_threshold": final,
                "outside_parent_band": outside(bound, cutoff(parent)),
                "outside_running_band": excluded,
                "outside_final_band": outside(bound, final),
                "earlier_fit_loss": loss,
                "recorded_eligible_points": len(endpoints),
                "mechanism_checklist_pass": (
                    name in registered and name in group["supported"]
                ),
                "finalist": name in group["band"],
                "evaluations": sum(
                    rec["result"]["work"][k] for k in ("local", "rollout")
                ),
            }
        )
        if loss is not None and not excluded:
            current = min(loss, current) if current is not None else loss
    if current != min(pool.values()):
        raise ValueError("Replay changed the minimum")
    return out


def summarize(rows: list[dict]) -> dict:
    """Slot counts include failed fits. Repeated requests stay charged per arm."""
    out = {}
    for method in sorted({r["arm"] for r in rows}):
        records = [r for r in rows if r["arm"] == method]
        excluded = [r for r in records if r["exact_match_excluded_by_original_screen"]]
        out[method] = {
            "slots": len(records),
            "eligible_points": sum(r["recorded_eligible_points"] for r in records),
            "exact_exclusions": len(excluded),
            "outside_parent": sum(r["outside_parent_band"] for r in records),
            "outside_running": sum(r["outside_running_band"] for r in records),
            "outside_final": sum(r["outside_final_band"] for r in records),
            "ambiguous_exact_exclusions": sum(
                not r["outside_final_band"] for r in excluded
            ),
            "checklist_pass_outside_final": sum(
                r["outside_final_band"] and r["mechanism_checklist_pass"]
                for r in records
            ),
            "prior_evaluations": sum(r["evaluations"] for r in records),
            "outside_running_evaluations": sum(
                r["evaluations"] for r in records if r["outside_running_band"]
            ),
        }
    return out


def audit(src: training.Sources, selection: str) -> dict:
    entries = deploy.decisions(src, selection)
    packets = read_json(src.original.pilot / "intake.json")["packets"]
    tasks = ledger.load(src.original, src.root / "fits", panel.JOINT)
    sources = {m.name: ids.sha(m) for m in (Path(__file__), Path(order_limit.__file__))}
    tags = {"selection": selection, "sources": sources, "tasks": {}}
    output = src.root / "tolerance"
    rows = []
    for task in tasks:
        k = task.key
        brief, entry = entries[k]
        tag = {"task": task.binding, "selection": entry[ids.DIGEST], "sources": sources}
        path = output / k / "report.json"
        if path.exists():
            from autoformalism.rebuttal.prefit_replay import sealed_read

            result = sealed_read(path)
            if any(result[key] != v for key, v in tag.items()):
                raise ValueError("Changed audit input")
        else:
            pid = entry["packet"]
            pkt = packets[pid]
            folder = src.original.pilot / "intake" / pid
            for name in ("observation.json", "train.json"):
                if ids.sha(folder / name) != pkt["files"][name]:
                    raise ValueError("Changed training input")
            law = read_seal(folder / "observation.json")
            clean = law["percent"] == 0 and law["post_start_errors"] == "none"
            _, _, data = src.original.training(k, brief, entry["parent"])
            obs = bounds.observe(brief, data["rows"], clean=clean)
            costs = order_limit.limits(
                brief, data["rows"], entry["settings"]["sd"], clean=clean
            )
            records = [
                {"system": pkt["system"], **item}
                for arm in task.rosters
                for item in audit_arm(task, arm, entry, obs, costs)
            ]
            result = ids.write(path, {**tag, "slots": records})
        tags["tasks"][k] = result[ids.DIGEST]
        rows.extend(result["slots"])
    if tags["tasks"].keys() != entries.keys():
        raise ValueError("Missing training task")
    summary = ids.write(output / "summary.json", tags | {"counts": summarize(rows)})
    (output / "training.csv").write_text(diagnostics.csv_table(rows))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("selection")
    args = parser.parse_args()
    answer = audit(training.Sources.at(args.base, args.root), args.selection)
    print(answer["counts"], answer[ids.DIGEST])
