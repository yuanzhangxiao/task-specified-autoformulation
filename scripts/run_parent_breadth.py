"""Compare nested training-only parent searches under equal optimizer ceilings."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from collections.abc import Callable
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import audit_parent_breadth as audit
from scripts import parent_breadth_checks as gates
from scripts import parent_breadth_pool as pools
from scripts import run_integrated_training as engine
from scripts import run_joint_rehearsal as study
from scripts import run_public_cstr_discovery as storage

SIZES = {2: (2, 2), 6: (4, 3), 12: (6, 4), 24: (8, 4)}
CONTROL = 6
POLICY = {
    "protocol": "orion-training-parent-breadth-1",
    "training_only": True,
    "promote": False,
    "stages": {str(k): list(v) for k, v in SIZES.items()},
    "control_width": CONTROL,
    "budget_unit": "solver evaluations including retries and repaired variants",
    "screen": "one pooled start each, independent deep refit",
    "routing": "keep original actions; only fully admissible fits can rank",
}


def _code() -> dict:
    scripts = (
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (
                audit,
                pools,
                gates,
                gates.protection,
                gates.forecast_domain,
                gates.protected_response,
                study,
            )
        ),
    )
    return engine._identity() | {
        "breadth": {p.name: content_hash(p.read_text()) for p in scripts}
    }


def _caps(budget: int, n: int, m: int, k: int) -> tuple[int, int, int]:
    """Share the remainder before any fit. Never spend another candidate's slack."""
    if (
        type(budget) is not int
        or not 1200 <= budget <= 8000
        or not 0 <= k <= m <= n <= 24
    ):
        raise ValueError("Expected 1200 to 8000 calls and nested stages")
    first = budget // 96
    second = 2 * first
    last = min(4000, (budget - n * first - m * second) // max(k, 1))
    if k and last < max(48, second):
        raise ValueError("Insufficient budget for guarded deep fitting")
    return first, second, last


def _rank(item: tuple[str, dict]) -> tuple:
    key, score = item
    return score["nmse"] is None, score["nmse"], key


def _survivors(entries: dict, scores: dict, count: int, *, keep_old: bool) -> dict:
    """Reserve routes for historical, incomplete and structurally distinct parents."""
    if count >= len(scores):
        return dict.fromkeys(scores, "within_capacity")
    order = [k for k, _ in sorted(scores.items(), key=_rank)]
    chosen = {}

    def add(key, reason):
        if len(chosen) < count and key in scores:
            chosen.setdefault(key, reason)

    if keep_old:
        for key in scores:
            if entries[key]["previous"]:
                add(key, "registered")
    if order:
        add(
            order[0], "best_replay" if scores[order[0]]["nmse"] is not None else "first"
        )
    for key in order:
        if entries[key]["repair"]:
            add(key, "repair")
            break
    # A deterministic exploration slot ignores early numerical rank, including
    # absence of a replay. Prefer a graph not yet represented among survivors.
    remaining = [k for k in order if k not in chosen]
    seen = {entries[k]["graph"] for k in chosen}
    if remaining:
        key = min(
            remaining,
            key=lambda k: (
                entries[k]["graph"] in seen,
                content_hash(["exploration-v1", entries[k]["structure"]]),
            ),
        )
        add(key, "exploration")
    for key in order:
        if entries[key]["graph"] not in {entries[k]["graph"] for k in chosen}:
            add(key, "distinct_graph")
    for key in order:
        add(key, "rank")
    return chosen


def _timed(root: Path, key: str, pin: str, work: Callable) -> tuple[dict, float | None]:
    """Keep optional machine timing outside decision hashes and checkpoint keys."""
    previous = (root / f"{key}.json").exists()
    start = time.monotonic()
    result = storage.checkpoint(root, key, pin, work)
    timing = root / "timing" / f"{key}.json"
    if not previous:
        sealed_write(timing, {"upstream": pin, "seconds": time.monotonic() - start})
    if not timing.exists():
        return result, None
    record = sealed_read(timing)
    if record["upstream"] != pin:
        raise ValueError("Stale timing receipt")
    return result, record["seconds"]


def _entries(packet: dict) -> dict:
    """Track the parent ID, repair status and the actual graph being evaluated."""
    result = {}
    for i, row in enumerate(packet["pool"], 1):
        if not row["variants"]:
            continue
        (variant,) = row["variants"]
        result[f"p{i:02d}"] = audit._identify(variant["spec"]) | {
            "spec": variant["spec"],
            "name": variant["name"],
            "previous": row["exact"] in packet["previous"],
            "parent": row["exact"],
            "repair": variant["name"] != "original",
        }
    return result


def _best(rows: dict) -> str | None:
    return min(
        (k for k, r in rows.items() if r["eligible"]),
        key=lambda k: (rows[k]["nmse"], rows[k]["parameters"], k),
        default=None,
    )


def _arm(
    root: Path, pin: str, packet: dict, width: int, budget: int, control: bool
) -> tuple[dict, dict]:
    """Run one comparison, charging reused exact receipts to every invoking arm."""
    roster = packet["pool"][:width]
    entries = _entries(packet | {"pool": roster})
    middle, final = (min(len(entries), k) for k in SIZES[width])
    first, second, last = _caps(budget, len(entries), middle, final)
    stages = []
    timings = {}

    def evaluate(keys, stage, cap, selected):
        scores, times = {}, {}
        for key in keys:
            spec = entries[key]["spec"]
            label = f"{key}-{stage}-{cap}"
            match = content_hash([pin, label, spec])
            if stage == "deep":
                work = partial(
                    gates.deep, root / "receipts" / label, packet, spec, cap, match
                )
            else:
                work = partial(gates.probe, packet, spec, int(stage == "second"), cap)
            scores[key], times[key] = _timed(root / "work", label, match, work)
        timings[stage if selected else "control"] = times
        return scores

    current = list(entries)
    for name, cap, keep in (("first", first, middle), ("second", second, final)):
        rows = evaluate(current, name, cap, True)
        survivors = _survivors(entries, rows, keep, keep_old=name == "first")
        stages.append(
            {
                "stage": name,
                "cap_each": cap,
                "records": rows,
                "survivors": survivors,
                "unique": audit._unique([entries[k] for k in survivors]),
            }
        )
        current = list(survivors)
    rows = evaluate(current, "deep", last, True)
    stages.append(
        {
            "stage": "deep",
            "cap_each": last,
            "records": rows,
            "survivors": [k for k, s in rows.items() if s["eligible"]],
            "unique": audit._unique([entries[k] for k in rows if rows[k]["eligible"]]),
        }
    )
    work = [(k, r) for stage in stages for k, r in stage["records"].items()]
    spent = sum(r["calls"] for k, r in work)
    reserved = sum(s["cap_each"] * len(s["records"]) for s in stages)
    if spent > reserved or reserved > budget:
        raise ValueError("Exceeded registered budget")
    best = _best(rows)
    repairs = {k for k in entries if entries[k]["repair"]}
    result = {
        "width": width,
        "roster": [r["exact"] for r in roster],
        "shortfall": width - len(roster),
        "unique": audit._unique(roster),
        "screen": dict(Counter(r["screen"] for r in roster)),
        "evaluated": {
            k: {a: b for a, b in v.items() if a != "spec"} for k, v in entries.items()
        },
        "stages": stages,
        "ceiling": budget,
        "reserved": reserved,
        "calls": spent,
        "repair_calls_included": sum(r["calls"] for k, r in work if k in repairs),
        "retry_calls_included": sum(r["retry_calls"] for r in rows.values()),
        "sensitivity_calls_separate": sum(
            r["sensitivity_calls"] for r in rows.values()
        ),
        "repairs": {
            "screened": len(repairs),
            "deep": len(repairs & rows.keys()),
            "eligible": len(repairs.intersection(stages[-1]["survivors"])),
        },
        "winner": best,
        "eligible_coverage": int(best is not None),
        "training_events": len(packet["train"]),
        "training_nmse": rows[best]["nmse"] if best else None,
        "per_target": rows[best]["per_target"] if best else {},
    }
    # The exhaustive control reuses the exact final stage for each survivor.
    # Results for discarded parents are invisible to all screening decisions.
    if control and width == CONTROL:
        extra = evaluate([k for k in entries if k not in rows], "deep", last, False)
        union = rows | extra
        winner = _best(union)
        result["exhaustive"] = {
            "extra": extra,
            "eligible": [k for k, v in union.items() if v["eligible"]],
            "winner": winner,
            "winner_retained": winner in rows if winner else None,
            "extra_calls": sum(r["calls"] for r in extra.values()),
            "all_deep_calls": sum(r["calls"] for r in union.values()),
            "all_deep_ceiling": last * len(union),
            "training_nmse": union[winner]["nmse"] if winner else None,
        }
    return result, timings


def run(
    root: Path,
    task: str,
    subset: str = "full",
    budget: int = 8000,
    control: bool = False,
) -> dict:
    """Run one isolated fitting subset. Omitted event values never enter decisions."""
    _caps(budget, 24, 8, 4)
    if task not in study.TASKS:
        raise ValueError("Unknown task")
    _, _, data = engine._input(task, [])
    omit = study.splits(data["events"])[subset]
    _, _, fit_data = engine._input(task, omit)
    with _lock(root):
        plan = sealed_write(
            root / "plan.json",
            {
                "policy": POLICY,
                "budget": budget,
                "task": task,
                "subset": subset,
                "data": fit_data,
                "control": control,
                "code": _code(),
            },
        )
        pin = plan["artifact_sha256"]
        packet, duration = _timed(root, "pool", pin, partial(pools.prepare, task, omit))
        if (
            packet["data"] != fit_data
            or content_hash(packet["train"]) != fit_data["fold_sha256"]
        ):
            raise ValueError("Fitting subset changed")
        choices = {}
        times = {"generation": duration}
        link = content_hash([pin, packet])
        for width in SIZES:
            row, timings = _arm(root, link, packet, width, budget, control)
            times[str(width)] = timings
            choices[str(width)] = row
            print(
                task,
                subset,
                width,
                row["calls"],
                row["winner"],
                row["training_nmse"],
                flush=True,
            )
        sealed_write(root / "elapsed.json", times)
        return sealed_write(
            root / "summary.json",
            {
                "plan": pin,
                "packet": link,
                "blockers": packet["blockers"],
                "training_only": True,
                "prior_decisions_changed": False,
                "arms": choices,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=study.TASKS, required=True)
    parser.add_argument(
        "--subset",
        choices=("full", "fold-0", "fold-1", "fold-2", "fold-3"),
        default="full",
    )
    parser.add_argument("--budget", type=int, default=8000)
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    run(
        args.root / args.task / args.subset,
        args.task,
        args.subset,
        args.budget,
        args.control,
    )


if __name__ == "__main__":
    main()
