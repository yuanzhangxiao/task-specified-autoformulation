"""Compare progress-based and fixed allocations on sealed training finalists.

Retain every original two-parent finalist, including failures. The tighter-cap
checks are conditional on an earlier winner and are tabulated separately. This
experiment neither ranks the new fits nor scores omitted observations.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import assess_breadth_panel as panel
from scripts import parent_breadth_checks as gates

WIDTHS = ("2", "12", "24")
ARMS = ("fixed", "progress")


def _code() -> dict:
    return panel.experiment.identity() | {
        "pilot": {
            p.name: content_hash(p.read_text())
            for p in map(Path, (__file__, panel.__file__, gates.engine.__file__))
        }
    }


def _cohort(source: Path) -> tuple[dict, dict]:
    plan = sealed_read(source / "plan.json")
    lock = sealed_read(source / "locked.json")
    prior = plan["source"]
    study = panel.search.study
    subsets = ["full", *(f"fold-{i}" for i in range(study.POLICY["folds"]))]
    labels = {f"{task}/{fold}" for task in study.TASKS for fold in subsets}
    if (
        lock["plan"] != plan["artifact_sha256"]
        or plan["policy"] != panel.experiment.POLICY
        or prior["labels"] != sorted(labels)
        or lock["choices"].keys() != labels
    ):
        raise ValueError("Incomplete or unbound training cohort")
    return prior, lock


def _subset(source: Path, prior: dict, lock: dict, label: str) -> tuple[dict, dict]:
    """Verify the fitting rows, original roster and all historical charges."""
    here = source / label
    record = sealed_read(here / "summary.json")
    receipt = sealed_read(here / "pool.json")
    packet = receipt["result"]
    data = packet["data"]
    key = content_hash([lock["plan"], label, data])
    if (
        record["artifact_sha256"] != lock["choices"][label]
        or record["label"] != label
        or record["plan"] != lock["plan"]
        or receipt["upstream"] != key
        or record["packet"] != content_hash([key, packet])
        or record["blockers"] != packet["blockers"]
        or data["omitted"] != prior["splits"][label]
        or data["events"] != prior["events"][label]
        or data["events"] != [r["trajectory_id"] for r in packet["train"]]
        or any(not e.startswith("train_") for e in data["events"])
        or set(data["omitted"]).intersection(data["events"])
    ):
        raise ValueError("Changed fitting subset")
    panel.experiment.check_pool(packet, data, record["archived"])
    arms = record["arms"]
    for width in WIDTHS:
        panel._account(arms[width], width, packet["pool"])
    return packet, arms


def _pairs(source: Path, prior: dict, lock: dict) -> tuple[list, dict]:
    """Use the same equation, including any registered repair, in both arms."""
    pairs, unsupported = [], {}
    for label in prior["labels"]:
        packet, arms = _subset(source, prior, lock, label)
        base = arms["2"]
        finalists = base["stages"][-1]["records"]
        if packet["blockers"]:
            if finalists:
                raise ValueError("Blocked subset contains finalists")
            unsupported[label] = packet["blockers"]
            continue
        if len(finalists) != 2:
            raise ValueError("Missing original finalist")
        entries = panel.search._entries(packet)
        for name in sorted(finalists):
            spec = entries[name]["spec"]
            for width in WIDTHS if name == base["winner"] else ("2",):
                arm = arms[width]
                stage = arm["stages"][-1]
                if (
                    arm["evaluated"].get(name) != base["evaluated"][name]
                    or name not in stage["records"]
                ):
                    raise ValueError("Missing or changed finalist under tighter cap")
                panel.terminal(source / label, arm, name)
                pair = {
                    "label": label,
                    "candidate": name,
                    "width": width,
                    "cap": stage["cap_each"],
                    "spec_sha256": content_hash(spec),
                }
                pairs.append((pair, packet, spec, stage["records"][name]))
    return pairs, unsupported


def _verify(folder: Path, row: dict, cap: int) -> bool:
    """Reconcile every charged attempt of both starts including a declined retry."""
    first = sealed_read(folder / "fits/model.json")["result"]
    retry = sealed_read(folder / "recovery/model.json")["result"]
    second = retry["result"] or retry.get("declined_result")
    retained = retry["result"] if retry["status"] == "recovered" else first
    used = [0, 0]
    for fit in (first, second):
        if fit:
            for shot in fit["attempts"]:
                if shot["start"] not in (0, 1) or shot["calls"] < 0:
                    raise ValueError("Invalid start or cost")
                used[shot["start"]] += shot["calls"]
    if (
        not retained["guarded"]
        or row["fit_sha256"] != content_hash(retained)
        or retry["parent_sha256"] != content_hash(first)
        or row["cap"] != cap
        or row["calls"] != sum(used)
        or max(used) > cap // 2
        or row["calls"] != first["search_calls"] + retry["search_calls"]
        or row["retry_calls"] != retry["search_calls"]
        or row["retry_calls"] != (second or {}).get("search_calls", 0)
        or row["sensitivity_calls"]
        != (first["information"] or {}).get("calls", 0) + retry["information_calls"]
    ):
        raise ValueError("Fit identity or budget mismatch")
    return retained["numerical_agreement"]


def _one(job: tuple) -> tuple:
    out, pin, data, arm = job
    pair, packet, spec, reference = data
    label, name, width = pair["label"], pair["candidate"], pair["width"]
    folder = out / label / name / width
    if arm == "fixed":
        folder = folder / "fixed"
    key = content_hash([pin, pair, arm])
    row = gates.deep(folder, packet, spec, pair["cap"], key, progress=arm == "progress")
    if arm == "fixed" and row != reference:
        raise ValueError(
            f"Fixed control differs from archive at {label}/{name}/{width}"
        )
    agreed = _verify(folder, row, pair["cap"])
    print(label, name, width, arm, row["calls"], row["eligible"], flush=True)
    return (label, name, width), arm, row | {"numerical_agreement": agreed}


def _total(rows: list[dict]) -> dict:
    fields = (
        "calls",
        "retry_calls",
        "sensitivity_calls",
        "eligible",
        "numerical_agreement",
    )
    traces = [r["progress"]["progress"] for r in rows]
    return {
        "pairs": len(rows),
        "decisions": dict(Counter(d for t in traces for d in t["decisions"])),
        "restarted_starts": sum(len(t["restarted"]) for t in traces),
        "borrowed_calls": sum(t["borrowed"] for t in traces),
        "gained": sum(
            r["progress"]["eligible"] and not r["fixed"]["eligible"] for r in rows
        ),
        "lost": sum(
            r["fixed"]["eligible"] and not r["progress"]["eligible"] for r in rows
        ),
        **{a: {k: sum(r[a][k] for r in rows) for k in fields} for a in ARMS},
    }


def run(source: Path, out: Path, workers: int = 4) -> dict:
    """Pin the training archive and solver, resume both arms, and audit controls."""
    source, out = source.resolve(), out.resolve()
    if source.is_relative_to(out) or out.is_relative_to(source):
        raise ValueError("Separate the training archive and pilot output")
    if not 1 <= workers <= 16:
        raise ValueError("Use 1 to 16 workers")
    with _lock(out):
        prior, lock = _cohort(source)
        pairs, unsupported = _pairs(source, prior, lock)
        plan = sealed_write(
            out / "plan.json",
            {
                "protocol": "training-progress-allocation-1",
                "training_only": True,
                "lock": lock["artifact_sha256"],
                "code": _code(),
                "pairs": [p[0] for p in pairs],
                "unsupported": unsupported,
            },
        )
        pin = plan["artifact_sha256"]
        print("Registered", pin, len(pairs), "pairs", flush=True)
        ordered = sorted(pairs, key=lambda p: -p[3]["calls"])
        jobs = ((out, pin, p, a) for p in ordered for a in ARMS)
        records = {}
        with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
            for index, arm, row in (pool.map if pool else map)(_one, jobs):
                records.setdefault(index, {})[arm] = row
        results = [
            p | records[p["label"], p["candidate"], p["width"]] for p in plan["pairs"]
        ]
        if _cohort(source)[1] != lock or _code() != plan["code"]:
            raise ValueError("Changed source or code during pilot")
        return sealed_write(
            out / "summary.json",
            {
                "plan": pin,
                "training_only": True,
                "unsupported": unsupported,
                "results": results,
                "aggregate": {
                    w: _total([r for r in results if r["width"] == w]) for w in WIDTHS
                },
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(run(args.source, args.out, args.workers)["aggregate"])
