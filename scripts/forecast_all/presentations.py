"""Retrospective sensitivity to multiple prompts on identical numerical events."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release

from . import batch


def signature(rows: list[dict]) -> tuple:
    """Compare complete columns within each role, preserving duplicate channels."""
    data = sorted(rows, key=lambda r: r["trajectory_id"])
    if not data or len({r["trajectory_id"] for r in data}) != len(data):
        raise ValueError("Expected distinct event IDs")
    parts = [tuple((r["trajectory_id"], tuple(r["time"])) for r in data)]
    for role in ("targets", "inputs", "auxiliaries", "covariates"):
        names = data[0][role].keys()
        if any(r[role].keys() != names for r in data):
            raise ValueError("Role changes between events")
        # Each column spans every event. A different permutation per row is invalid.
        columns = []
        for k in names:
            series = tuple(
                r[role][k] if role == "covariates" else tuple(r[role][k]) for r in data
            )
            columns.append(series)
        parts.append(tuple(sorted(columns)))
    return tuple(parts)


def compare(packets: dict[str, list[dict]], events: list[dict]) -> dict:
    """Average losses across presentations first, never choose the best wording."""
    by_key = {(r["packet"], r["event"]): r for r in events}
    expected = {(p, r["trajectory_id"]) for p, rows in packets.items() for r in rows}
    if not expected or by_key.keys() != expected or len(by_key) != len(events):
        raise ValueError("Incomplete or repeated forecast roster")
    groups = defaultdict(list)
    for p, rows in sorted(packets.items()):
        groups[signature(rows)].append(p)
    records = []
    for same in groups.values():
        for e in sorted(r["trajectory_id"] for r in packets[same[0]]):
            block = [by_key[p, e] for p in same]
            if len({v["fold"] for v in block}) != 1:
                raise ValueError("Different omissions")
            row = {"presentations": same, "event": e, "fold": block[0]["fold"]}
            for k in ("primary", "reference", "persistence"):
                values = [r["nmse"].get(k) for r in block]
                row[k] = None if None in values else fmean(values)
            records.append(row)
    means = {}
    for k in ("primary", "reference", "persistence"):
        valid = [r[k] for r in records if r[k] is not None]
        means[k] = {
            "mean": fmean(valid) if valid else None,
            "complete": len(valid),
            "undefined": len(records) - len(valid),
        }
    return {
        "packets": len(packets),
        "requests": len(events),
        "groups": list(groups.values()),
        "group_events": len(records),
        "statistics": means,
        "rows": records,
    }


def run(
    out: Path, results: Path, root: Path, base: Path, numerical: Path, paths: list[Path]
) -> dict:
    """Keep this outcome-aware diagnostic exclusively downstream of scoring."""
    with _lock(out):
        locked = batch.verify(root, base, numerical, paths)
        scores = sealed_read(results / "ledger.json")
        plan = sealed_read(results / "plan.json")
        if (
            scores["plan"] != plan["artifact_sha256"]
            or plan["config"]["forecasts"] != locked["artifact_sha256"]
        ):
            raise ValueError("Different forecast panel")
        packets = {p.name: release.packet(p)[1] for p in paths}
        key = locks.pin(
            out,
            {"ledger": scores["artifact_sha256"]},
            {
                "analysis": content_hash(Path(__file__).read_text()),
                "panel": batch.identity(),
            },
        )
        return sealed_write(
            out / "summary.json", {"plan": key, **compare(packets, scores["events"])}
        )


if __name__ == "__main__":
    parser = batch.arguments()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    a = parser.parse_args()
    result = run(a.out, a.results, a.root, a.base, a.numerical, a.public)
    print(len(result["groups"]), result["group_events"], result["statistics"])
