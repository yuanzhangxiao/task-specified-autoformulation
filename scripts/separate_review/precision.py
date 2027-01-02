"""Post hoc sensitivity of issued NMSE contrasts to numerical integration.

Only use the paired event scores and distances already measured against DOP853.
For residual with norm sqrt(mse) and replay displacement r, the change in
squared norm has magnitude at most 2*sqrt(mse)*r+r**2. The weights agree
because every event uses a common grid for all of its outputs. This concerns
these two numerical realizations only. It cannot certify the exact solution.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.information_revision import comparison as c
from scripts.information_revision import tables
from scripts.separate_protection import policy

from .gates import _read
from .ledger import require, same


def radius(mse: float, r: float) -> float:
    """Absolute change bound under this specific numerical replay."""
    if min(mse, r) < 0 or not math.isfinite(mse + r):
        raise ValueError("Incomplete replay")
    v = r * (2 * math.sqrt(mse) + r)
    if not math.isfinite(v):
        raise ValueError("Unbounded replay difference")
    return v


def paired(a: tuple, b: tuple) -> float:
    """Identical forecasts of the same equation and request cancel exactly."""
    if a[2] != b[2]:
        return a[1] + b[1]
    require(a == b)
    return 0.0


def summarize(comparison: str, system: str, pairs: list[tuple]):
    """Include the change in comparator when checking a relative threshold."""
    left, right = zip(*pairs, strict=True)
    x, y = (c.mean(v[0] for v in side) for side in (left, right))
    margin = c.mean(paired(a, b) for a, b in pairs)
    delta = x - y
    old_shift = c.mean(v[1] for v in right)
    lower = max(1e-4, 0.05 * (y - old_shift))
    upper = max(1e-4, 0.05 * (y + old_shift))
    return {
        "comparison": comparison,
        "system": system,
        "delta": delta,
        "radius": margin,
        "sign_stable": abs(delta) > margin or margin == 0,
        "material": abs(delta) > max(1e-4, 0.05 * y),
        "material_stable": abs(delta) + margin <= lower or abs(delta) - margin > upper,
    }


def _records(replays, events):
    lookup = {}
    for v in replays:
        arm, rep = v["arm"].split(".")
        key = (v["id"] + "/" + rep, v["batch"], v["slot"], arm)
        require(key not in lookup and v["rms_sd"] != "")
        lookup[key] = v
    out = defaultdict(lambda: defaultdict(dict))
    for row in events:
        job, batch, slot, arm = (row[k] for k in ("job", "batch", "slot", "arm"))
        key = (job, batch, slot, arm)
        require(key in lookup)
        v = lookup.pop(key)
        require(
            row["selected"] == v["primary"]
            and row["served"] == v["served"]
            and row["fallback"] == v["fallback"]
        )
        loss = float(row["nmse"])
        out[job.split("/")[0]][job, batch, slot][arm] = (
            loss,
            radius(loss, float(v["rms_sd"])),
            v["stamp"],
        )
    require(not lookup and out)
    return out


def panel(replays, events, scores):
    records = _records(replays, events)
    require(set(records) == set(scores["families"]))
    rows = []
    for a, b in policy.PAIRS:
        for name, assignments in sorted(records.items()):
            require(all(set(v) == set(policy.ARMS) for v in assignments.values()))
            pairs = [(v[a], v[b]) for _, v in sorted(assignments.items())]
            item = summarize(a + "-" + b, name, pairs)
            left, right = [scores["systems"][k][name]["nmse"] for k in (a, b)]
            same(item["delta"], left - right)
            rows.append(item)
    return rows


def run(audit: Path, replay: str, outcomes: str, *, verify=False):
    base = audit / "precision"
    integration = p.load(audit / "replay/index.json", replay)
    raw = _read(audit / "replay/integration.csv", integration["table"])
    score = p.load(audit / "outcomes/index.json", outcomes)
    require(set(score["panels"]) == {r["panel"] for r in raw})
    files = {}
    for tag, seal in sorted(score["panels"].items(), reverse=verify):
        src = audit / "outcomes" / tag
        record = p.load(src / "summary.json", seal)
        events = _read(src / "events.csv", record["files"]["events"])
        curves = [r for r in raw if r["panel"] == tag]
        if verify:
            curves.reverse()
            events.reverse()
        rows = panel(curves, events, record["overall"])
        files[tag] = tables._csv(base / (tag + ".csv"), rows, verify)
    return p.save(
        base / "index.json",
        {
            "source": p.sha(Path(__file__)),
            "outcomes": outcomes,
            "replay": replay,
            "files": files,
        },
        verify=verify,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--audit", type=Path, required=True)
    cli.add_argument("--replay", required=True)
    cli.add_argument("--outcomes", required=True)
    cli.add_argument("--verify", action="store_true")
    print(run(**vars(cli.parse_args())))


if __name__ == "__main__":
    main()
