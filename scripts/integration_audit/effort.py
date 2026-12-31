"""Count actual optimizer paths in immutable fitting receipts, without refitting."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.verification_feedback.priority import WAVES

from .training import realized


def evidence(folder: Path, pool: dict):
    """One entry per distinct numerical request in a single initial search."""
    seen = {}
    for cost in pool["costs"].values():
        stamp, receipt = cost["stamp"], cost["receipt"]
        if not re.fullmatch("[a-f0-9]{64}", stamp):
            raise ValueError("Invalid receipt address")
        if stamp in seen:
            if seen[stamp] != cost:
                raise ValueError("Inconsistent repeated request")
            continue
        seen[stamp] = cost
        raw = ids.read(folder / (stamp + ".json"), receipt)
        if (
            raw["plan"] != stamp
            or raw["diagnostic"]["calls"] != cost["calls"]
            or raw["result"]["issues"] != cost["issues"]
            or raw["result"].get("loss") != cost["loss"]
        ):
            raise ValueError("Receipt does not reproduce queue")
        yield raw


def revision(folder: Path, selection: dict):
    """Follow both plans backwards from the independently bound decision."""
    if not selection.get("charged"):
        return
    last = selection["last"]
    for i in reversed(range(WAVES)):
        values = ids.read(folder / f"round-{i}.json", last)
        plan = ids.read(folder / f"round-{i}-plan.json", values["plan"])
        if plan["slots"].keys() != values["records"].keys():
            raise ValueError("Incomplete scientific revision")
        yield from values["records"].values()
        last = plan["previous"]


def tally(rows, *, selected: str | None = None) -> dict:
    """Endpoint qualification, a local solver stop and two-start agreement differ."""
    totals = Counter()
    pairs = defaultdict(dict)
    matched = set()
    selected_stops = []
    for row in rows:
        num = row["diagnostic"]
        work = num["work"]
        whole = work["whole"]
        result = row["result"]
        if (
            num["calls"] != sum(v["calls"] for v in work.values())
            or not 0 < num["calls"] <= num["budget"]
        ):
            raise ValueError("Corrupt fitting ledger")
        success = not result["issues"]
        stop = whole["termination"]
        totals.update(
            fits=1,
            calls=num["calls"],
            window=int("window" in work),
            attempted_audits=len(num["trials"]),
            two_audits=int(len(num["trials"]) == 2),
            capped=int(stop == "trf_0"),
            qualified=int(success),
            capped_qualified=int(success and stop == "trf_0"),
            full_calls=whole["calls"],
            unstable_calls=sum(v["unstable"] for v in work.values()),
            nonzero_landmark=int(success and result["landmark"] != 0),
            qualified_on_second=int(success and bool(num["trials"][0]["issues"])),
            mesh_failure=int(
                any("mesh discrepancy" in v["issues"] for v in num["trials"])
            ),
        )
        totals["termination_" + stop] += 1
        option = row["option"]
        if "model" in option and option.get("initial") is None:
            u = p.digest(option["model"])
            if success and selected == realized(option | {"result": result}):
                matched.add(u)
                selected_stops.append(stop)
            prev = pairs[u].setdefault(option["start"], result)
            if prev != result:
                raise ValueError("Inconsistent same-equation cold start")
    if selected_stops:
        totals["selected_matched"] = 1
        totals["selected_only_capped"] = int(set(selected_stops) == {"trf_0"})
    for identity, starts in pairs.items():
        if starts.keys() != {0, 1}:
            continue
        totals["paired"] += 1
        if any(v["issues"] for v in starts.values()):
            both = all(v["issues"] for v in starts.values())
            totals["neither" if both else "one_qualified"] += 1
            totals["selected_without_partner"] += int(identity in matched)
            continue
        losses = sorted(v["loss"] for v in starts.values())
        if not all(math.isfinite(v) and v >= 0 for v in losses):
            raise ValueError("Invalid two-start losses")
        totals["paired_qualified"] += 1
        if losses[1] - losses[0] > max(1e-4, 0.05 * losses[0]):
            totals["wide_pair"] += 1
            totals["selected_wide"] += int(identity in matched)
    return dict(totals)
