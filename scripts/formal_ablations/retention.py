"""Locate the first promotion affected by feature protection, using saved trials."""

from __future__ import annotations

from itertools import groupby
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.protected_rehearsal import policy

from . import design, evaluate


def window(check: dict) -> tuple[float, float]:
    """Convert a frozen absolute or ratio test to physical endpoints."""
    observed = check["observed"]
    if "tolerance" in check:
        return observed - check["tolerance"], observed + check["tolerance"]
    if observed <= 0:
        raise ValueError("Non-positive swing")
    return 0.5 * observed, 2 * observed


def _flags(choice: dict, winner: dict, events: list, targets: list) -> list:
    def tests(item: dict, i: int, j: int) -> dict:
        return next(
            v["tests"]
            for v in item["review"]["report"]["shapes"]
            if v["row"] == i and v["output"] == j
        )

    result = []
    for issue in choice["blocked"]:
        kind, a, b, name = issue.split("/")
        i, j = int(a), int(b)
        test = tests(choice, i, j)[name]
        kept = tests(winner, i, j)[name]
        if kind != "feature" or test["ok"] or not kept["ok"]:
            raise ValueError("Wrong reason for a different promotion")
        lo, hi = window(test)
        result.append(
            {
                "event": events[i]["event"],
                "target": targets[j],
                "criterion": name,
                "observed": test["observed"],
                "minimum": lo,
                "maximum": hi,
                "interval": test.get("interval"),
                "retained": kept["predicted"],
                "alternative": test["predicted"],
            }
        )
    return result


def _trials(folder: Path, tag: str, row: dict, other: Path, compare: dict) -> list:
    """Confirm equivalent proposals up to the first intervention."""

    def record(root: Path, x: dict) -> dict:
        return ids.read(root / (tag + ".json"), x["receipts"][tag])["value"]

    same = record(folder, row)
    if same != record(other, compare):
        raise ValueError("Different trials before the first feature veto")
    return same["admitted"]


def trace(root: Path, baseline: dict, other: Path, control: dict, report: dict) -> dict:
    """Trace only the common prefix. Later fits have different starting points."""
    if not baseline["result"]:
        return {"step": None, "reason": "no coupled model"}
    prefix = baseline["prefix"]
    refs = [prefix["stages"]["parent"]]
    for label, slots in groupby(prefix["slots"], key=lambda x: x["tag"].split("-")[0]):
        pool = []
        for s in slots:
            if not s["audits"]:
                continue
            if s["from"] != refs[-1]["id"]:
                raise ValueError("Different incumbent")
            raw = _trials(root, s["tag"], baseline, other, control)
            recorded = {a["id"]: a["added_checks"] for a in s["audits"]}
            for item in raw:
                veto = policy.guard(item["review"], refs)
                if veto != recorded[item["id"]]:
                    raise ValueError("Recorded veto does not reproduce")
                if all(k.startswith("feature/") for k in veto):
                    pool.append(item | {"blocked": veto})
        if not pool:
            continue
        best = min(pool, key=policy.error)
        protected = [v for v in pool if not v["blocked"]]
        keep = min(protected, key=policy.error) if protected else refs[-1]
        if keep["id"] != best["id"]:
            return {
                "step": label,
                "protected": keep["id"],
                "alternative": best["id"],
                "nmse_kept": policy.error(keep),
                "nmse_alternative": policy.error(best),
                "temporary": label.startswith("expand"),
                "reasons": _flags(
                    best, keep, report["events"], report["diagnostics"]["targets"]
                ),
            }
        refs.append(keep)
    return {"step": None, "reason": "no differing refit or provisional expansion"}


def summarize(training: dict, reports: dict) -> dict:
    """Audit the rule applied to the exact same group of checkpoints."""

    def tasks(arm: str) -> dict:
        return ids.read(
            evaluate.archive(arm) / "effort.json", training["arms"][arm]["effort"]
        )["tasks"]

    original, other = tasks("frozen"), tasks("unprotected")
    data = {}
    for name, report in reports.items():
        tag = other[name]["public"]
        left = design.ROOT / "run/connected/runs" / tag
        right = design.ORION / "unprotected/runs" / tag
        first = ids.read(left / "decision.json", original[name]["primary_decision"])
        second = ids.read(right / "decision.json", other[name]["decision"])
        if first["public"] != tag or second["public"] != tag:
            raise ValueError("Different construction inputs")
        data[name] = trace(left, first, right, second, report)
    return data
