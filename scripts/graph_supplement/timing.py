"""Cross-check the post-score clock diagnostic against the same issued curves."""

from __future__ import annotations

from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.graph_report.dataset import same


def load(source: Path, content: dict) -> dict:
    record = {}
    for split, label in (("event", "original"), ("command", "grouped")):
        base = source / (split + "-complete")
        audit = sealed_read(base / "bounds.json")
        plan = sealed_read(base / "plan.json")
        configuration = plan["config"]
        digest = plan["artifact_sha256"]
        if (
            audit["study"] != digest
            or audit["scope"] != "post_score_only"
            or configuration["assignment"] != split
        ):
            raise ValueError("Wrong diagnostic")
        tasks = audit["packets"]
        if (
            tasks.keys() != content["by"].keys()
            or tasks.keys() != configuration["source"].keys()
        ):
            raise ValueError("Different timing panel")
        for name, info in tasks.items():
            if configuration["source"][name][0] != content[label]:
                raise ValueError("Changed procedure")
            rows = content["by"][name]
            if info["events"].keys() != rows.keys():
                raise ValueError("Missing timing record")
            for eid, item in info["events"].items():
                event = rows[eid][split]
                if item["fold"] != event["fold"]:
                    raise ValueError("Unmatched fitting scope")
                values = item["results"]
                check(values["selected"], event["original"])
                if "candidates" in event:
                    for family in ("v3", "v4", "nested"):
                        check(values[family], event["nmse"][family])
                check(values["prior"], values["prior"]["0.05"]["original"])
        record[split] = {"packets": tasks, "receipt": audit["artifact_sha256"]}
    return record


def check(records: dict, actual: float):
    if not {"1.0", "0.05"} <= records.keys():
        raise ValueError("Missing timing window")
    best = actual
    for fraction, key in sorted((float(k), k) for k in records):
        entry = records[key]
        same(entry["original"], actual)
        lo, hi = entry["lower"], entry["upper"]
        if not (
            0 <= lo <= hi <= actual + 1e-9 and 0 <= fraction <= 1 and lo <= best + 1e-9
        ):
            raise ValueError("Inconsistent clock intervals")
        best = min(best, hi)
