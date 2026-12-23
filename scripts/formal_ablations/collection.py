"""Assemble read-only review data from the scored cohort and verified models."""

from __future__ import annotations

import argparse
import itertools
import math
from collections.abc import Callable
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.validation_review.study import _groups

from . import audit, design, evaluate, paired, reconstruction, retention, study

ROOT = design.OUTPUT / "analysis"
KEY = ids.DIGEST


class Series:
    """Store identical histories once. Never round or truncate a forecast."""

    def __init__(self) -> None:
        self.rows: list[list[float]] = []
        self._index: dict[tuple, int] = {}

    def add(self, x: list[float]) -> int:
        if len(x) < 2 or not all(map(math.isfinite, x)):
            raise ValueError("Expected a complete finite trajectory")
        index = self._index.setdefault(tuple(x), len(self.rows))
        if index == len(self.rows):
            self.rows.append(x)
        return index


def _batch(inputs: list, answers: list, add: Callable, targets: list) -> list:
    events = []
    for raw, true in zip(inputs, answers, strict=True):
        time = raw["schedule"]["time"]
        y = true["targets"]
        if (
            raw["slot"] != true["slot"]
            or set(targets) != y.keys()
            or any(len(v) != len(time) for v in y.values())
            or any(a >= b for a, b in itertools.pairwise(time))
        ):
            raise ValueError("Unmatched observation or clock")
        events.append(
            {
                "id": true["event"],
                "time": add(time),
                "length": len(time),
                "observed": {k: add(v) for k, v in y.items()},
                "forecasts": {},
                "criteria": {},
            }
        )
    if not events or len({x["id"] for x in events}) != len(events):
        raise ValueError("Missing or duplicated event")
    return events


def _append(batch: list, arm: str, report: dict, detail: dict, add: Callable) -> None:
    """Keep diagnostics matched by physical target even across alternate names."""
    groups = _groups(report["diagnostics"])
    for i, (event, row, saved) in enumerate(
        zip(batch, report["events"], detail["events"], strict=True)
    ):
        y = row["predicted"]
        if (
            event["id"] != row["event"]
            or saved["id"] != row["event"]
            or saved["loss"] != row["per_target"]
            or event["observed"].keys() != y.keys()
            or any(len(v) != event["length"] for v in y.values())
            or arm in event["forecasts"]
        ):
            raise ValueError("Different trajectory record")
        event["forecasts"][arm] = {k: add(v) for k, v in y.items()}
        event["criteria"][arm] = {k: groups[i, k] for k in y}


def _collect_split(
    split: str, stats: dict, series: Series, cases: dict, certs: tuple
) -> dict:
    inputs = evaluate.original(split, "request")["batch"]
    truth = evaluate.original(split, "outcomes")["answers"]
    decisions = {}
    for arm in paired.ARMS:
        method, _, _, score, reports, receipt = audit.load(arm, split, certs)
        if split == "train" and arm == "frozen":
            decisions = retention.summarize(certs[0], reports)
        data = stats[split]["arms"][arm]
        if (
            receipt[KEY] != stats["checks"][arm][split]["original"]
            or score["mean"] != data["overall"]["mean"]
            or reports.keys() != data["tasks"].keys()
        ):
            raise ValueError("Unaudited scores")
        for name, result in reports.items():
            bind = method["tasks"][name]["binding"]
            tag = bind["public"]
            targets = result["diagnostics"]["targets"]
            units = {k["name"]: k["unit"] for k in bind["formal"]["channels"]}
            meta = {
                "panel": result["panel"],
                "tag": tag,
                "targets": targets,
                "units": {k: units[k] for k in targets},
            }
            case = cases.setdefault(name, meta.copy())
            if any(case[k] != v for k, v in meta.items()):
                raise ValueError("Public labels changed between comparisons")
            if split not in case:
                batch = _batch(inputs[tag], truth[tag], series.add, targets)
                case[split] = {"events": batch, "contrasts": {}, "landmarks": {}}
            item = case[split]
            _append(item["events"], arm, result, data["tasks"][name], series.add)
            item["contrasts"][arm] = result["diagnostics"]["contrasts"]["pairs"]
            item["landmarks"][arm] = [
                v for v in result["diagnostics"]["landmarks"] if v["observed_pair"]
            ]
    return decisions


def collect(study_id: str) -> dict:
    stats = ids.read(study.ROOT / "verified.json", study_id)
    if (
        stats["sources"]
        != design.sources("audit", "reconstruction", "workload", "paired", "study")
        or stats["conditions"] != paired.ARMS
    ):
        raise ValueError("Analysis source changed")
    certs = audit.certificates(stats["scored"])
    if [c[KEY] for c in certs] != [stats[k] for k in ("training", "issued", "scored")]:
        raise ValueError("Different cohort")
    _, models = reconstruction.read(
        stats["equations"], stats["training"], stats["issued"]
    )
    cases: dict = {}
    series = Series()
    traces = _collect_split("train", stats, series, cases, certs)
    _collect_split("val", stats, series, cases, certs)
    for arm in paired.ARMS:
        for name, case in cases.items():
            ref = stats["models"][arm][name]
            model = models[ref["token"]]
            if (
                model["model"] != ref["model"]
                or model["training_count"] != len(case["train"]["events"])
                or len(model["equations"]["initial"])
                != sum(len(case[k]["events"]) for k in ("train", "val"))
            ):
                raise ValueError("Wrong fitted model or initial conditions")
    return {
        "analysis": stats,
        "cases": cases,
        "series": series.rows,
        "equations": models,
        "traces": traces,
        "tracer": ids.sha(Path(retention.__file__)),
        "order": list(paired.ARMS),
        "contrasts": [f"{a}__{b}" for a, b, _ in paired.CONTRASTS],
        "builder": ids.sha(Path(__file__)),
    }


def read(receipt: str) -> dict:
    data = ids.read(ROOT / "collection.json", receipt)
    if data["builder"] != ids.sha(Path(__file__)) or data["tracer"] != ids.sha(
        Path(retention.__file__)
    ):
        raise ValueError("Review bundle uses a different assembly")
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", required=True)
    args = cli.parse_args()
    doc = ids.write(ROOT / "collection.json", collect(args.study))
    print(doc[KEY], len(doc["cases"]), len(doc["series"]), len(doc["equations"]))
