"""Translate assessment copies for display while preserving numerical receipts."""

from __future__ import annotations

import re

from autoformalism.research.formal_task import Task
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash

from . import forecast, neutral, positions

# Never substitute trajectory identifiers, even if they look like variable names.
_IDENTIFIERS = {
    "off",
    "on",
    "base",
    "donor",
    "trajectory_id",
    "support_ids",
    "varying_ids",
    "rare_ids",
    "trajectory",
    "event",
    "id",
}
_WORD = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]*")


def _names(value, labels: dict[str, str], *, expressions: bool = False):
    """Translate structured numerical annotations or single mathematical tokens."""
    if isinstance(value, dict):
        changed = {
            labels.get(key, key): (
                raw
                if key in _IDENTIFIERS
                else _names(raw, labels, expressions=expressions)
            )
            for key, raw in value.items()
        }
        if len(changed) != len(value):
            raise ValueError("Ambiguous label in display")
        return changed
    if isinstance(value, list):
        return [_names(t, labels, expressions=expressions) for t in value]
    if isinstance(value, str):
        if expressions:
            return _WORD.sub(lambda match: labels.get(match[0], match[0]), value)
        return labels.get(value, value)
    return value


def _stats(arm: dict, labels: dict[str, str], targets: list[str]) -> dict:
    """Feature records use the index within a sorted list of *output names*."""
    new = sorted(labels[k] for k in targets)
    indices = {i: new.index(labels[k]) for i, k in enumerate(targets)}
    return arm | {
        "per_target": _names(arm["per_target"], labels),
        "events": {k: _names(record, labels) for k, record in arm["events"].items()},
        "shapes": [
            item | {"output": indices[item["output"]]} for item in arm["shapes"]
        ],
        "landmarks": _names(arm["landmarks"], labels),
        "contrasts": _names(arm["contrasts"], labels),
    }


def present(row: dict, original: dict) -> dict:
    """Restore public identifiers for presentation, including equation legends."""
    if "public_names" not in row["details"]:
        if original != row["details"]:
            raise ValueError("Different public task")
        return row
    labels = row["details"]["public_names"]
    internal = Task.model_validate(row["formal"])
    task, _ = neutral.substitute(internal, [], labels)
    if (
        content_hash(task.model_dump()) != original["semantics"]
        or row["details"]["original_public"] != original["public"]
        or positions.number(task, [])[0] != internal
    ):
        raise ValueError("Different public task")
    return row | {
        "details": original,
        "formal": task.model_dump(),
        **{
            key: _names(row[key], labels)
            for key in (
                "graph",
                "scales",
                "domains",
                "measured_starts",
                "review",
                "probes",
            )
        },
        **{
            key: _names(row[key], labels, expressions=True)
            for key in ("equations", "initial_model")
        },
        "curves": {
            key: [{labels[k]: y for k, y in event.items()} for event in forecasted]
            for key, forecasted in row["curves"].items()
        },
        "stats": {
            key: _stats(arm, labels, sorted(row["scales"]))
            for key, arm in row["stats"].items()
        },
    }


def recheck(row: dict, public: dict, rows: list[dict]) -> tuple[dict, list]:
    """Verify the public forecast interface against every fitted schedule."""
    task = Task.model_validate(public["formal"])
    mapped, values, names = positions.number(task, rows)
    numerical = positions.encode(mapped, values, row["details"]["duplicate_index"])
    schedules = forecast.requests(task, [inputs(r) for r in rows])
    if (
        names != row["details"]["public_names"]
        or content_hash(list(numerical)) != row["public"]
        or content_hash(values) != row["details"]["training"]
        or schedules != [inputs(r) for r in values]
    ):
        raise ValueError("Public schedules disagree with the model")
    binding = forecast.binding(task, row["public"], row["selection"])
    return binding, schedules


def probes(command: dict, internal: dict) -> dict:
    """Display only. Keep the sealed command file separate in the package."""
    return {
        "uses": command["uses"],
        "items": {
            k: _names(result, internal[k]["details"].get("public_names", {}))
            for k, result in command["items"].items()
        },
    }
