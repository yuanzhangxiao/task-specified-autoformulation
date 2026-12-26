"""Standalone checked parent, training-only alignment and schedule-only prediction."""

from __future__ import annotations

from pathlib import Path

from autoformalism.research.formal_task import Task, decode
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.formal_tasks import forecast, neutral
from scripts.graph_release import release
from scripts.phase_c_run import portable
from scripts.protected_rehearsal import predict as protected

from . import routes

FORMAT = "ordered-route-replay-1"


def identity() -> dict:
    """Pin the consumer independently of orchestration and experimental scripts."""
    return {
        p.name: ids.sha(p)
        for p in (
            Path(__file__).with_name("__init__.py"),
            Path(__file__),
            Path(routes.__file__),
        )
    }


def _read(folder: Path, expected: str) -> tuple[dict, Task]:
    """Accept only an externally pinned standalone package and its exact order."""
    found = [
        name for name in ("parent", "reference") if (folder / f"{name}.json").exists()
    ]
    if len(found) != 1:
        raise ValueError("Specify exactly one parent or reference package")
    name = found[0]
    data = ids.read(folder / f"{name}.json", expected)
    if (
        data["version"] != FORMAT
        or data["api"] != identity()
        or data["stage"] != name
        or data["kind"] not in {"equation", "numerical_only"}
        or not data["order"]
        or any(not n.isidentifier() for n in data["order"])
    ):
        raise ValueError("Wrong replay package or implementation")
    binding = data["binding"]
    task = forecast.validate(binding, binding[ids.DIGEST])
    if (
        binding["names"] != data["names"]
        or binding["public"] != data["public"]
        or binding["selection"] != data["selection"]
    ):
        raise ValueError("Mismatched channel binding")
    material = {"selection.json", *("base/" + n for n in portable._names(data))}
    if data["files"].keys() != material or any(
        ids.sha(folder / f) != digest for f, digest in data["files"].items()
    ):
        raise ValueError("Changed or missing exported route")
    return data, task


def load_parent(folder: Path, expected: str) -> dict:
    """First numerical record plus actual routed curves. Gate edits on kind."""
    data, _ = _read(folder, expected)
    if data["stage"] != "parent":
        raise ValueError("Need the pre-revision parent")
    base = folder / "base"
    item = ids.read(base / "recommendation.json", data["decision"])
    first = data["order"][0]
    rec = ids.read(base / "models" / f"{first}.json", item["models"][first])
    if (
        data["record"] != rec
        or data["order"] != item["order"]
        or data["public"] != item["public"]
        or content_hash(data["proof"]) != item["constraints"]
        or (data["kind"] == "equation")
        != (routes.adapter(rec) and all(not r["fallback"] for r in data["events"]))
    ):
        raise ValueError("Parent provenance or single-equation eligibility changed")
    return data


def _curves(task: Task, names: dict, curves: list[dict]) -> list[dict]:
    names_by_public = {v: k for k, v in names.items()}
    targets = task.names("targets")
    return [{t: curve[names_by_public[t]] for t in targets} for curve in curves]


def training(folder: Path, expected: str, packet: Path) -> dict:
    """Restore public names in declaration order, without changing units or values.

    packet must be the *fitting* directory containing the numbered prompt and
    train.json. No other labels or files are loaded. Event metadata retains
    numerical IDs and hashes of the original decision for independent audit.
    """
    data, task = _read(folder, expected)
    text, rows = release.packet(packet)
    if content_hash([text, rows]) != data["public"]:
        raise ValueError("Not this model's training packet")
    formal, public_rows = neutral.substitute(decode(text, rows), rows, data["names"])
    if formal != task or content_hash(public_rows) != data["training"]:
        raise ValueError("Public training representation changed")
    for row, record, curve in zip(rows, data["events"], data["predicted"], strict=True):
        if (
            record["trajectory_id"] != row["trajectory_id"]
            or record["design"] != content_hash(inputs(row))
            or record["curve"] != content_hash(curve)
        ):
            raise ValueError("Misaligned training predictions")
    targets = task.names("targets")
    for row in public_rows:
        row["targets"] = {t: row["targets"][t] for t in targets}
    return {
        "names": data["names"],
        "targets": targets,
        "rows": public_rows,
        "predicted": _curves(task, data["names"], data["predicted"]),
        "events": data["events"],
    }


def _predict(folder: Path, data: dict, requests: list[dict]) -> list[dict]:
    if not isinstance(requests, list) or not requests:
        raise ValueError("Need a nonempty list of input schedules")
    bundle = protected.load(folder, data["selection"])
    saved, item, _, _ = bundle
    if (
        saved["base"] != data["decision"]
        or item["order"] != data["order"]
        or item["public"] != data["public"]
        or (data["stage"] == "parent" and saved["primary"] is not None)
    ):
        raise ValueError("Different ordered prediction rule")
    return [
        routes.revised(bundle, q, allowed=data["kind"] == "equation") for q in requests
    ]


def predict(folder: Path, expected: str, requests: list[dict]) -> list[dict]:
    """Issue singleton forecasts in compiled coordinates, with numerical provenance."""
    data, _ = _read(folder, expected)
    return _predict(folder, data, requests)


def predict_public(folder: Path, expected: str, requests: list[dict]) -> list[dict]:
    """Translate public schedules and curves. Diagnostic flags use numerical IDs."""
    data, task = _read(folder, expected)
    encoded = forecast.requests(task, requests)
    out = _predict(folder, data, encoded)
    curves = _curves(task, data["names"], [x["predicted"] for x in out])
    return [
        r | {"numerical_design": r["design"], "design": content_hash(q), "predicted": y}
        for r, q, y in zip(out, requests, curves, strict=True)
    ]
