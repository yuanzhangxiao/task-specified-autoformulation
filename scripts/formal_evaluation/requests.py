"""Custodian boundary. The executable predictor never receives the answer key."""

from __future__ import annotations

from copy import deepcopy
from math import isfinite
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.formal_tasks import forecast
from scripts.graph_release import guard_replay, release
from scripts.orion_grouped import cold

from . import identity as ids

SPLITS = ("train", "val", "test")
FIELDS = {"inputs", "covariates", "time", "auxiliaries", "targets", "trajectory_id"}


def _check_curve(values: list, size: int) -> None:
    if (
        not isinstance(values, list)
        or len(values) != size
        or not all(type(v) in (int, float) and isfinite(v) for v in values)
    ):
        raise ValueError("Expect a complete finite trajectory")


def _key(tag: str, index: int, design: dict) -> str:
    """Two events with identical schedules still have different slots."""
    return content_hash([tag, index, design])


def schedules(method: dict, request: dict) -> dict:
    """Validate every public input before the first integration."""
    ids.exact(request, {"method", "split", "batch", ids.DIGEST})
    expected = {item["binding"]["public"] for item in method["tasks"].values()}
    if (
        request["method"] != method[ids.DIGEST]
        or request["split"] not in SPLITS
        or not isinstance(request["batch"], dict)
        or request["batch"].keys() != expected
        or len(expected) != len(method["tasks"])
        or not expected
    ):
        raise ValueError("Wrong split, method or task roster")
    converted = {}
    for item in method["tasks"].values():
        bind = item["binding"]
        task = forecast.validate(bind, bind[ids.DIGEST])
        tag = bind["public"]
        rows = request["batch"][tag]
        if not isinstance(rows, list) or not rows:
            raise ValueError("Require schedules for every task")
        for i, r in enumerate(rows):
            ids.exact(r, {"slot", "schedule"})
            if r["slot"] != _key(tag, i, r["schedule"]):
                raise ValueError("Reassigned or reordered schedule")
        designs = [r["schedule"] for r in rows]
        encoded = forecast.requests(task, designs)
        if (
            request["split"] == "train"
            and content_hash(designs) != item["training_designs"]
        ):
            raise ValueError("Incomplete or changed training schedules")
        for r in rows:
            for k, v in r["schedule"]["initial"].items():
                guard_replay.validate([v], task.domains[k])
        converted[tag] = encoded
    return converted


def _split(rows: list[dict], tag: str) -> tuple[list, list]:
    public, answers = [], []
    names = set()
    if not isinstance(rows, list) or not rows:
        raise ValueError("Empty task")
    for i, row in enumerate(rows):
        ids.exact(row, FIELDS)
        name = row["trajectory_id"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Invalid or duplicate event identity")
        names.add(name)
        if not isinstance(row["time"], list) or not isinstance(row["targets"], dict):
            raise ValueError("Bad evaluation row")
        for series in row["targets"].values():
            _check_curve(series, len(row["time"]))
        if len(row["time"]) < 2:
            raise ValueError("No forecast interval")
        design = inputs(row)
        slot = _key(tag, i, design)
        public.append({"slot": slot, "schedule": design})
        answers.append({"slot": slot, "event": name, "targets": row["targets"]})
    return public, answers


def separate(method: dict, split: str, panels: dict) -> tuple[dict, dict]:
    """A data custodian supplies one authorized split in the public event schema.

    Only the training adapter below can open files in the project data layout.
    This pure function also accepts new schedules with a different event count.
    """
    if split not in SPLITS or panels.keys() != method["tasks"].keys():
        raise ValueError("Unknown split or incomplete task roster")
    public, answers = {}, {}
    for name, item in method["tasks"].items():
        tag = item["binding"]["public"]
        # The custodian may reuse mutable observation and schedule arrays.
        # Keep a snapshot, so future changes cannot alter this commitment.
        rows = deepcopy(panels[name])
        if split == "train" and content_hash(rows) != item["training"]:
            raise ValueError("Changed training packet")
        public[tag], answers[tag] = _split(rows, tag)
    request = {"method": method[ids.DIGEST], "split": split, "batch": public}
    h = content_hash(request)
    schedules(method, request | {ids.DIGEST: h})
    return request, {"request": h, "answers": answers}


def training(method: dict, public: Path, dest: Path) -> dict:
    """Create two immutable, separately deliverable files from isolated training."""
    cold.separate(dest, [public])
    if (
        public.is_symlink()
        or {p.name for p in public.iterdir()} != method["tasks"].keys()
    ):
        raise ValueError("Wrong public roster")
    packets = {}
    for name, task in method["tasks"].items():
        path = public / name
        if (
            path.is_symlink()
            or {p.name for p in path.iterdir()} != {"proposer_prompt.txt", "train.json"}
            or ids.sha(path / "proposer_prompt.txt") != task["document"]
            or (path / "train.json").is_symlink()
        ):
            raise ValueError("Expected the registered, isolated training packet")
        _, packets[name] = release.packet(path)
    request, answers = separate(method, "train", packets)
    with _lock(dest):
        req = ids.write(dest / "public/requests.json", request)
        key = ids.write(dest / "private/outcomes.json", answers)
        return ids.write(
            dest / "commitments.json",
            {
                "method": method[ids.DIGEST],
                "request": req[ids.DIGEST],
                "outcomes": key[ids.DIGEST],
            },
        )
