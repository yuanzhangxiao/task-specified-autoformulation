"""The nine expansion packets in the shape the external baselines already read.

A packet holds 16 training events and nothing else. Methods that choose among models
by held-out error need runs for that choice, so four of the 16 events are set apart.
They are the same four for every such method and were chosen from the public schedules
alone (``configs/expansion_baseline_inputs_v1.json``): one event of each kind whose
command levels all lie inside the range of the other twelve. The undisturbed run and
every run with a shifted start stay in the fitting set.

``stage`` writes every packet twice, as two cells of a small release:

* ``<packet>_split``: 12 fitting events in ``train.json``, the others in ``val.json``;
* ``<packet>_all``: all 16 events in ``train.json``, for a method that has no use for
  held-out runs. Its ``val.json`` repeats the four; it chooses nothing.

Nothing is transformed: every event keeps its identifier and every number. The packets
are identified by the digests of their files, and the release by its receipt. No
validation or private event of the benchmark is read here.
"""

from __future__ import annotations

import hashlib
from functools import cache
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.fitting.public_fitting import content_sha256

PROTOCOL = "expansion-baseline-inputs-1"
REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / "configs" / "expansion_baseline_inputs_v1.json"
PACKET_FILES = ("observation.json", "proposer_prompt.txt", "task.json", "train.json")
CELL_FILES = ("specification.json", "proposer_prompt.txt", "train.json", "val.json")
VIEWS = ("split", "all")
ROLES = ("targets", "auxiliaries", "external_inputs", "fixed_covariates")
EVENTS, SELECTION = 16, 4


class Packet(BaseModel):
    """One packet: the digests of its files and the events kept for selection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    system: str = Field(min_length=1)
    files: dict[str, str]
    selection: tuple[str, ...] = Field(min_length=SELECTION, max_length=SELECTION)

    @model_validator(mode="after")
    def four_files_and_four_events(self) -> Packet:
        if set(self.files) != set(PACKET_FILES):
            raise ValueError(f"a packet records exactly {PACKET_FILES}")
        if len(set(self.selection)) != SELECTION:
            raise ValueError("the selection events must be different")
        return self


class Inputs(BaseModel):
    """The registered packets and the rule that chose their selection events."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["expansion-baseline-inputs-1"]
    purpose: str = Field(min_length=1)
    benchmark_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    selection_rule: str = Field(min_length=1)
    packets: dict[str, Packet] = Field(min_length=1)


def load_inputs(path: Path | None = None) -> Inputs:
    """The registered inputs, by default the committed ones."""
    path = CONFIG if path is None else path
    return Inputs.model_validate_json(path.read_text(encoding="utf-8"))


@cache
def cells() -> frozenset[str]:
    """Every cell name a plan may use."""
    return frozenset(f"{p}_{view}" for p in load_inputs().packets for view in VIEWS)


def packet_of(cell: str) -> str:
    """The packet of a cell."""
    packet, _, view = cell.rpartition("_")
    if view not in VIEWS or not packet:
        raise ValueError(f"{cell} is not a cell of an expansion packet")
    return packet


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _split(name: str, rows: list[dict]) -> dict:
    return {"name": name, "fingerprint": content_sha256(rows), "rows": rows}


def outside(rows: list[dict], chosen: list[dict]) -> list[str]:
    """Inputs on which a chosen event leaves the range of the remaining events."""
    found = []
    for name in rows[0]["external_inputs"]:
        fitted = np.concatenate([r["external_inputs"][name] for r in rows])
        for event in chosen:
            values = np.asarray(event["external_inputs"][name])
            if values.min() < fitted.min() or values.max() > fitted.max():
                found.append(f"{event['trajectory_id']}: {name}")
    return found


def _read_packet(folder: Path, packet: Packet) -> tuple[dict, str, list[dict]]:
    """Channels by role, prompt and events of a packet that is the registered one."""
    for name, digest in packet.files.items():
        if _sha256(folder / name) != digest:
            raise ValueError(f"{folder.name}/{name} is not the registered file")
    task, train = read_seal(folder / "task.json"), read_seal(folder / "train.json")
    roles = {
        role: [c["name"] for c in task["channels"] if c["role"] == role]
        for role in ROLES
    }
    rows = train["rows"]
    if len(rows) != EVENTS or train["name"] != "train":
        raise ValueError(f"{folder.name} does not hold {EVENTS} training events")
    if content_sha256(rows) != train["fingerprint"]:
        raise ValueError(f"{folder.name}: the events do not match their fingerprint")
    for row in rows:
        if any(set(row[role]) != set(names) for role, names in roles.items()):
            raise ValueError(f"{folder.name}: an event has other channels")
    prompt = (folder / "proposer_prompt.txt").read_text(encoding="utf-8")
    if not prompt.endswith("\n"):
        raise ValueError(f"{folder.name}: the prompt does not end with a new line")
    return roles, prompt, rows


def stage(packets: Path, output: Path, config: Path | None = None) -> dict:
    """Write both cells of every packet and the receipt; a repeat only verifies."""
    registered, files = load_inputs(config), {}
    for name, packet in registered.packets.items():
        roles, prompt, rows = _read_packet(packets / name, packet)
        chosen = [r for r in rows if r["trajectory_id"] in packet.selection]
        fitted = [r for r in rows if r["trajectory_id"] not in packet.selection]
        if len(chosen) != SELECTION:
            raise ValueError(f"{name} does not hold every selection event")
        if left := outside(fitted, chosen):
            raise ValueError(f"{name}: outside the fitted range: {', '.join(left)}")
        for view, training in (("split", fitted), ("all", rows)):
            cell = f"{name}_{view}"
            folder = output / "public" / cell
            specification = {
                "protocol": PROTOCOL,
                "benchmark_id": cell,
                "packet": name,
                "view": view,
                **roles,
                "public_prompt": prompt.removesuffix("\n"),
                "test_released": False,
            }
            seal(folder / "specification.json", specification)
            seal(folder / "train.json", _split("train", training))
            seal(folder / "val.json", _split("val", chosen))
            target = folder / "proposer_prompt.txt"
            if target.exists() and target.read_text(encoding="utf-8") != prompt:
                raise ValueError(f"{target} exists and differs")
            target.write_text(prompt, encoding="utf-8")
            for filename in CELL_FILES:
                files[f"public/{cell}/{filename}"] = _sha256(folder / filename)
    seal(
        output / "summary.json",
        {
            "protocol": PROTOCOL,
            "benchmark_commit": registered.benchmark_commit,
            "packets": {k: dict(p.files) for k, p in registered.packets.items()},
            "test_generated": False,
            "files": files,
        },
    )
    return {"receipt": _sha256(output / "summary.json"), "cells": len(files) // 4}


def check_receipt(summary: dict) -> None:
    """A receipt that ``stage`` wrote for the registered packets."""
    registered = load_inputs()
    recorded = {name: dict(p.files) for name, p in registered.packets.items()}
    if (
        summary.get("protocol") != PROTOCOL
        or summary.get("test_generated") is not False
        or summary.get("benchmark_commit") != registered.benchmark_commit
        or summary.get("packets") != recorded
    ):
        raise ValueError("not the staged inputs of the registered expansion packets")
