"""Registered designs only. No outcomes are generated in this module."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.benchmarks.phase_b_public import phase_b_public_spec
from autoformalism.benchmarks.phase_c_protocols import phase_c_protocols
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json

PLAN = ids.PROJECT / "configs/phase_c_heldout_design_v1.json"
DESIGN = "bbe5c8955521ecd78cca55ef1f0eaebaf40baefffebebc16a06dbaa9a8c3b642"
BASINS = ("coupled", "independent")


def design() -> dict:
    """Require the entire prior registration, including unrounded generator inputs."""
    if ids.sha(PLAN) != DESIGN:
        raise ValueError("Test design differs from the registered roster")
    return read_json(PLAN)


def protocols(spec: dict) -> dict:
    """Preserve source order in each pass over the reserved protocols."""
    selected = {}
    for label, expected in spec["reserved"].items():
        options = (
            phase_c_protocols("dalla_man", task=label)
            if label in {"T1", "T2"}
            else phase_c_protocols(label)
        )
        rows = [p for p in options if p.split == "test"]
        if (
            len(rows) != spec["events_per_variant"]
            or content_hash([p.model_dump(mode="json") for p in rows]) != expected
        ):
            raise ValueError(f"Changed reference schedules for {label}")
        for condition in (
            ("canonical", "perturbed") if label in {"T1", "T2"} else ("canonical",)
        ):
            selected[label, condition] = rows
    return selected


def projections(label: str, condition: str, source: Path):
    """Follow the original publication code's channel and presentation bindings."""
    glucose = label in ("T1", "T2")
    family = "dalla_man" if glucose else label
    variants = (
        ("functional", "opaque")
        if family == "alien_device"
        else ("named", "obfuscated")
    )
    for tier in ("easy", "hard"):
        for variant in variants:
            spec = phase_b_public_spec(
                family,
                tier,
                variant,
                task=label if glucose else None,
                dynamics=condition,
                input_contract="continuous-rates-1",
                data_root=source,
            )
            name = spec.benchmark_id.replace("phase_b_", "phase_c_", 1)
            if not glucose:
                name = name.replace("_rates_v1", "_reset_v1")
            yield name, spec


def storms(settings: dict) -> list[dict]:
    """Sample the two registered triangular storm designs and their controls."""
    dt = settings["interval"]
    time = np.arange(0, settings["duration"] + 1, dt, dtype=float)
    result = []
    for block in settings["blocks"]:
        for kind in block["runs"]:
            if kind not in {"up", "down", "both", "neither"}:
                raise ValueError("Unexpected storm")
            item = {
                "initial_up": block["initial_up"],
                "initial_down": block["initial_down"],
                "time": time,
            }
            for driver in ("up", "down"):
                values = np.zeros_like(time)
                if kind in (driver, "both"):
                    for center, width, peak in block[driver]:
                        if not 0 < width <= min(center, time[-1] - center) or peak <= 0:
                            raise ValueError("Bad pulse")
                        values += peak * np.maximum(1 - abs(time - center) / width, 0)
                item["inflow_" + driver] = values
            result.append(item)
    return result


def basin_name(case: str, level: int) -> str:
    return f"phase_c_detention_{case}_noise{level}_v1"


def neutral(index: int) -> str:
    return f"test_{index:03d}"
