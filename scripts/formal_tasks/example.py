"""Independent synthetic input for exercising a new formal task.

The generator writes a public document, its interpretation and four trajectories
into a separate folder. The training pipeline never imports this generator.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

import numpy as np

from scripts.cross_response.order_control import _write

TEXT = (
    "Input u drives the measured voltage y through a dynamical response.\n"
    "Use a common preparation and known linearly interpolated input."
)


def _reading() -> dict:
    fields = ("inventory", "initialization", "signals", "requirements")
    return {
        "version": 1,
        "policy": {
            "interpolation": "piecewise_linear",
            "target_access": "initial_only",
            "supplied_histories": "inputs_and_auxiliaries",
            "parameters": "shared",
            "observation_error": "unspecified",
        },
        "readings": [
            {
                "sources": [sha256(TEXT.encode()).hexdigest()],
                "citations": {k: [1, 2] for k in fields},
                "review": "Input memory and a common hidden initial state.",
                "initialization": "common_hidden_preparation",
                "channels": [
                    {"name": "y", "unit": "", "role": "targets"},
                    {
                        "name": "u",
                        "unit": "",
                        "role": "external_inputs",
                        "use": "required",
                    },
                ],
                "mechanisms": [{"source": "u", "target": "y", "kind": "memory"}],
            }
        ],
    }


def _event(i: int) -> dict:
    times = np.linspace(0.0, 8.0, 41)
    drive = np.maximum(0.0, 1 - abs(times - 2.0) / 1.4) * i
    values = [2.0]
    z = 0.0
    # The toy simulator is deliberately separate from the fitter's integrator.
    for x, v in pairwise(drive):
        a = values[-1]
        for j in range(100):
            a += 0.002 * (z - (a - 2.0) * 0.7)
            z += 0.002 * (x + (v - x) * j / 100 - z) * 1.4
        values.append(float(a))
    return {
        "trajectory_id": f"train_{i:03d}",
        "time": times.tolist(),
        "inputs": {"u": drive.tolist()},
        "targets": {"y": values},
        "auxiliaries": {},
        "covariates": {},
    }


def write(out: Path) -> None:
    """Refuse to change existing schedules or the supplied interpretation."""
    if out.is_symlink():
        raise ValueError("Use a separate directory")
    folder = out / "inputs"
    folder.mkdir(exist_ok=True, parents=True)
    catalog = out / "example.json"
    if (
        folder.is_symlink()
        or catalog.is_symlink()
        or any(v.name != "voltage" for v in folder.iterdir())
    ):
        raise ValueError("Unexpected example layout")
    value = json.dumps(_reading(), sort_keys=True, indent=2) + "\n"
    if catalog.exists():
        if catalog.read_text() != value:
            raise ValueError("Changed sample catalog")
    else:
        with catalog.open("x") as f:
            f.write(value)
    _write(folder / "voltage", TEXT, [_event(i) for i in range(4)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    write(parser.parse_args().out)
