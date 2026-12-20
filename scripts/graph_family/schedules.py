"""Construct new signed command schedules from public training ranges alone."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release
from scripts.orion_feedback import data
from scripts.orion_grouped import cold

SEED = 260620
SHAPES = ("pulse", "sustained", "opposite", "periodic")
COUNT = 8


def shape(h: np.ndarray, kind: str, generator: np.random.Generator) -> np.ndarray:
    """Normalized schedule on a common observed horizon."""

    def pulse(time, half):
        return np.maximum(0.0, 1.0 - np.abs(h - time) / half)

    draw = generator.uniform
    if kind == "pulse":
        return pulse(draw(0.2, 0.75), draw(0.05, 0.18))
    if kind == "sustained":
        return np.clip((h - draw(0.02, 0.35)) / draw(0.04, 0.20), 0.0, 1.0)
    if kind == "opposite":
        first, second, width = draw(0.18, 0.37), draw(0.6, 0.81), draw(0.07, 0.11)
        return pulse(first, width) - pulse(second, width)
    if kind == "periodic":
        return np.sin(2 * np.pi * h * draw(0.5, 2.5))
    raise ValueError("Unknown schedule type")


def design(rows: list[dict]) -> list[dict]:
    if not rows or len(rows[0]["inputs"]) != 1 or len(rows[0]["targets"]) != 1:
        raise ValueError("Need a single input and output")
    source = next(iter(rows[0]["inputs"]))
    target = next(iter(rows[0]["targets"]))
    events = [data.event(row, source, target, training=True) for row in rows]
    t = events[0].t
    if any(not np.array_equal(t, x.t) for x in events):
        raise ValueError("A common training clock is required")
    h = (t - t[0]) / (t[-1] - t[0])
    values = np.concatenate([x.u for x in events])
    origin = float(np.median([x.u[0] for x in events]))
    scale = np.array([values.max() - origin, origin - values.min()])
    if min(scale) <= 0:
        raise ValueError("Need both command signs")
    y0 = float(np.median([x.y[0] for x in events]))
    designs = []
    streams = np.random.SeedSequence(SEED).spawn(len(SHAPES))
    for name, stream in zip(SHAPES, streams, strict=True):
        rng = np.random.default_rng(stream)
        for i in range(COUNT):
            fraction = rng.uniform(0.30, 0.95)
            z = (-1) ** i * shape(h, name, rng)
            command = origin + fraction * z * np.where(z >= 0, scale[0], scale[1])
            requests = {
                "inputs": {source: command.tolist()},
                "time": t.tolist(),
                "initial": {target: y0},
                "auxiliaries": {},
                "covariates": {},
            }
            designs.append({"shape": name, "request": requests})
    return designs


def issue(root: Path, packet: Path) -> dict:
    cold.separate(root, [packet])
    text, rows = release.packet(packet)
    bank = design(rows)
    code = {
        m.__name__: content_hash(Path(m.__file__).read_text()) for m in (release, data)
    }
    code["schedule"] = content_hash(Path(__file__).read_text())
    with _lock(root):
        pin = locks.pin(
            root, {"public": content_hash([text, rows]), "seed": SEED}, code
        )
        return sealed_write(root / "schedules.json", {"plan": pin, "schedules": bank})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    value = issue(a.root, a.packet)
    print(len(value["schedules"]), value["artifact_sha256"])


if __name__ == "__main__":
    main()
