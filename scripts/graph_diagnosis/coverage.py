"""Score missing input histories in the public training set, without future outputs."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import contract
from scripts.graph_release import locks, release
from scripts.orion_feedback import data

from . import panel, radius


def _run(known: list[data.Event], requested: dict[str, data.Event], delta: float):
    bank = radius.Coverage(known, delta)
    return {
        "observed_points": bank.tree.n,
        "duration": bank.duration,
        "center": bank.origin,
        "scale": bank.scale,
        "training_radius": bank.radius,
        "effects": {k: bank.evaluate(v) for k, v in requested.items()},
    }


def assess(packet: Path, root: Path, delta: float, external: list[dict] | None = None):
    if packet.resolve().is_relative_to(root.resolve()) or root.resolve().is_relative_to(
        packet.resolve()
    ):
        raise ValueError("Separate public and result directories")
    text, rows = release.packet(packet)
    parsed = contract.read(text, rows)
    if len(parsed["drivers"]) != 1 or not parsed.get("target"):
        raise ValueError("Requires one input and one output")

    def clean(req):
        e = data.event(req, parsed["drivers"][0], parsed["target"], training=False)
        return data.Event(e.t, e.u, e.y[:0])

    traces = {e["trajectory_id"]: clean(inputs(e)) for e in rows}
    if external is None:
        plan = panel.design(rows, singles=True)
        plan.pop("full")
        if not plan:
            raise ValueError("No internal assignment")
        requests = traces
    else:
        if not isinstance(external, list) or not external:
            raise ValueError("Supply a list of requests")
        plan = {"external": []}
        requests = {f"request-{i}": clean(e) for i, e in enumerate(external)}
    code = {
        "input": panel.identity(),
        "coverage": content_hash(Path(__file__).read_text()),
        "radius": content_hash(Path(radius.__file__).read_text()),
    }
    config = {
        "packet": content_hash([text, rows]),
        "delta": delta,
        "external": content_hash(external),
        "levels": list(radius.LEVELS),
        "rate": radius.support.RESPONSE_RATE,
        "groups": plan,
    }
    with _lock(root):
        key = locks.pin(root, config, code)
        results = {}
        for name, omitted in plan.items():
            keep = [v for k, v in traces.items() if k not in omitted]
            probe = {k: requests[k] for k in (omitted or requests)}
            results[name] = locks.stage(
                root, name, key, partial(_run, keep, probe, delta)
            )
        return sealed_write(root / "radius.json", {"plan": key, "results": results})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--external", type=Path)
    p.add_argument("--delta", type=float, default=1 / 8192)
    a = p.parse_args()
    out = assess(
        a.packet, a.root, a.delta, release.read_json(a.external) if a.external else None
    )
    print(out["artifact_sha256"])


if __name__ == "__main__":
    main()
