"""Optional physical evidence after discovery. Cannot write to a fitted model."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.verification_feedback import revise

from . import (
    calibrate,
    channels,
    comparisons,
    explain,
    forecast,
    inputs,
    monotone,
    sensor_checks,
)


def sources() -> dict:
    return explain.source() | {
        Path(f).name: ids.sha(Path(f))
        for f in (
            __file__,
            calibrate.__file__,
            channels.__file__,
            monotone.__file__,
            sensor_checks.__file__,
        )
    }


def audit(t, report: dict, panel: channels.Panel, reverse: bool = False) -> dict:
    """Measure compatibility of pre-existing coordinates. Never feed scores back."""
    base = sensor_checks.references(panel)
    for name, y in panel.observations.items():
        base[name]["clock"] = comparisons.clock(panel.events, y, t.rows)
    curves = {
        k: monotone.Response.build(v, panel.events.lengths)
        for k, v in panel.observations.items()
    }
    models = report["models"]
    return {
        "events": [r["trajectory_id"] for r in t.rows],
        "groups": list(panel.events.groups),
        "lengths": list(panel.events.lengths),
        "references": base,
        "observations": {k: y.tolist() for k, y in panel.observations.items()},
        "mapping": report["mapping"],
        "models": {
            k: sensor_checks.evaluate(t, models[k], panel, curves)
            for k in sorted(models, reverse=reverse)
        },
    }


def run(
    packet: Path,
    request: Path,
    root: Path,
    pin: str,
    extra_packet: Path,
    extra_reading: dict,
    dest: Path,
    *,
    verify: bool = False,
) -> str:
    """Require a sealed model and interpretation before opening any new signal."""
    if (
        dest.is_symlink()
        or any(
            dest.resolve().is_relative_to(p.resolve())
            for p in (root, packet, extra_packet)
        )
        or root.is_symlink()
        or (dest / "sensors.json").is_symlink()
    ):
        raise ValueError("Use a separate sensor directory")
    if verify and not (dest / "sensors.json").is_file():
        raise ValueError("No completed sensor audit")
    stamp = sources()
    selection = explain.run(packet, request, root, pin, verify=True)
    report = ids.read(root / "interpretation.json", selection)
    t, record = forecast.model(packet, root, pin)
    if report["selection"] != pin or not isinstance(extra_reading, dict):
        raise ValueError("Need a committed interpretation and a cited sensor reading")
    panel = channels.load(t, report["reading"], extra_packet, extra_reading)
    with _lock(dest):
        analysis = audit(t, report, panel, reverse=verify)
        if (
            record["inputs"] != inputs.fingerprint(packet, request)
            or inputs.files(extra_packet) != panel.identity["files"]
            or stamp != sources()
        ):
            raise ValueError("Changed evidence during sensor audit")
        return revise.record(
            dest,
            "sensors",
            {
                "selection": pin,
                "interpretation": selection,
                "method": stamp,
                "packet": extra_packet.name,
                "panel": panel.identity,
                **analysis,
            },
            verify,
        )


def command(args) -> dict:
    """The extra role table is a cited reading, never a pool of new models."""
    if (
        args.reading.is_symlink()
        or not args.reading.is_file()
        or args.reading.stat().st_size > 2_000_000
    ):
        raise ValueError("Expected a regular sensor reading")
    tag = run(
        args.packet,
        args.request,
        args.root,
        args.pin,
        args.extra_packet,
        read_json(args.reading),
        args.dest,
        verify=args.verify,
    )
    return {"sensors": tag}
