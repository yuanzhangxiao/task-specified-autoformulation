"""Separate pilot-only planning inputs from an older, fully observed archive."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.verification_feedback.revise import record

from . import archive, predictive, protocol, simulation
from .geometry import norm


def question(
    design: dict, sensor: str, readings: list[float], traces: dict, n_claims: int
) -> protocol.Question:
    """This boundary accepts pilot readings only, plus the public predictions."""
    config = simulation.Experiment()
    sample = design["sampling"]
    ip = sample["pilot"]
    ix = sample["assessment"]["2"]["indices"]
    y = np.asarray(readings, float)
    if y.shape != (len(ip),) or np.ptp(y) == 0:
        raise ValueError("Expected only a variable pilot")
    scale = float(norm(y - y.mean()) / np.sqrt(len(ip)))
    rule = config.rule(n_claims, scale)

    def trace(name: str) -> protocol.Trace:
        x = np.asarray(traces[name]).reshape(sum(design["lengths"]), -1)
        return protocol.Trace(
            label=name, pilot=x[ip].tolist(), positions=x[ix].tolist()
        )

    return protocol.Question(
        forecast_sha256=design["proposed"],
        role=design["claim"]["kind"],
        sensor=sensor,
        link="unique_supported",
        positions=[str(i) for i in ix],
        pilot_ids=[str(i) for i in ip],
        pilot_readings=readings,
        proposed=trace("proposed"),
        rivals=[trace(name) for name in traces if name != "proposed"],
        tolerance=rule.tolerance,
        sd=config.sd * scale,
        repeats=config.repeats[0],
        alpha=rule.alpha,
        posterior_threshold=rule.threshold,
        target_power=config.power_goal,
        alternatives=list(config.repeats[1:]),
        outside_mass=config.outside_mass,
    )


def _packet(root: Path, key: str) -> Path:
    if not re.fullmatch("packet_[0-9a-f]{16}", key):
        raise ValueError("Unexpected case identifier")
    return root / "cases" / key


def export(
    source: Path,
    release: Path,
    dest: Path,
    plan: str,
    sensors: str,
    verify: bool = False,
) -> str:
    """Retrospective extraction. The planner receives no subsequent readings."""
    archive.disjoint(source, dest)
    archive.disjoint(release, dest)
    specs = ids.read(release / "design.json", plan)
    manifest = ids.read(source / "physical/manifest.json", sensors)
    if (
        specs["code"] != archive.files()
        or manifest["interpretations"] != specs["interpretations"]
    ):
        raise ValueError("Assessment or linked forecasts changed")
    header = {
        "design": plan,
        "measurements": sensors,
        "adapter": ids.sha(Path(__file__)),
        "experiment": ids.sha(Path(simulation.__file__)),
    }
    roster = {}
    with _lock(dest):
        for key, pin in sorted(specs["cases"].items(), reverse=verify):
            d = ids.read(_packet(release, key) / "design.json", pin)
            audits = {}
            for mode, trace_id in d["pins"].items():
                if not re.fullmatch("[a-z_]+", mode):
                    raise ValueError("Invalid mode")
                file = source / "physical/cases" / mode / key / "sensors.json"
                audits[trace_id] = ids.read(file, manifest["mapping"][f"{mode}/{key}"])
            sensor, status = archive.linked(d, audits)
            row = {"case": key, "design": pin, "status": status}
            if sensor is not None:
                y = next(iter(audits.values()))["observations"][sensor]
                ip = d["sampling"]["pilot"]
                ix = d["sampling"]["assessment"]["2"]["indices"]
                _, traces = archive.assessment_data(d, audits, "refined", ix)
                q = question(d, sensor, [y[i] for i in ip], traces, len(specs["cases"]))
                row["question"] = q.model_dump()
            roster[key] = record(_packet(dest, key), "input", row, verify)
        return record(dest, "roster", header | {"cases": roster}, verify)


def plan_all(source: Path, dest: Path, pin: str, verify: bool = False) -> str:
    """Replay on the isolated pilot packet. No archived measurement argument."""
    archive.disjoint(source, dest)
    roster = ids.read(source / "roster.json", pin)
    if roster["adapter"] != ids.sha(Path(__file__)):
        raise ValueError("Pilot extraction code changed")
    results = {}
    with _lock(dest):
        for key, tag in sorted(roster["cases"].items(), reverse=verify):
            row = ids.read(_packet(source, key) / "input.json", tag)
            if row["case"] != key:
                raise ValueError("Different pilot question")
            folder = _packet(dest, key)
            if row["status"] != "linked":
                results[key] = record(
                    folder,
                    "prediction",
                    {"input": tag, "status": row["status"]},
                    verify,
                )
                continue
            q = protocol.Question.model_validate(row["question"])
            prediction = predictive.run(
                q, folder, claims=len(roster["cases"]), verify=verify
            )
            print(
                q.sensor, prediction.get("adequate", prediction["status"]), flush=True
            )
            results[key] = prediction[ids.DIGEST]
        return record(dest, "predictions", {"roster": pin, "cases": results}, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("extract", "run"):
        parser = sub.add_parser(name)
        parser.add_argument("--source", type=Path, required=True)
        parser.add_argument("--dest", type=Path, required=True)
        parser.add_argument("--verify", action="store_true")
        if name == "extract":
            parser.add_argument("--release", type=Path, required=True)
            parser.add_argument("--plan", required=True)
            parser.add_argument("--sensors", required=True)
        else:
            parser.add_argument("--pin", required=True)
    args = vars(p.parse_args())
    action = export if args.pop("cmd") == "extract" else plan_all
    print(action(**args))


if __name__ == "__main__":
    main()
