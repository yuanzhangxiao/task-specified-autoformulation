"""A separate, fixed-budget comparison of passive sensor measurement locations."""

from __future__ import annotations

import argparse
import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import channels, probes
from scripts.verification_feedback.revise import record

from . import (
    archive,
    assurance,
    decision,
    grid_study,
    report,
    rivals,
    sampling,
    simulation,
    study,
)
from .geometry import Instrument


def _menu(t, d: dict, reports: dict) -> dict:
    """Regenerate every candidate trace without consulting the extra sensor."""
    models = probes.inventory(reports)
    series = {}
    for code in (d["proposed"], *d["competing"]):
        entry = d["models"][code]
        curve = channels.trace(t, models[code]["fit"], archive.PARTS["refined"])[
            entry["actor"]
        ]
        if ids.content_hash(curve.tolist()) != entry["trace"]["refined"]:
            raise ValueError("Coordinate outside locked design")
        series[code] = curve
    public = archive.public_proxy(t.rows)
    if not np.array_equal(public, np.asarray(d["proxy"])):
        raise ValueError("Contemporaneous information changed")
    return series | {"proxy": public} | rivals.expand(public, d["lengths"])


def compare_designs(clocks: list, groups: list, extended: dict, original: dict) -> dict:
    """Use the same maximin criterion, pilot and candidate times for all tasks."""
    proposal = sampling.design(clocks, groups, extended, sizes=(2, 5))
    if any(original[k] != proposal[k] for k in ("pilot", "complete")):
        raise ValueError("Different pilot or schedules")
    return {
        "original": original["assessment"]["2"],
        "replanned": proposal["assessment"]["2"],
        "all_five": proposal["assessment"]["5"],
    }


def plan(source: Path, root: Path, verify: bool = False) -> str:
    archive.disjoint(source, root)
    pins = report.release()
    a = root / "replay"
    dest = root / "timing"
    design = ids.read(a / "design.json", pins["DESIGN"])
    training = ids.read(source / "training/lock.json", pins["TRAINING"])
    links = ids.read(source / "physical/interpretations.json", pins["INTERPRETATIONS"])
    if (
        design["code"] != archive.files()
        or design["training"] != pins["TRAINING"]
        or design["interpretations"] != pins["INTERPRETATIONS"]
    ):
        raise ValueError("Unmatched design")
    info = {
        "reference": pins["DESIGN"],
        "timing": ids.sha(Path(__file__)),
        "rivals": ids.sha(Path(rivals.__file__)),
    }
    roster = {}
    with _lock(dest):
        for case, tag in sorted(design["cases"].items(), reverse=verify):
            if not re.fullmatch("packet_[0-9a-f]{16}", case):
                raise ValueError("Unexpected case")
            d = ids.read(a / "cases" / case / "design.json", tag)
            result = {"question": tag, **info}
            if d["status"] == "nominated":
                t, reports, _ = archive._read(
                    source, case, training, links, design["primary"]
                )
                curves = _menu(t, d, reports)
                clocks = [np.asarray(row["time"], float) for row in t.rows]
                result["menus"] = compare_designs(
                    clocks, d["groups"], curves, d["sampling"]
                )
            roster[case] = record(dest / "cases" / case, "design", result, verify)
        return record(dest, "plan", info | {"cases": roster}, verify)


def _score(d: dict, audits: dict, clean: dict, plan: dict, n_claims: int) -> dict:
    x = np.array(d["proxy"])
    extra = rivals.expand(x, d["lengths"])
    config = simulation.Experiment()
    scale = clean["unit"]
    y = np.asarray(next(iter(audits.values()))["observations"][clean["sensor"]])
    rule = replace(config.rule(n_claims, scale), contamination=0.0)
    instrument = Instrument(scale * config.sd)
    reports = {}
    for key, row in plan["menus"].items():
        if "indices" not in row:
            reports[key] = {"status": row["reason"]}
            continue
        ix = row["indices"]
        _, pack = study._check(d, audits, y, scale, ix, "refined", config, n_claims)
        _, prior, predicted, mean = pack
        _, traces = archive.assessment_data(d, audits, "refined", ix)
        panel = sampling.panel_at(traces | extra, ix)
        if panel.blockage:
            reports[key] = {"status": panel.blockage}
            continue
        verdict = decision.clean(panel, mean, rule)
        bounds = assurance.bracket(
            panel, prior, mean, instrument, rule, config.power_goal, 128
        )
        reports[key] = {
            "status": verdict["status"],
            "fractions": row["fractions"],
            "positions": len(ix),
            "df": panel.df.tolist(),
            "integer": bounds,
            "expected_rival": float(panel.distances(predicted)[0, 1:].min() / scale),
            "rms": {k: v / scale for k, v in verdict["rms"].items()},
            "nearest": verdict["nearest_rival"],
        }
    return reports


def run(source: Path, root: Path, pin: str, verify: bool = False) -> str:
    archive.disjoint(source, root)
    dest = root / "timing"
    locked = ids.read(dest / "plan.json", pin)
    pins = report.release()
    if (
        locked["reference"] != pins["DESIGN"]
        or locked["timing"] != ids.sha(Path(__file__))
        or locked["rivals"] != ids.sha(Path(rivals.__file__))
    ):
        raise ValueError("Different sensor timing design")
    out = {}
    with _lock(dest):
        for case, _, r, d, details in grid_study.records(
            source, root / "replay", pins["RESULTS"], reverse=verify
        ):
            folder = dest / "cases" / case
            p = ids.read(folder / "design.json", locked["cases"][case])
            if p["question"] != d[ids.DIGEST]:
                raise ValueError("Different calibration panel")
            body = {
                "case": case,
                "status": r["status"],
                "plan": pin,
                "main": r[ids.DIGEST],
            }
            if details:
                _, c, audits, _ = details
                body["sensor"] = c["sensor"]
                body["comparisons"] = _score(d, audits, c, p, len(locked["cases"]))
                for name, ob in body["comparisons"].items():
                    print(
                        c["sensor"],
                        name,
                        ob["status"],
                        ob.get("integer", {}).get("first_sufficient"),
                        flush=True,
                    )
            out[case] = record(folder, "outcome", body, verify)
        return record(
            dest,
            "manifest",
            {"plan": pin, "main": pins["RESULTS"], "cases": out},
            verify,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="task")
    for name in ("plan", "run"):
        p = sub.add_parser(name)
        p.add_argument("--source", type=Path, required=True)
        p.add_argument("--root", type=Path, required=True)
        p.add_argument("--verify", action="store_true")
        if name == "run":
            p.add_argument("--pin", required=True)
    args = vars(parser.parse_args())
    fn = plan if args.pop("task") == "plan" else run
    print(fn(**args))


if __name__ == "__main__":
    main()
