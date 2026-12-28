"""Evaluate a locked two-comparison design on a separately sealed sensor packet."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.verification_feedback import revise

from . import contrast_design, sensors


def _linked(claim: dict, ref: dict) -> bool:
    """Bind the role to an independently named sensor. No best match by error."""
    line = {k: v for k, v in claim.items() if k != "citation"}
    return any(
        v["claim"] == line and v["citation"] == claim["citation"] for v in ref["links"]
    )


def _agrees(plan: dict, audits: dict, model: str, actor: str, sensor: str) -> bool:
    for label in plan["models"][model]:
        audit = audits[label["interpretation"]]
        report = audit["models"][label["key"]]
        for stage in ("primary", "refined"):
            part = report[stage]
            if part["status"] != "ready" or part["sensors"][sensor]["assignment"][
                "eligible"
            ] != [actor]:
                return False
    return True


def judge(plan: dict, audits: dict) -> list:
    if not audits or set(audits) != set(plan["interpretations"]):
        raise ValueError("Missing sensor receipts")
    ref = next(iter(audits.values()))
    if any(
        v["events"] != plan["events"] or v["lengths"] != plan["lengths"]
        for v in audits.values()
    ) or any(
        any(v[k] != ref[k] for k in ("panel", "references", "observations"))
        for v in audits.values()
    ):
        raise ValueError("Different measurements or events")
    out = []
    for role in plan["roles"]:
        options = [k for k, r in ref["references"].items() if _linked(role["claim"], r)]
        for item in role["comparisons"]:
            pair = list(zip(item["models"], item["actors"], strict=True))
            entry = {"claim": role["claim"], "models": item["models"]}
            if item["status"] != "designed":
                test = {"status": item["status"]}
            elif len(options) != 1 or not all(
                _agrees(plan, audits, m, a, options[0]) for m, a in pair
            ):
                test = {"status": "no_unique_sensor_link"}
            else:
                sensor = options[0]
                y = ref["observations"][sensor]
                if len(y) != sum(plan["lengths"]):
                    raise ValueError("Sensor length changed")
                values = np.split(np.asarray(y), np.cumsum(plan["lengths"])[:-1])
                test = {"sensor": sensor, **contrast_design.evaluate(item, values)}
            out.append(entry | test)
    return out


def run(dest: Path, pin: str, receipts: list, *, verify: bool = False) -> str:
    if dest.is_symlink():
        raise ValueError("Linked evidence directory")
    design = ids.read(dest / "design.json", pin)
    if design["method"][Path(contrast_design.__file__).name] != ids.sha(
        Path(contrast_design.__file__)
    ):
        raise ValueError("Changed design rule")
    audits = {}
    for folder, tag in receipts:
        r = ids.read(Path(folder) / "sensors.json", tag)
        if r["interpretation"] in audits or r["method"] != sensors.sources():
            raise ValueError("Duplicate or incompatible readings")
        audits[r["interpretation"]] = r
    with _lock(dest):
        return revise.record(
            dest,
            "probe_outcomes",
            {
                "design": pin,
                "method": ids.sha(Path(__file__)),
                "audits": sorted(v[ids.DIGEST] for v in audits.values()),
                "comparisons": judge(design, audits),
            },
            verify,
        )


def command(args) -> dict:
    return {"probe_outcomes": run(args.dest, args.pin, args.audit, verify=args.verify)}
