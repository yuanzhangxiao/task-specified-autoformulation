"""Render the locked nine-system study. Names in the display cannot select a model."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.verification_feedback.report import safe

from . import supplements

HERE = Path(__file__).parent


def report_data(root: Path, tag: str) -> dict:
    obj = ids.read(root / "review/panel/atlas.json", tag)
    origin = {}
    for name, case in obj["systems"].items():
        origin[name] = {}
        for mode, card in case["cards"].items():
            folder = root / "physical/cases" / mode / case["packet"]
            r = ids.read(folder / "sensors.json", card["measurement"])
            if (
                r["selection"] != card["training"]
                or r["interpretation"] != card["interpretation"]
            ):
                raise ValueError("Different measurement assessment")
            row = r["models"][r["mapping"]["revision"]["forecast"]]["primary"]
            origin[name][mode] = {
                k: {q: v["positive"].get(q) for q in ("nmse", "selection_counts")}
                for k, v in row["sensors"].items()
            }
    return obj | {"origin": origin}


def html(data: dict, smoke: bool = False) -> str:
    """Only fixed local code executes. Escape late-bound content as inert JSON."""
    template = (HERE / "report.html").read_text()
    script = (HERE / "report.js").read_text()
    if smoke:
        script += "\n" + (HERE / "smoke.js").read_text()
    for tag, body in (
        ("CSS", (HERE / "report.css").read_text()),
        ("JAVASCRIPT", script),
        ("DATA", safe(data)),
    ):
        marker = "/* " + tag + " */"
        if template.count(marker) != 1:
            raise ValueError("Non-unique display marker")
        template = template.replace(marker, body)
    return template


def csv_text(rows: list[dict]) -> str:
    """Prevent spreadsheet interpretation of untrusted string values."""
    stream = io.StringIO(newline="")
    w = csv.DictWriter(stream, fieldnames=list(rows[0]))
    w.writeheader()
    for row in rows:
        w.writerow(
            {
                k: (
                    "'" + v
                    if isinstance(v, str)
                    and v.lstrip().startswith(("=", "+", "-", "@"))
                    else v
                )
                for k, v in row.items()
            }
        )
    return stream.getvalue()


def tables(data: dict) -> dict:
    events = []
    sensors = []
    summary = []
    for name, case in data["systems"].items():
        for event in case["validation"]:
            for k, row in event["models"].items():
                events.append(
                    {
                        "system": name,
                        "policy": k,
                        "event": event["name"],
                        "nmse": row["nmse"],
                    }
                )
        for mode, card in case["cards"].items():
            for strategy, step in card["strategies"].items():
                f = step["forecast"]
                base = {"system": name, "policy": mode + "/" + strategy}
                summary.append(
                    base
                    | {
                        "initial_starts": card["initial_starts"],
                        "extra_starts": step["additional_starts"],
                        "training_nmse": f["training_nmse"],
                        "status": f["status"],
                        "full_reading_supported": f["supported_reading"],
                        "physical_identity": f["physical_identity"],
                        "slot": step["origin"][0]["slot"],
                        "source": step["origin"][0]["origin"],
                        "fit": step["digest"],
                    }
                )
                for k, s in f["sensors"]["channels"].items():
                    sensors.append(
                        base
                        | {
                            "sensor": k,
                            "assignment": s["role"]["link"],
                            "linked_level_nmse": s["role"]["affine"],
                            "linked_origin_nmse": s["role"]["positive_origin"],
                            "linked_contrast_error": s["role"]["contrast"],
                            "any_coordinate_nmse": s["exploratory_any_coordinate"][
                                "affine"
                            ],
                            "any_coordinate_contrast": s["exploratory_any_coordinate"][
                                "contrast"
                            ],
                            "observed_proxy_nmse": s["references"]["observed"],
                            "clock_nmse": s["references"]["clock"],
                        }
                    )
    result = {"forecasts.csv": events, "sensors.csv": sensors, "decisions.csv": summary}
    if "units" in data:
        result["unit-conversion.csv"] = supplements.unit_rows(data["units"])
    if "allocation" in data:
        result.update(supplements.allocation_rows(data["allocation"]))
    if "specificity" in data:
        result["specificity.csv"] = supplements.specificity_rows(data["specificity"])
    return {k: v for k, v in result.items() if v}


def run(
    root: Path, tag: str, *, smoke=False, units=None, allocations=None, specificity=None
) -> str:
    data = report_data(root, tag)
    if units:
        data["units"] = supplements.scalings(root, units, data)
        data["source"]["measurements"] = units
    if allocations:
        data["allocation"] = supplements.allocations(root, allocations, data)
        data["source"]["allocation"] = allocations
    if specificity:
        data["specificity"] = supplements.specificity(root, specificity, data)
        data["source"]["specificity"] = specificity
    path = root / ("checks/browser-test.html" if smoke else "REPORT.html")
    with _lock(root / "review"):
        path.parent.mkdir(exist_ok=True)
        outputs = {path: html(data, smoke)}
        if not smoke:
            outputs.update({root / k: csv_text(v) for k, v in tables(data).items()})
        for dest, body in outputs.items():
            tmp = dest.with_suffix(dest.suffix + ".part")
            if dest.is_symlink() or tmp.is_symlink():
                raise ValueError("Linked report")
            tmp.write_text(body, encoding="utf-8")
            tmp.replace(dest)
    return ids.sha(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tag")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--units", help="Optional positive-scale assessment pin")
    parser.add_argument("--allocations", help="Optional post-score allocation pin")
    parser.add_argument("--specificity", help="Optional matched broad search pin")
    print(run(**vars(parser.parse_args())))
