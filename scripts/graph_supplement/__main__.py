"""Offline audit of a pulse path, schedule changes and command selection."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

from autoformalism.staged_topology import content_hash
from scripts.graph_report.__main__ import ASSETS, publish

from . import data, timing

HERE = Path(__file__).resolve().parent


def render(study):
    html = (HERE / "page.html").read_text()
    style = (ASSETS / "page.css").read_text()
    code = (ASSETS / "charts.js").read_text() + "\n" + (HERE / "display.js").read_text()
    encoded = json.dumps(study, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return (
        html.replace("@@CSS@@", style)
        .replace("@@SCRIPT@@", code)
        .replace("@@DATA@@", encoded)
    )


def table(study):
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        [
            "packet",
            "event",
            "assignment",
            "group",
            "original_graph",
            "original",
            "including_segments",
            "v3",
            "v4",
            "risk_choice",
            "nested_choice",
            "final_graph",
            "final",
        ]
    )

    def safe(v):
        return "'" + v if v.lstrip().startswith(("=", "+", "-", "@")) else v

    for task, rows in study["by"].items():
        for eid, row in rows.items():
            for key in ("event", "command"):
                item = row[key]
                choice = item.get("choices", {})
                writer.writerow(
                    [
                        safe(task),
                        safe(eid),
                        key,
                        item["fold"],
                        item["method"],
                        item["original"],
                        item["after"],
                        item.get("nmse", {}).get("v3"),
                        item.get("nmse", {}).get("v4"),
                        choice.get("risk"),
                        choice.get("nested"),
                        choice.get("nested", item["after_method"]),
                        item["final"],
                    ]
                )
    return output.getvalue()


def report(root, earlier, grouped, public, labels, out, timing_study=None):
    for path in (root, earlier, grouped, public, timing_study, labels):
        if path is None:
            continue
        if out.resolve().is_relative_to(
            path.resolve()
        ) or path.resolve().is_relative_to(out.resolve()):
            raise ValueError("Provide an independent report directory")
    content = data.load(root, earlier, grouped, public)
    if timing_study:
        content["retiming"] = timing.load(timing_study, content)
    guide = json.loads(labels.read_text()) if labels else {}
    content.update(titles=guide.get("titles", {}), example=guide.get("example"))
    return publish(
        out,
        content_hash(content),
        {"REPORT.html": render(content), "groups.csv": table(content)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "earlier", "grouped", "public", "labels", "out"):
        p.add_argument("--" + key, required=key != "labels", type=Path)
    p.add_argument("--timing-study", type=Path)
    print(report(**vars(p.parse_args()))["artifact_sha256"])
