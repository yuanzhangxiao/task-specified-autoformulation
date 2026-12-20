"""Render the locked numerical comparison as an offline report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash

from . import dataset, details

ASSETS = Path(__file__).resolve().parent


def render(data: dict):
    def read(name):
        return (ASSETS / name).read_text(encoding="utf8")

    html = read("page.html")
    javascript = "\n".join(
        read(name + ".js") for name in ("charts", "overview", "compare")
    )
    # A user-supplied public label must not be able to close the data element.
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return (
        html.replace("@@CSS@@", read("page.css"))
        .replace("@@SCRIPT@@", javascript)
        .replace("@@DATA@@", encoded)
    )


def write(root, base, results, paths, verify, out, examples=None, sensitivity=None):
    inputs = [root, base, results, verify, *paths]
    if sensitivity:
        inputs.append(sensitivity)
    if any(
        p.resolve().is_relative_to(out.resolve())
        or out.resolve().is_relative_to(p.resolve())
        for p in inputs
    ):
        raise ValueError("Choose an independent report folder")
    data = dataset.read(root, base, results, paths, verify)
    data["models"] = details.attach(data, root, base)
    data["titles"] = {}
    if examples:
        guide = json.loads(examples.read_text())
        # Editorial choices are passed only to the renderer. Scoring is complete.
        data["titles"] = guide["titles"]
        if set(data["titles"]) != set(data["by"]):
            raise ValueError("Guide omits one or more displayed variants")
        case = data["example"] = guide["example"]
        if sensitivity:
            example = data["by"][case["name"]][case["event"]]
            data["sensitivity"] = details.alternatives(
                sensitivity,
                case["name"],
                example | {"id": case["event"]},
                case["y"],
                case["gains"],
            )
    files = {
        "events.csv": dataset.table(data),
        "targets.csv": dataset.table(data, True),
        "graphs.json": json.dumps(data["models"], allow_nan=False, indent=2) + "\n",
        "REPORT.html": render(data),
    }
    return publish(out, data["scores"], files)


def publish(out, source, files):
    """Check every existing file before writing any missing report component."""
    with _lock(out):
        for file, payload in files.items():
            dest = out / file
            if dest.exists() and dest.read_bytes() != payload.encode("utf8"):
                raise ValueError("Report changed. Supply a new output directory.")
        manifest = sealed_write(
            out / "manifest.json",
            {"source": source, "files": {f: content_hash(s) for f, s in files.items()}},
        )
        for file, payload in files.items():
            destination = out / file
            if destination.exists():
                continue
            temp = out / (file + ".writing")
            temp.write_text(payload, encoding="utf8")
            temp.replace(destination)
        return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "base", "results", "verify", "out", "sensitivity", "examples"):
        p.add_argument(
            "--" + name, type=Path, required=name not in ("sensitivity", "examples")
        )
    p.add_argument("paths", nargs="+", type=Path)
    args = p.parse_args()
    print(write(**vars(args))["artifact_sha256"])
