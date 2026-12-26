"""Export the selected equations and their fitting-event curves without arm labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.feedback_paths import equations, integrate
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_construction.training import Sources
from scripts.route_replay import api

from . import coordinates, optimize, serve


def render(brief, settings, row):
    """Display both differential and algebraic forecasts in fitted coordinates."""
    opt = row["option"]
    if "model" in opt:
        doc = equations.render(brief, row, settings)
        doc.pop("roles", None)
        doc.pop("hypothesis", None)
        return doc
    spec = coordinates.Link.restore(brief, opt["readout"])
    n = equations.n
    p = spec.check(row["result"]["theta"])
    y, u = spec.target, spec.source
    power = {"linear": y, "quadratic": y + "²", "cubic": y + "³", "mixed": y}[
        spec.feedback
    ]
    terms = [f"dz1/ds = {n(p['rate'])} - {n(p['return'])} · {power}"]
    if spec.feedback == "mixed":
        terms[0] += f" - {n(p['third'])} · {y}³"
    w = n(p.get("width", 0.0))
    wide = n(p.get("width", 0.0) + p.get("gap", 0.0))
    drive = {
        "level": "x",
        "sat": f"x / ({w} + |x|)",
        "asinh": f"asinh(x / {w})",
        "tanh": f"tanh(x / {w})",
        "log": f"sign(x) · ln(1 + |x| / {w})",
        "ratio": f"sign(x) · [ln(1 + |x| / {w}) - ln(1 + |x| / {wide})]",
    }[spec.drive]
    terms.append("g(x) = " + drive)
    if spec.link == "odds":
        terms.extend([f"H = {n(spec.maximum + p['margin'])}", "h(x) = ln(x / (H - x))"])
    else:
        terms.append("h(x) = " + ("x" if spec.link == "linear" else "ln(x)"))
    terms.append(
        f"h({y}) = h({y}(0)) + z1 + ({n(p['response'])}) · [g({u}) - g({u}(0))]"
    )
    scales = [f"{k} = {v} / {n(settings['scale'][v])}" for k, v in brief.keys.items()]
    return {
        "converted": None,
        "axes": [f"s = elapsed time / {n(settings['duration'])}", *scales],
        "equations": terms,
        "starts": [f"z1(0) = 0. Use measured {y}(0) and supplied {u}(0)."],
    }


def anonymous(b, settings, row):
    """A content label groups identical equations even if their assessments differ."""
    kind = "readout" if "readout" in row["option"] else "model"
    spec = {kind: row["option"][kind], "theta": row["result"]["theta"]}
    return ids.content_hash(spec)[:16], {"render": render(b, settings, row), **spec}


def equation_set(src: Sources, key, b, item):
    labels = {}
    docs = {}
    curves = {}
    names = {v["key"] for v in item["choices"].values()} - {"numerical_only"}
    rows = src.original.training(key, b, item["parent"])[2]["rows"]
    data = integrate.Data.prepare(b, rows)
    if data.info != item["settings"]:
        raise ValueError("Different event scales")
    qs = [integrate.inputs(r) for r in rows]
    for name in sorted(names):
        if name == "parent":
            folder = src.original.replay / "parents" / key
            rec = api.load_parent(folder, item["parent"])
            eq = equations.parent(b, rec)
            if not eq:
                raise ValueError("Missing parent model")
            label = ids.content_hash(eq)[:16]
            document = {"render": eq}
            outputs = [
                r["predicted"] for r in api.predict_public(folder, item["parent"], qs)
            ]
        else:
            rec = item["records"][name]
            label, document = anonymous(b, item["settings"], rec)
            full = optimize.trajectory(
                b, data, rec["option"], np.array(rec["result"]["theta"])
            )
            if not np.isclose(
                optimize.score(data, full, [])[0],
                rec["result"]["loss"],
                rtol=1.0e-8,
                atol=1.0e-10,
            ):
                raise ValueError("Training replay differs")
            outputs = data.mesh.outputs(full, qs, b.task.names("targets"))
        if label in docs and (docs[label] != document or curves[label] != outputs):
            raise ValueError("Repeated review label")
        labels[name] = label
        docs[label] = document
        curves[label] = outputs
    return (
        labels,
        {"packet": item["packet"], "settings": item["settings"], "equations": docs},
        curves,
    )


def export(src: Sources, pin: str):
    assignments = serve.decisions(src, pin)
    root = src.root / "review"
    keys, docs, curves = {}, {}, {}
    for key, (b, item) in sorted(assignments.items()):
        keys[key], docs[key], curves[key] = equation_set(src, key, b, item)
    meta = {"selection": pin}
    book = ids.write(root / "equations.json", locks.plain(meta | {"tasks": docs}))[
        ids.DIGEST
    ]
    extra = ids.write(
        root / "curves.json", locks.plain({"equations": book, "tasks": curves})
    )[ids.DIGEST]
    index = ids.write(
        root / "index.json", meta | {"tasks": keys, "equations": book, "curves": extra}
    )[ids.DIGEST]
    print("Unique", sum(len(t["equations"]) for t in docs.values()))
    return book, extra, index


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    a = p.parse_args()
    print(*export(Sources.at(a.base, a.root), a.pin), sep="\n")
