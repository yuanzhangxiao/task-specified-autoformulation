"""Independent formal assertions on linear systems with known step responses."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from scripts.effect_verifier import checks, example, language, pipeline
from scripts.feedback_paths import fit, graph, integrate
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import fixed


def parse(item: dict) -> tuple[np.ndarray, np.ndarray, language.Atom]:
    ids.exact(item, {"id", "A", "b", "role", "property", "satisfied", "reason"})
    atom = language.Atom.read(item["property"])
    a, b = np.asarray(item["A"], dtype=float), np.asarray(item["b"], dtype=float)
    if (
        not isinstance(item["id"], str)
        or not item["id"]
        or item["role"] not in ("required", "forbidden")
        or type(item["satisfied"]) is not bool
        or atom.source not in ("u1", "y1")
        or atom.target != "y1"
        or a.shape not in ((2, 2), (3, 3))
        or b.shape != (len(a),)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or abs(a).max() > 4
        or abs(b).max() > 4
    ):
        raise ValueError("Invalid formal control")
    return a, b, atom


def prepare(a: np.ndarray, b: np.ndarray):
    """Translate x' = Ax + bu to typed signed terms, preserving exact starts."""
    brief = example.task()
    t = np.linspace(0, 6, 241)
    augmented = np.zeros((len(a) + 1, len(a) + 1))
    augmented[:-1, :] = np.column_stack((a, b))
    response = np.array([expm(s * augmented)[0, -1] for s in t])
    rows = [
        {
            "trajectory_id": f"train_{j}",
            "time": t.tolist(),
            "inputs": {"stimulus": np.full_like(t, j).tolist()},
            "targets": {"response": (j * response).tolist()},
            "auxiliaries": {},
            "covariates": {},
        }
        for j in (0, 1)
    ]
    d = integrate.Data.prepare(brief, rows)
    magnitudes, terms = [], []
    states = ("y1", *(f"z{i}" for i in range(1, len(a))))
    unit = d.info["scale"]["response"]
    for i, dst in enumerate(states):
        for j, src in enumerate((*states, "u1")):
            v = augmented[i, j]
            if v == 0:
                continue
            terms.append(graph.Flow((("+" if v > 0 else "-") + dst,), "level", (src,)))
            # Use the same units for hidden coordinates as for the observed one.
            magnitudes.append(
                abs(v) * d.info["duration"] / (unit if src == "u1" else 1)
            )
    m = graph.Model(("zero",) * (len(a) - 1), tuple(terms))
    field = integrate.Field.build(brief, m)
    x, info = fit.check(field, d.mesh, np.asarray(magnitudes))
    if info["issues"]:
        raise ValueError(info["issues"])
    err = (x[:1] - d.reference) * d.mesh.weight[:, None]
    loss = float(np.mean(err**2))
    if loss > 1e-12:
        raise ArithmeticError("Integrator differs from matrix exponential")
    return (
        brief,
        rows,
        d,
        {
            "result": {**info, "theta": magnitudes, "loss": loss},
            "option": {"model": asdict(m)},
        },
    )


def grade(item: dict) -> dict:
    """Evidence sees only the assertion, roles and dynamics. Score the label later."""
    a, b, atom = parse(item)
    try:
        brief, rows, data, r = prepare(a, b)
        m, _ = pipeline.assemble(brief, rows, data, r, {atom})
    except (ValueError, ArithmeticError) as exc:
        return {"admission": str(exc), "methods": {}}
    answers = {
        mode: checks.assess(m, atom, item["role"], mode) for mode in checks.POLICIES
    }
    return {"admission": "ok", "methods": answers, "loss": r["result"]["loss"]}


def run(folder: Path, dest: Path, pin: str) -> dict:
    path = folder / "controls.json"
    if ids.sha(path) != pin:
        raise ValueError("Unrecognized formal controls")
    items = json.loads(path.read_bytes())["cases"]
    if not items or len({c["id"] for c in items}) != len(items):
        raise ValueError("Empty or duplicate cases")
    protocol = ids.content_hash([pin, fixed.method(), ids.sha(Path(__file__))])
    table = {}
    counts = {mode: Counter() for mode in checks.POLICIES}
    for i, c in enumerate(items):
        row = locks.stage(
            dest / "control_rows", f"case{i:04}", protocol, lambda c=c: grade(c)
        )
        truth = "consistent" if c["satisfied"] else "conflict"
        for method, stats in counts.items():
            guess = row["methods"].get(method, {}).get("status", "inadmissible")
            stats[f"{truth}/{guess}"] += 1
        table[c["id"]] = {"expected": truth, **row}
    return ids.write(
        dest / "controls.json",
        locks.plain(
            {"program": protocol, "supplied": pin, "results": table, "counts": counts}
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    args = p.parse_args()
    answer = run(args.reader / "controls", args.root, args.pin)
    print(answer[ids.DIGEST], answer["counts"])
