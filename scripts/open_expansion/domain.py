"""Replay training selection after checking every explicit divisor on each path."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from statistics import mean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import access, assess, design, experiment, formula, novelty, search, simulator

PLAN = experiment.PLAN.with_name("PHASE_C_OPEN_EXPANSION_DOMAIN.md")
FOLDER = "divisor-audit"


def _divisors(node: formula.Node) -> Iterator[formula.Node]:
    for child in node.args:
        yield from _divisors(child)
    if node.op == "/":
        yield node.args[1]
    elif node.op == "tan":
        yield formula.Node("cos", node.args)


def _intervals(d: design.Design, values: np.ndarray) -> np.ndarray:
    """Order existing training evaluations without connecting separate events."""
    grid = values[: d.kernel.size].reshape(d.kernel.shape)
    knots = values[d.kernel.size :]
    n = 0
    pairs = []
    for length in d.sizes:
        pairs.append(
            np.column_stack((knots[n : n + length], knots[n + 1 : n + length + 1]))
        )
        n += length + 1
    if n != len(knots):
        raise ValueError("Malformed training design")
    left, right = np.vstack(pairs).T
    return np.column_stack((left, grid, right))


def bracket(d: design.Design, t: dict) -> dict | None:
    """Give the first zero/sign-change witness and count affected intervals."""
    shape = formula.compile_form(t["family"])
    nodes = list(_divisors(shape.tree))
    if not nodes:
        return None
    env = dict(zip(shape.parameters, t["theta"], strict=True))
    for name, k, s in zip(("X", "Y"), t["arguments"], t["scales"], strict=True):
        env[name] = d.inputs[k] * s
    for j, node in enumerate(nodes):
        with np.errstate(all="ignore"):
            vals = np.broadcast_to(node.read(env), env["X"].shape)
        paths = _intervals(d, vals)
        a, b = paths[:, :-1], paths[:, 1:]
        bad = (a == 0) | (b == 0) | (np.signbit(a) != np.signbit(b))
        if bad.any():
            i, z = map(int, np.argwhere(bad)[0])
            edges = np.cumsum([0, *d.sizes])
            event = int(np.searchsorted(edges, i, side="right") - 1)
            return {
                "divisor": j,
                "intervals": int(bad.any(axis=1).sum()),
                "event": event,
                "interval": int(i - edges[event]),
                "node": z,
                "left": float(a[i, z]),
                "right": float(b[i, z]),
            }
    return None


def _replay(record: dict) -> dict:
    """Reconsider only the subsets from the original budget, using training data."""
    train = search.Training.make(record)
    d = train.problem.design
    counts = Counter()
    issues = []
    if any(bracket(d, t) for t in search.wide(train.pair)):
        raise ValueError("Starting library has a singularity")
    counts["starter"] = len(search.wide(train.pair))

    def screen(run, label):
        clean = []
        initial = len(issues)
        for slot, t in enumerate(run["offers"]):
            if t["status"] != "fitted":
                continue
            counts[run["method"]] += 1
            witness = bracket(d, t)
            if witness is None:
                clean.append(t)
            else:
                issues.append(
                    {"run": label, "slot": slot, "term": t, "witness": witness}
                )
        if len(issues) != initial:
            return run | search.joint(train, clean)
        return run

    blocks = [screen(r, f"fixed-{j}") for j, r in enumerate(record["blocks"])]
    unary = [screen(r, f"unary-{j}") for j, r in enumerate(record["registry"])]
    changes = []

    def note(draw, name, before, after):
        # Removing an unused column can change only roundoff in the objective.
        if before["terms"] != after["terms"] or before["beta"] != after["beta"]:
            changes.append({"draw": draw, "method": name, "model": after})

    for j, v in record["decisions"].items():
        fits = [screen(v[k], j + "-" + k) for k in ("20b", "combined")]
        revised = search.compare(blocks, *fits, v["call"]["seconds"])
        ext = access.choice(blocks[0], unary, revised["allowance"])
        if (
            revised["blocks"] != v["choices"]["blocks"]
            or ext["count"] != v["registry"]["count"]
        ):
            raise ValueError("A filter changed the measured prefix")
        for name, model in revised["models"].items():
            note(j, name, v["choices"]["models"][name], model)
        note(j, "registry", v["registry"]["winner"], ext["winner"])
    for m in ("20b", "combined"):
        q = record["extra"][m]
        note(
            novelty.DRAW,
            "requested_" + m,
            q["winner"],
            screen(q, "requested-" + m)["winner"],
        )
    return {"checked": dict(counts), "excluded": issues, "changes": changes}


def train(root: Path) -> dict:
    """Bind the replay to training artifacts alone and seal all decisions."""
    base, records = experiment.load(root)
    unary = access.load(root, records)
    extra = novelty.load(root, records)
    config = {
        "training": [a["artifact_sha256"] for a in (base, unary, extra)],
        "implementation": content_hash([Path(__file__).read_text(), PLAN.read_text()]),
    }
    folder = root / FOLDER
    with _lock(folder):
        plan = sealed_write(folder / "plan.json", config)["artifact_sha256"]
        items = {}
        for key, r in records.items():
            res = locks.stage(
                folder, key, content_hash([plan, key]), lambda item=r: _replay(item)
            )
            items[key] = content_hash(res)
        return sealed_write(folder / "choices.json", {"plan": plan, "items": items})


def score(root: Path) -> dict:
    """Keep nominal and replay scores side by side. No reselection."""
    choices = train(root)
    sealed, records = assess.load(root)
    summary = Counter()
    dropped, changes = [], []
    all_scores = []
    for i, (key, row) in enumerate(sorted(records.items())):
        entry = sealed_read(root / FOLDER / (key + ".json"))
        if entry["plan"] != content_hash([choices["plan"], key]) or choices["items"][
            key
        ] != content_hash(entry["value"]):
            raise ValueError("Training replay changed")
        data = entry["value"]
        summary.update(data["checked"])
        dropped.extend({"case": key, **r} for r in data["excluded"])
        methods = row["score"]["draws"]
        if data["changes"]:
            problem = search.Training.make(row).problem
            fresh = simulator.simulate(i, forecast=True)
            grids = tuple(assess._layout(row["box"], fresh, k) for k in (32, 64))
            obs = np.array([r["targets"]["y"] for r in fresh])
        replace = {}
        for delta in data["changes"]:
            j, m = delta["draw"], delta["method"]
            old = (row["score"]["extra"] if m.startswith("requested_") else methods[j])[
                "scores"
            ][m.removeprefix("requested_")]
            scored = assess._score(
                delta["model"],
                simulator.draw()[i],
                problem,
                grids,
                obs,
                row["box"]["scale"],
            )
            changes.append({"case": key, **delta, "nominal": old, "guarded": scored})
            replace[(j, m)] = scored
        for j, d in methods.items():
            pool = dict(d["scores"])
            if j == novelty.DRAW:
                pool.update(
                    {
                        "requested_" + m: s
                        for m, s in row["score"]["extra"]["scores"].items()
                    }
                )
            for m, s in pool.items():
                x = replace.get((j, m), s)
                all_scores.append(
                    (row["score"]["law"]["group"], m, x["nmse"], x["refined_nmse"])
                )
    metrics = {}
    for group in (*simulator.GROUPS, "overall"):
        metrics[group] = {}
        for m in sorted({r[1] for r in all_scores}):
            scores = [
                r[2:]
                for r in all_scores
                if r[1] == m and (group == "overall" or r[0] == group)
            ]
            metrics[group][m] = {
                "n": len(scores),
                "mean": mean(a for a, b in scores),
                "max_refinement": max(abs(a - b) for a, b in scores),
            }
    return sealed_write(
        root / FOLDER / "audit.json",
        {
            "choices": choices["artifact_sha256"],
            "scores": sealed["artifact_sha256"],
            "checked": dict(summary),
            "excluded": dropped,
            "changes": changes,
            "methods": metrics,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    outcome = score(cli.parse_args().root)
    print(outcome["artifact_sha256"], len(outcome["excluded"]), len(outcome["changes"]))
