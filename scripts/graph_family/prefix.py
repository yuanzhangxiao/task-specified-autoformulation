"""Expose a complete, fitted family at every prefix of the construction budget."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release
from scripts.orion_feedback import data
from scripts.orion_grouped import cold

from . import flow, predict, resolution, search, train


def identity():
    return {
        "audit": resolution.identity(),
        "source": content_hash(Path(__file__).read_text()),
    }


def order() -> tuple[str, ...]:
    return (
        "parent",
        *(f"{arm}-{i}" for i in range(1, search.ROUNDS + 1) for arm in search.ARMS),
    )


def proposals(folder: Path, selected: dict, audit: dict | None) -> dict:
    """One model per budget. Optional extra arm reuses the exact same trials."""
    base = selected["parent"]
    pool = {"parent": base}
    for arm in search.ARMS:
        path = folder / arm
        receipt = sealed_read(path / "choice.json")
        fit = base
        records = receipt["choice"]["records"]
        for i in range(1, search.ROUNDS + 1):
            if i <= len(records):
                after = records[i - 1]["after"]
                if after != "initial":
                    if after not in {k for t in records[:i] for k in t["scores"]}:
                        raise ValueError("Unmatched training prefix")
                    name = after + ".json"
                    if name not in receipt["history"] or Path(name).name != name:
                        raise ValueError("Unrecorded fit")
                    trial = sealed_read(path / name)
                    if trial["artifact_sha256"] != receipt["history"][name]:
                        raise ValueError("Changed fit")
                    result = trial["value"]
                    if "failure" in result["audit"]:
                        raise ValueError("Failed trial entered nominal path")
                    fit = search.export(base, result["point"], result["terms"])
            pool[f"{arm}-{i}"] = fit
        if fit != selected[arm]:
            raise ValueError("Incorrect final model")
        if audit is not None:
            entry = audit[arm]
            winner = entry["winner"]
            model = search.export(base, winner["point"], winner["terms"])
            if model != entry["model"] or "failure" in winner["audit"]:
                raise ValueError("Incorrect mesh supplement")
            if winner["id"] != "initial":
                key = winner["id"] + ".json"
                if key not in receipt["history"] or Path(key).name != key:
                    raise ValueError("Unknown mesh trial")
                value = sealed_read(path / key)["value"]
                if (
                    value["terms"] != winner["terms"]
                    or value["point"] != winner["point"]
                ):
                    raise ValueError("Mismatch with fitted trial")
            elif model != base:
                raise ValueError("Incorrect initial model")
            pool[arm + "-resolved"] = model
    return pool


def load(packet: Path, fit: Path, review: Path | None):
    text, rows = release.packet(packet)
    initial, design, models = train.locked(fit, text, rows)
    config = {"training": initial["artifact_sha256"], "mode": design["mode"]}
    high = None
    if review:
        high = sealed_read(review / "review.json")
        if high["plan"] != cold.check_plan(
            review, {"training": config["training"]}, resolution.identity()
        ):
            raise ValueError("Wrong mesh supplement")
        config["supplement"] = high["artifact_sha256"]
    choices = {
        k: proposals(fit / k, g, high["parts"][k] if high else None)
        for k, g in models.items()
    }
    req = predict.requests(design, rows, None)
    index = {
        k: {a: content_hash(g) for a, g in block.items()}
        for k, block in choices.items()
    }
    schema = config | {"requests": content_hash(req), "models": index}
    return schema, choices, req


def calculate(graph, request):
    """Use adaptive solver values with a progressively finer independent check."""
    result = predict.forecast(graph, request)
    if result.get("review"):
        terms, p = predict.unpack(graph)
        e = data.normalize(
            graph["scales"],
            data.event(request, graph["input"], graph["target"], training=False),
        )
        a, b = graph["orientation"]
        grid = data.Event(e.t, a * e.u, b * e.y)
        s = graph["scales"]
        ref = (
            b * (np.asarray(result["predicted"])[1:] - s["output_origin"]) / s["output"]
        )
        for factor in resolution.LEVELS[1:]:
            y = flow.Flow(flow.Inputs([grid], factor * 2), terms, jac=False).evaluate(
                p
            )[:, -1]
            gap = float(np.max(np.abs(y - ref)))
            result.update(gap=gap, review=gap > 1e-3, mesh=factor * 2)
            if not result["review"]:
                break
    return result


def batch(folder, pin, graph, requests):
    """Respect the event-level boundary even on a resumed forecasting run."""
    curves = {}
    for k, req in requests.items():
        tag = content_hash([pin, graph, req])

        def run_one(model=graph, schedule=req):
            return calculate(model, schedule)

        curves[k] = locks.stage(folder, content_hash(k), tag, run_one)
    return curves


def issue(root: Path, packet: Path, fit: Path, review: Path | None, workers: int):
    cold.separate(root, [packet, fit, *([review] if review else [])])
    schema, choices, req = load(packet, fit, review)
    with _lock(root):
        code = identity()
        pin = locks.pin(root, schema, code)
        jobs = {}
        for k, models in choices.items():
            for arm, g in models.items():
                digest = schema["models"][k][arm]
                jobs[k, digest] = (root / k / digest, pin, g, req[k])
        results = train.execute(batch, jobs, workers)
        curves = {
            k: {digest: results[k, digest] for digest in sorted(set(index.values()))}
            for k, index in schema["models"].items()
        }
        if code != identity():
            raise ValueError("Changed forecast method")
        return sealed_write(root / "issued.json", {"plan": pin, "curves": curves})


def locked(root: Path, packet: Path, fit: Path, review: Path | None):
    schema, choices, req = load(packet, fit, review)
    pin = cold.check_plan(root, schema, identity())
    receipt = sealed_read(root / "issued.json")
    if receipt["plan"] != pin:
        raise ValueError("Changed prefix receipt")
    curves = receipt["curves"]
    if set(curves) != set(choices):
        raise ValueError("Missing assignments")
    for k, index in schema["models"].items():
        if set(curves[k]) != set(index.values()):
            raise ValueError("Missing models")
        representatives = {digest: choices[k][arm] for arm, digest in index.items()}
        for digest, outputs in curves[k].items():
            if set(outputs) != set(req[k]):
                raise ValueError("Missing event")
            for i, value in outputs.items():
                stage = sealed_read(root / k / digest / (content_hash(i) + ".json"))
                if stage["value"] != value or stage["plan"] != content_hash(
                    [pin, representatives[digest], req[k][i]]
                ):
                    raise ValueError("Changed curve")
    return receipt, schema, choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    result = issue(args.root, args.packet, args.fit, args.review, args.workers)
    print(args.root, result["artifact_sha256"])


if __name__ == "__main__":
    main()
