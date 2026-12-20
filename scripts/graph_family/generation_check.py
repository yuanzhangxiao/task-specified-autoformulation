"""Score already frozen decisions on fresh simulator commands, for development only."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from statistics import fmean, median

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts import graph_transfer_check
from scripts.graph_findings import replay
from scripts.graph_release import locks, release
from scripts.orion_grouped import cold
from scripts.orion_probe import fixture

from . import choice, evaluate, fresh, prefix, schedules, search


def generate(system: str, req: dict) -> list[float]:
    """Scoring adapters for the two existing synthetic fixtures."""
    time = req["time"]
    u = next(iter(req["inputs"].values()))
    y0 = next(iter(req["initial"].values()))
    if system == "rotation":
        initial = graph_transfer_check.schedule("rotating", 0)[2]
        initial[0] = y0
        values = replay.piecewise(time, u, initial, graph_transfer_check.normal)
        return values[:, 0].tolist()
    if system == "feedback":
        initial = [0.0, 0.37, -0.21, y0]
        values = replay.piecewise(time, u, initial, lambda z, w: fixture.field(z, w[0]))
        return values[:, 3].tolist()
    raise ValueError("Only development generators are accepted")


def verify(system: str, rows: list[dict]) -> tuple[float, float]:
    """Check the equation and initialization against public training outputs."""
    ys = [np.asarray(next(iter(e["targets"].values()))) for e in rows]
    sigma = float(np.std(np.concatenate(ys)))
    if not sigma > 0:
        raise ValueError("Invalid scale")
    gap = max(
        float(np.max(abs(y - generate(system, inputs(row)))) / sigma)
        for row, y in zip(rows, ys, strict=True)
    )
    if not gap < 1e-6:
        raise ValueError("Generator does not reproduce this public panel")
    return sigma, gap


def policies(decision: dict, index: dict) -> dict:
    """Verify the declared rule against the sealed training-only evidence."""
    fit = decision["fit"]
    if fit["mode"] != "all":
        raise ValueError("Need a full training fit")
    inner = decision["internal"]
    if inner and inner["mode"] != "omissions":
        raise ValueError("Unrecognized training assignment")
    means = inner["means"] if inner else {}
    final = {a: f"{a}-{search.ROUNDS}" for a in search.ARMS}
    variants = {"fixed_budget": ("parent", *final.values()), "depth": prefix.order()}
    valid = {}
    for option, keys in variants.items():
        chosen = choice.rank(fit["means"]["full"], means, keys)
        if chosen != decision["choices"][option]:
            raise ValueError("Different decision procedure")
        for k in chosen["retained"]:
            if index[k] != content_hash(decision["models"][option][k]):
                raise ValueError("Decision refers to an unissued equation")
        valid[option] = chosen
    return {
        "parent": "parent",
        **final,
        "fit_only": valid["fixed_budget"]["complete"],
        "comparison": valid["fixed_budget"]["selected"],
        "depth": valid["depth"]["selected"],
    }


def report(losses: list[dict]) -> dict:
    """A numerical failure leaves the summary loss missing and the count visible."""
    if not losses:
        raise ValueError("Empty evaluation")
    failed = sum("failure" in v for v in losses)
    review = sum(v.get("review", False) for v in losses)
    values = [v["nmse"] for v in losses if "nmse" in v]
    complete = len(values) == len(losses) and not review and not failed
    return {
        "n": len(losses),
        "failed": failed,
        "review": review,
        "mean": fmean(values) if complete else None,
        "median": median(values) if complete else None,
        "worst": max(values) if complete else None,
    }


def compare(rows: dict, keys: dict) -> dict:
    answer = {}
    for label, k in keys.items():
        a = [sample["loss"][k] for sample in rows.values()]
        b = [sample["loss"][keys["fit_only"]] for sample in rows.values()]
        paired = [
            (v["nmse"], w["nmse"])
            for v, w in zip(a, b, strict=True)
            if "nmse" in v and "nmse" in w and not v["review"] and not w["review"]
        ]
        answer[label] = {
            "all": report(a),
            "n_paired": len(paired),
            "won": sum(x < y for x, y in paired),
            "lost": sum(x > y for x, y in paired),
            "by_shape": {
                s: report([v["loss"][k] for v in rows.values() if v["shape"] == s])
                for s in schedules.SHAPES
            },
        }
    return answer


def score(
    root: Path,
    system: str,
    packet: Path,
    design: Path,
    fit: Path,
    issued: Path,
    selected: Path,
) -> dict:
    cold.separate(root, [packet, design, fit, issued, selected])
    spec, receipt, requests = fresh.locked(issued, packet, fit, design)
    decision = sealed_read(selected / "review" / "decision.json")
    # Check the fitted policy replay on exactly this packet, including its full data.
    full = sealed_read(selected / "all-issued" / "issued.json")
    conf = sealed_read(selected / "all-issued" / "plan.json")["config"]
    if (
        full["artifact_sha256"] != decision["fit"]["issued"]
        or conf["training"] != spec["fit"]
        or conf["models"]["full"] != spec["index"]
    ):
        raise ValueError("Unrelated full-data forecast")
    keys = policies(decision, spec["index"])
    bank = sealed_read(design / "schedules.json")["schedules"]
    code = {
        "fresh": fresh.identity(),
        "scoring": {
            p.name: content_hash(p.read_text())
            for p in [
                Path(__file__),
                Path(fixture.__file__),
                Path(graph_transfer_check.__file__),
            ]
        },
    }
    plan = {
        "system": system,
        "issued": receipt["artifact_sha256"],
        "selection": decision["artifact_sha256"],
    }
    with _lock(root):
        pin = locks.pin(root, plan, code)
        _, rows = release.packet(packet)
        scale, gap = verify(system, rows)
        measures = {}
        for i, req in requests.items():
            values = locks.stage(
                root, "response-" + i, pin, partial(generate, system, req)
            )
            loss = {}
            for label in sorted(set(keys.values())):
                forecast = receipt["curves"][spec["index"][label]][i]
                loss[label] = evaluate.one(forecast, np.array(values), scale)
            measures[i] = {
                "shape": bank[int(i)]["shape"],
                "loss": loss,
                "target": values,
            }
        return sealed_write(
            root / "scores.json",
            {
                "plan": pin,
                "decisions": keys,
                "internal_available": decision["choices"]["fixed_budget"][
                    "used_internal"
                ],
                "generator_sd_gap": gap,
                "records": measures,
                "summary": compare(measures, keys),
            },
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("system", choices=["feedback", "rotation"])
    p.add_argument("packet", type=Path)
    for k in ("root", "design", "fit", "issued", "selected"):
        p.add_argument("--" + k, type=Path, required=True)
    result = score(**vars(p.parse_args()))
    print(result["decisions"])
    for k, v in result["summary"].items():
        print(k, v["all"], v["won"], v["lost"])


if __name__ == "__main__":
    main()
