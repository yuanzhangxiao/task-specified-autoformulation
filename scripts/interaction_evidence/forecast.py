"""Score frozen training choices on independent simulated schedules."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.curve_families import (
    arity,
    grammar,
    positive,
    search,
    subset_trial,
    subsets,
)
from scripts.graph_release import locks
from scripts.shape_screen.review import summary

from . import selection, transfer

EVENTS = 24
METHODS = ("exhaustive", "greedy")


def similarity(slots: dict, forms: list[str], truth: str) -> dict:
    """Check all bindings against a known shape using 192 independent arguments."""
    target = {"family": truth, "arguments": list(slots), "scale": 3}
    pool = search.menu(slots, tuple(forms))
    if not pool:
        return {"match": False, "bindings": 0, "closest": None}
    actual, *options = arity._probes(list(slots), [target, *pool.values()])
    width = np.linalg.norm(actual)
    if width < 1e-13:
        raise ValueError("Degenerate reference law")
    errors = []
    for x in options:
        distance = 1.0
        if np.linalg.norm(x) > 1e-13:
            distance = np.linalg.norm(actual - (x @ actual) / (x @ x) * x) / width
        errors.append(float(distance))
    best = int(np.argmin(errors))
    return {
        "match": errors[best] <= 1e-10,
        "relative_error": errors[best],
        "bindings": len(options),
        "closest": list(pool.values())[best],
    }


def oracle(box: dict, truth: str, events: list) -> dict:
    """One correct additional input family. Estimate every gain on training rows."""
    case = box["case"]
    names = tuple(case["contract"]["external_inputs"])
    expr = grammar.bind(
        grammar.compile_shape(truth), 3, *(box["slots"][k]["text"] for k in names)
    )
    a, b = subsets.design(
        case["rows"], case["target"], names, (expr,), positive.RATE, box["scale"]
    )
    coef = np.linalg.lstsq(a, b, rcond=None)[0]
    spec = subset_trial._model(
        case, list(case["spec"]["formula"]["parameters"]), [expr], coef.tolist()
    )
    return {
        "training": positive.score(spec, case["rows"], box["scale"]),
        "fresh": positive.score(spec, events, box["scale"]),
        "coefficients": coef.tolist(),
    }


def read_choices(root: Path, code: dict) -> tuple[dict, dict]:
    """Check *all* replication and choice receipts before generating new events."""
    idx, config = summary(root, "selection")
    saved = sealed_read(root / "selection" / "plan.json")
    if saved["code"] != code or config != {
        "batches": locks.plain(selection.batches(root))
    }:
        raise ValueError("Stale training decisions")
    expected = {
        f"r{j}-{i:02d}" for j in range(len(transfer.SHIFTS)) for i in range(transfer.N)
    }
    if set(idx["cases"]) != expected:
        raise ValueError("Incomplete training study")
    ready = {}
    for tag, entry in idx["cases"].items():
        v = sealed_read(root / "selection" / tag / "result.json")
        i, j = entry["case"], entry["round"]
        samples = config["batches"][str(j)]["subjects"]
        if (
            tag != f"r{j}-{i:02d}"
            or v["artifact_sha256"] != entry["result"]
            or v["plan"] != entry["key"]
            or v["plan"]
            != content_hash([idx["plan"], j, i, samples[i], entry["ideas"]])
            or entry["ideas"]
            != {
                "surface": samples[i]["surface"]["forms"],
                "catalog": samples[i]["catalog"]["forms"],
                "reassigned": samples[i - 1]["surface"]["forms"],
            }
        ):
            raise ValueError("Changed replication or donor")
        ready[tag] = entry | {"chosen": v["value"]}
    return idx, ready


def score_case(i: int, cases: list[dict]) -> dict:
    """Share a fresh draw across methods. No refitting on this draw."""
    box = transfer.training(i)
    truth = transfer.formula(i)
    events, _ = transfer.simulate(i, transfer.FRESH, EVENTS)
    controls = oracle(box, truth, events)
    out = []
    for trial in cases:
        choices = trial["chosen"]
        if choices["scale"] != box["scale"] or trial["case"] != i:
            raise ValueError("Training scale or assignment changed")
        arms = {}
        for arm, decision in choices["arms"].items():
            modes = {}
            for method in METHODS:
                spec = decision[method]["model"]
                fresh = positive.score(spec, events, box["scale"])
                if not np.isfinite(fresh) or fresh < 0:
                    raise ValueError("Nonfinite simulated forecast")
                modes[method] = {
                    "training": decision[method]["training"][-1],
                    "fresh": fresh,
                    "terms": decision[method]["terms"],
                }
            arms[arm] = modes | {
                "bindings": decision["bindings"],
                "supports": decision["supports"],
            }
        suggestions = {}
        for source, forms in trial["ideas"].items():
            suggestions[source] = {
                "forms": forms,
                "match": similarity(box["slots"], forms, truth),
                "novelty": arity.compare(box["slots"], forms, [])["counts"],
            }
        out.append({"round": trial["round"], "ideas": suggestions, "arms": arms})
    return {
        "case": i,
        "truth": truth,
        "oracle": controls,
        "schedules": content_hash(events),
        "rows": out,
    }


def assess(root: Path):
    code = selection.identity()
    index, ready = read_choices(root, code)
    folder = root / "forecast"
    with _lock(folder):
        pin = locks.pin(
            folder,
            {
                "study": index["artifact_sha256"],
                "events": EVENTS,
                "seed": transfer.FRESH,
            },
            {"previous": code, "driver": content_hash(Path(__file__).read_text())},
        )
        data = []
        for i in range(transfer.N):
            group = [ready[f"r{j}-{i:02d}"] for j in range(len(transfer.SHIFTS))]
            trial = locks.stage(
                folder, f"law-{i:02d}", pin, partial(score_case, i, group)
            )
            print(i, trial["oracle"]["fresh"], flush=True)
            data.append(trial)
        return sealed_write(folder / "summary.json", {"plan": pin, "cases": data})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    print(assess(**vars(cli.parse_args()))["artifact_sha256"])
