"""Use training-only omissions to select a policy and deploy the complete fit."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release
from scripts.orion_grouped import cold

from . import evaluate, predict, prefix, search


def summary(records: dict, keys: tuple[str, ...]) -> dict:
    """Every plan must cover every event, including unresolved predictions."""
    if not records or any(set(row) != set(keys) for row in records.values()):
        raise ValueError("Missing paired policy")
    result = {}
    for k in keys:
        values = [row[k] for row in records.values()]
        clean = all("failure" not in v and not v["review"] for v in values)
        result[k] = fmean(v["nmse"] for v in values) if clean else None
    return result


def panel(packet: Path, fit: Path, forecast: Path, review: Path | None):
    """Score all available prefixes, never reusing an event as a partial fit."""
    done, schema, models = prefix.locked(forecast, packet, fit, review)
    rows = {e["trajectory_id"]: e for e in release.packet(packet)[1]}
    panels = {}
    keys = tuple(sorted(next(iter(schema["models"].values()))))
    for part, index in schema["models"].items():
        group = part.split("-", 1)[0]
        table = panels.setdefault(group, {})
        resolved = {}
        for arm, digest in index.items():
            if digest not in resolved:
                block = done["curves"][part][digest]
                g = models[part][arm]
                out = {}
                for k, r in block.items():
                    y = np.array(rows[k]["targets"][g["target"]])
                    out[k] = evaluate.one(r, y, g["scales"]["output"])
                resolved[digest] = out
            for k, value in resolved[digest].items():
                event = table.setdefault(k, {})
                if arm in event:
                    raise ValueError("Double counting a held event")
                event[arm] = value
    if not panels or any(set(values) != set(rows) for values in panels.values()):
        raise ValueError("Incomplete event coverage")
    evidence = {
        "mode": schema["mode"],
        "issued": done["artifact_sha256"],
        "means": {k: summary(v, keys) for k, v in panels.items()},
        "details": panels,
    }
    return evidence, models


def rank(fitted: dict, internal: dict, keys: tuple[str, ...]) -> dict:
    """Minimize worst assignment mean if requested. Never drop a forecast request."""
    if (
        not keys
        or len(set(keys)) != len(keys)
        or any(not set(keys) <= set(data) for data in [fitted, *internal.values()])
        or any(
            x is not None and (not math.isfinite(x) or x < 0)
            for data in [fitted, *internal.values()]
            for x in data.values()
        )
    ):
        raise ValueError("Invalid comparison")
    usable = [k for k in keys if fitted[k] is not None]
    complete = min(usable, key=lambda k: fitted[k], default=None)
    if complete is None:
        raise ValueError("No verified full-data fit")

    def choose(losses):
        return min(
            (k for k in usable if losses[k] is not None),
            key=lambda k: (losses[k], fitted[k]),
            default=None,
        )

    by_design = {name: choose(v) for name, v in internal.items()}
    robust = {
        k: None
        if not internal or any(v[k] is None for v in internal.values())
        else max(v[k] for v in internal.values())
        for k in keys
    }
    preferred = choose(robust)
    selected = preferred or complete
    return {
        "complete": complete,
        "by_design": by_design,
        "worst_mean": robust,
        "used_internal": preferred is not None,
        "selected": selected,
        "retained": list(dict.fromkeys([selected, complete])),
    }


def decide(
    packet: Path, root: Path, full: tuple, internal: tuple | None = None
) -> dict:
    """Always fit all rows. Keep both choices on disagreement."""
    cold.separate(root, [packet, *[v for v in (*full, *(internal or ())) if v]])
    fit, models = panel(packet, *full)
    if fit["mode"] != "all":
        raise ValueError("A fit on every training event is mandatory")
    review = panel(packet, *internal)[0] if internal else None
    if review and review["mode"] != "omissions":
        raise ValueError("Only the prespecified internal partitions may select")
    candidates = models["full"]
    final = ("parent", *(f"{a}-{search.ROUNDS}" for a in search.ARMS))
    comparisons = {"fixed_budget": final, "depth": prefix.order()}
    if all(a + "-resolved" in candidates for a in search.ARMS):
        comparisons["resolution"] = ("parent", *(a + "-resolved" for a in search.ARMS))
    choices = {
        name: rank(fit["means"]["full"], review["means"] if review else {}, keys)
        for name, keys in comparisons.items()
    }
    retained = {
        name: {k: candidates[k] for k in row["retained"]}
        for name, row in choices.items()
    }
    code = {
        "prefix": prefix.identity(),
        "evaluate": content_hash(Path(evaluate.__file__).read_text()),
        "choice": content_hash(Path(__file__).read_text()),
    }
    with _lock(root):
        tag = locks.pin(
            root, {"fit": fit["issued"], "internal": review and review["issued"]}, code
        )
        return sealed_write(
            root / "decision.json",
            {
                "plan": tag,
                "fit": fit,
                "internal": review,
                "choices": choices,
                "models": retained,
                "main": "fixed_budget",
                "scientific_assessment": "unresolved",
            },
        )


def forecast(
    decision: dict, requests: list[dict], comparison: str = "fixed_budget"
) -> dict:
    """A request cannot change the model, its coefficients or eligibility."""
    value = decision.copy()
    if value.pop("artifact_sha256", None) != content_hash(value):
        raise ValueError("Changed policy")
    if comparison not in value["choices"] or not requests:
        raise ValueError("Unknown comparison or no requests")
    key = value["choices"][comparison]["selected"]
    g = value["models"][comparison][key]
    return {
        "decision": decision["artifact_sha256"],
        "choice": key,
        "model": content_hash(g),
        "inputs": content_hash(requests),
        "predictions": [predict.forecast(g, e) for e in requests],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("--root", type=Path, required=True)
    for kind in ("full", "internal"):
        p.add_argument(
            "--" + kind,
            nargs=2,
            required=kind == "full",
            type=Path,
            metavar=("FIT", "FORECAST"),
        )
        p.add_argument("--" + kind + "-review", type=Path)
    a = p.parse_args()
    full = (*a.full, a.full_review)
    inner = (*a.internal, a.internal_review) if a.internal else None
    d = decide(a.packet, a.root, full, inner)
    for k, w in d["choices"].items():
        print(k, w["selected"], w["complete"], w["by_design"])


if __name__ == "__main__":
    main()
