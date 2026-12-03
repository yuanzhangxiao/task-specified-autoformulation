"""Choose explicit latent ODEs on training events and freeze before forecasting."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import public_latent_equations as latent
from autoformalism.staged_topology import content_hash
from scripts import run_public_cstr_discovery as scalar

PUBLIC = scalar.PUBLIC.with_name(scalar.PUBLIC.name.replace("_easy_", "_hard_"))
OUTPUT = Path("output/cstr-hard-latent-discovery-v1")
BUDGET = {"max_nfev": 36, "starts": 3}


def _panel(model: dict, rows: list, scale: float) -> dict:
    """Hide later target values during simulation, then score the forecast."""
    target = model["target"]
    panel = {}
    for row in rows:
        event = scalar.inputs(row, target)
        curve = latent.forecast(model, **event)
        prediction = {"time": event["time"], "predictions": {"latent": curve.tolist()}}
        panel[row["id"]] = scalar.score(
            prediction | {"errors": {}}, row["targets"][target], scale
        )
    return panel


def rank(row: dict) -> tuple:
    """Prefer whole events passing every shape check, then lower error and size."""
    scores = row["discovery"]
    return (
        -scores["joint_passes"],
        scores["mean_nmse"],
        len(row["drivers"]),
        row["drivers"],
    )


def _freeze(root: Path, rows: dict, plan: dict) -> dict:
    target = plan["target"]
    split = plan["split"]
    sig = plan["artifact_sha256"]

    def subset(stage: str) -> list:
        return [rows[i] for i in split[stage]]

    def scale(stage: str) -> float:
        return float(
            np.std(np.concatenate([r["targets"][target] for r in subset(stage)]))
        )

    def fit(drivers: tuple, stage: str) -> dict:
        return scalar.checkpoint(
            root,
            f"fit-{stage}-{content_hash(list(drivers))[:16]}",
            sig,
            lambda: latent.fit(subset(stage), target, drivers, **plan["budget"]),
        )

    roster = []
    for source_tuple in plan["families"]:
        drivers = tuple(source_tuple)
        model = fit(drivers, "fit")
        panel = _panel(model, subset("discovery"), scale("fit"))
        roster.append(
            {"drivers": list(drivers), "discovery": scalar.summary(panel, "latent")}
        )
    selected = min(roster, key=rank)
    drivers = tuple(selected["drivers"])
    confirmation = _panel(fit(drivers, "refit"), subset("confirmation"), scale("refit"))
    return {
        "candidates": roster,
        "selected": selected,
        "confirmation": scalar.summary(confirmation, "latent"),
        "confirmation_curves": confirmation,
        "model": fit(drivers, "all"),
        "scale": scale("all"),
    }


def run(root: Path, packet: Path, *, training_only: bool = False) -> dict:
    """Run the scalar reference unchanged and a separate bounded latent search."""
    with _lock(root):
        scalar.run(root / "scalar", packet, training_only=True)
        scalar_plan = sealed_read(root / "scalar" / "plan.json")
        rows = scalar.load_rows(packet, "train")
        target = scalar_plan["target"]
        names = sorted(next(iter(rows.values()))["supplied"])
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "public-latent-discovery-1",
                "target": target,
                "scalar_plan": scalar_plan["artifact_sha256"],
                "split": scalar_plan["split"],
                "budget": BUDGET,
                "families": [list(d) for d in latent.families(names)],
                "family_selection": "shape passes, mean NMSE, latent count, names",
                "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
                "sources": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (Path(__file__), Path(latent.__file__))
                },
            },
        )
        frozen = scalar.checkpoint(
            root, "frozen", plan["artifact_sha256"], lambda: _freeze(root, rows, plan)
        )
        if training_only:
            return {k: frozen[k] for k in ("selected", "confirmation")}
        validation = scalar.load_rows(packet, "val")
        permitted = {i: scalar.inputs(r, target) for i, r in validation.items()}
        model = frozen["model"]
        forecasts = scalar.checkpoint(
            root,
            "forecasts",
            content_hash([model, permitted]),
            lambda: {
                i: latent.forecast(model, **e).tolist() for i, e in permitted.items()
            },
        )
        curves = {
            i: scalar.score(
                {
                    "time": r["time"],
                    "predictions": {"latent": forecasts[i]},
                    "errors": {},
                },
                r["targets"][target],
                frozen["scale"],
            )
            for i, r in validation.items()
        }
        scalar.run(root / "scalar", packet)
        result = scalar.summary(curves, "latent")
        sealed_write(
            root / "evaluation.json",
            {"frozen": content_hash(frozen), "validation": result, "curves": curves},
        )
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--public", type=Path, default=PUBLIC)
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.root, args.public, training_only=args.training_only), indent=2
        )
    )
