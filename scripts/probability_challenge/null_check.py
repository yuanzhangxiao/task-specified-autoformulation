"""Audit null frequency conditional on frozen fits, schedules and reference grids."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.constructed_assessment import contrasts, task
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.ordered_assessment import geometry, storage
from scripts.probabilistic_assessment import posterior as post
from scripts.probabilistic_assessment import reserve, sequential, study
from scripts.probabilistic_assessment.__main__ import bind

REPEATS = 32


def classify(t, f, cfg, b):
    """Project a fresh noise draw using the same rank and likelihood implementation."""
    key = cfg["primary"]
    g = f.law.geometry
    rank = contrasts.assess(
        g, b, {key: f.law.menus[key]}, cfg, storage.stream(cfg, "null", t.design_id)
    )[key]
    if rank.get("reason"):
        raise ArithmeticError("Expected active models and matched observations")
    evidence = []
    for matrix, axes in zip(g.basis(), f.axes, strict=True):
        e = post.Energy.measure(matrix @ b, axes.vectors)
        parts = post.components(e, t.d.sd, f.prior.scale, f.prior.delta)
        evidence.append(
            post.combine(parts, post.REFERENCE, post.FRACTION).log_bf if e.n else None
        )
    joint = sequential.update(
        f.prior,
        cfg["alpha"],
        f.training,
        evidence,
        geometry.build(t.d.a, t.d.query).dimensions,
        g.dimensions,
    )
    combined = reserve.combine(rank, joint, cfg["size"])
    return [rank["depth"], joint["depth"], combined["depth"]]


def _one(args):
    key, packet, observed, forecast_record, expected, output, pin, repeats = args

    def trial():
        cfg = task.settings()
        t, f = study._forecast(packet, cfg)
        if content_hash(f.record()) != content_hash(forecast_record):
            raise ValueError("Different fitted models")
        b = t.outcome(observed)
        actual = classify(t, f, cfg, b)
        if actual != expected:
            raise ValueError("Does not reproduce original decision")
        # Under N the common means cancel. Draw independent standard normal
        # errors in the full unprojected measurement space, then project.
        gen = storage.stream(cfg, "audit-independent-error-draws-v1", key)
        sims = [
            classify(t, f, cfg, gen.standard_normal(len(b))) for _ in range(repeats)
        ]
        return {"original": actual, "draws": sims}

    return locks.stage(output, key, content_hash([key, pin]), trial)


def run(
    folder: Path, receipt: str, output: Path, workers: int = 1, repeats: int = REPEATS
):
    """Open only an already scored study. Restrict to N with contrast support."""
    if type(repeats) is not int or not 1 <= repeats <= REPEATS:
        raise ValueError("Invalid audit count")
    rec = storage.read(folder / "score.json", receipt)
    measured = storage.read(folder / "assess.json", rec["parent"])
    issued = storage.read(folder / "issue.json", measured["parent"])
    data = folder / "public-experiment"
    fits = folder / "fits"
    labels = storage.read(data / "truth.json", rec["labels"])
    manifest = study.manifest(data, issued["manifest"])
    bank = storage.read(fits / "bank.json", issued["bank"])
    index = storage.read(fits / "results.json", measured["independent"])
    link = ids.read(fits / "release.json", index["plan"])
    if link["bank"] != issued["bank"]:
        raise ValueError("Different model bank")
    obs = storage.read(data / "b.json", link["outcomes"])
    original = study.decisions(fits, measured["independent"])
    joint = storage.read(folder / "joint.json", measured["registered"])
    held = storage.read(folder / "reserve.json", measured["reserve"])
    with _lock(output):
        cfg = {
            "receipt": receipt,
            "repeats": repeats,
            "audit_code": ids.sha(Path(__file__)),
        }
        pin = bind(
            output, task.settings(), cfg, extra=("study", "sequential", "reserve")
        )
        dest = output / "cases"
        dest.mkdir(exist_ok=True)
        args = []
        for key, t in sorted(labels.items()):
            if t["class"] != "N" or not t["x"][0]:
                continue
            pub = storage.read(data / "public" / (key + ".json"), manifest[key])
            rec = storage.read(fits / "issued" / (key + ".json"), bank["rows"][key])
            expect = [
                original[key]["protected_ranks"]["depth"],
                joint[key]["depth"],
                held[key]["depth"],
            ]
            args.append((key, pub, obs[key], rec["value"], expect, dest, pin, repeats))
        if not args:
            raise ValueError("Empty audit")
        rows = storage.parallel(_one, args, workers)
        a = np.array([r["draws"] for r in rows]) > 0
        base = np.array([r["original"] for r in rows]) > 0
        rates = a.mean(axis=1)
        summary = {
            "order": ["independent", "likelihood", "reserve"],
            "designs": len(args),
            "draws_per_design": repeats,
            "total": len(rows) * repeats,
            "before": base.sum(axis=0).tolist(),
            "alarms": a.sum(axis=(0, 1)).tolist(),
            "rates": rates.mean(axis=0).tolist(),
            "conditional_standard_errors": (
                np.sqrt(np.sum(rates * (1 - rates), axis=0) / (repeats - 1)) / len(rows)
            ).tolist()
            if repeats > 1
            else None,
        }
        return {"summary": storage.export(output / "summary.json", summary), **summary}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--receipt", required=True)
    p.add_argument("--workers", type=int, default=1)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
