"""Secondary analysis of the level of support from one fixed sensor experiment."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.verification_feedback.revise import record

from . import (
    archive,
    assurance,
    budget_study,
    decision,
    grid_study,
    nested,
    reconstruction_study,
    report,
    rivals,
    simulation,
    study,
)
from .geometry import Instrument, Panel, Space

DRAWS = 16_384
RISK = 0.01
SEED = 93_053_847
RATE_PLAN = "405949e75500c65ff349bd3a5d80eeeaff86d62cfe3d729a72cbe75f571ed0e2"


def _extra(d: dict, planned: dict) -> tuple[dict[str, np.ndarray], ...]:
    if d[ids.DIGEST] != planned["reference"]:
        raise ValueError("Mismatched public information")
    terms, features = reconstruction_study._features(d)
    if planned["features"] != features:
        raise ValueError("Mismatched public transformations")
    signals = rivals.expand(np.array(d["proxy"]), d["lengths"])
    rates = {
        f"rate_{j}_{mode}": v for (j, mode, lag), v in sorted(terms.items()) if lag == 1
    }
    return signals, rates


def questions(
    original: Panel, terms: tuple[dict[str, np.ndarray], ...], indices: list[int]
) -> nested.Claims:
    groups = tuple(
        tuple(Space.affine(name, x[indices]) for name, x in group.items())
        for group in terms
    )
    return nested.tracking(original.spaces[0], (original.spaces[1:], *groups))


def _fixed(
    claims: nested.Claims, prior, mean, sd: float, rule, seed: list[int], count: int
) -> dict:
    """Paired evaluation. Level j can pass only if all earlier levels pass."""
    rng = np.random.default_rng(seed)
    k = len(claims.groups)
    successes = np.zeros(k, dtype=int)
    one = []
    for start in range(0, DRAWS, 1024):
        n = min(DRAWS - start, 1024)
        y = mean + sd * rng.standard_normal((n, len(mean)))
        depth, receipts = claims.evaluate(prior, y, sd, rule)
        successes += (depth[:, None] >= np.arange(1, k + 1)).sum(axis=0)
        if start == 0:
            one = receipts
    return {
        "n": DRAWS,
        "seed": seed,
        "first": one,
        "survival": [
            {
                "pass": int(h),
                "interval": budget_study.interval(
                    int(h), DRAWS, RISK / (2 * k * count)
                ),
            }
            for h in successes
        ],
    }


def _one(
    d: dict, planned: dict, clean: dict, audits: dict, prediction: dict, count: int
) -> dict:
    scale = clean["unit"]
    obs = np.asarray(next(iter(audits.values()))["observations"][clean["sensor"]])
    config = simulation.Experiment()
    rule = replace(config.rule(count, scale), contamination=0.0)
    instrument = Instrument(scale * config.sd)
    extra = _extra(d, planned)
    groups = d["sampling"]
    summary = {}
    for key, ix in (
        ("grid", groups["complete"]),
        ("panel", groups["assessment"]["2"]["indices"]),
    ):
        original, _ = archive.assessment_data(d, audits, "refined", ix)
        claims = questions(original, extra, ix)
        summary[key] = [decision.clean(p, obs[ix], rule) for p in claims.panels]
    # Only the original two prespecified measurement times receive noisy data.
    ix = groups["assessment"]["2"]["indices"]
    _, (panel, prior, _, truth) = study._check(
        d, audits, obs, scale, ix, "refined", config, count
    )
    claims = questions(panel, extra, ix)
    first = claims.panels[0]
    bound = assurance.bracket(
        first, prior, truth, instrument, rule, config.power_goal, 128
    )
    result = {
        "sensor": clean["sensor"],
        "scale": scale,
        "pilot_size": clean["pilot_n"],
        "positions": len(ix),
        "tracking": bound,
        "clean": summary,
    }
    options = prediction.get("adequate", {}).get("nominal", [])
    if not options:
        return result | {"decision": "no_budget"}
    repeats = min(options)
    s = instrument.effective(repeats)
    seed = [SEED, int(d[ids.DIGEST][:16], 16)]
    return result | {
        "decision": "evaluated",
        "repeats": repeats,
        "simulation": _fixed(claims, prior, truth, s, rule, seed, count),
    }


def run(source: Path, root: Path, verify: bool = False) -> str:
    archive.disjoint(source, root)
    pins = report.release()
    out, rosters = root / "nested", root / "reconstruction"
    plan = ids.read(rosters / "plan.json", RATE_PLAN)
    if plan["method"] != reconstruction_study._source():
        raise ValueError("New operation")
    pilot = ids.read(root / "planning/predictions.json", pins["PREDICTIVE"])
    if set(plan["cases"]) != set(pilot["cases"]):
        raise ValueError("Unmatched roster")
    header = {
        "original": pins["RESULTS"],
        "pilot": pins["PREDICTIVE"],
        "rates": RATE_PLAN,
        "files": {
            Path(f).name: ids.sha(Path(f))
            for f in (
                __file__,
                nested.__file__,
                rivals.__file__,
                budget_study.__file__,
            )
        },
        "seed": SEED,
        "n": DRAWS,
        "simulation_error": RISK,
    }
    with _lock(out):
        pin = record(out, "plan", header, verify)
        manifest = {}
        for key, system, main, d, details in grid_study.records(
            source, root / "replay", pins["RESULTS"], reverse=verify
        ):
            folder = out / "cases" / key
            row = {
                "system": system,
                "main": main[ids.DIGEST],
                "status": main["status"],
                "plan": pin,
            }
            f = folder / "outcome.json"
            if f.exists() and not verify:
                old = ids.read(f, read_json(f)[ids.DIGEST])
                if any(old[k] != v for k, v in row.items()):
                    raise ValueError("Different nested experiment")
                row = old
                manifest[key] = old[ids.DIGEST]
            else:
                if details:
                    _, clean, audits, _ = details
                    rates = ids.read(
                        rosters / "cases" / key / "plan.json", plan["cases"][key]
                    )
                    future = ids.read(
                        root / "planning/cases" / key / "prediction.json",
                        pilot["cases"][key],
                    )
                    row.update(
                        _one(d, rates, clean, audits, future, len(plan["cases"]))
                    )
                manifest[key] = record(folder, "outcome", row, verify)
            if row.get("decision") == "evaluated":
                b = row["tracking"]
                print(
                    system,
                    b["first_possible"],
                    b["first_sufficient"],
                    row["repeats"],
                    [s["pass"] for s in row["simulation"]["survival"]],
                    flush=True,
                )
        if set(manifest) != set(plan["cases"]):
            raise ValueError("Incomplete roster")
        return record(out, "manifest", {"plan": pin, "cases": manifest}, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
