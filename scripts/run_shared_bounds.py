"""Replay unrestricted loss and mechanism decisions on frozen training folds."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import (
    conditional_coefficients as coefficients,
)
from scripts import (
    fit_mass,
    nonlinear_cases,
)
from scripts import (
    fit_skip_replay as old,
)
from scripts import (
    flux_certificate as flux,
)
from scripts import (
    recovery_census as census,
)
from scripts import (
    recovery_evidence as evidence,
)
from scripts import (
    shared_response_bound as shared,
)
from scripts.run_public_cstr_discovery import checkpoint

STAGES = ("previous", "projected", "signed", "linked")


def _pad(x: float) -> float:
    if not np.isfinite(x) or x < 0:
        raise ValueError("Invalid error bound")
    return max(0.0, (1 - 1e-9) * x - 1e-9)


def _loss(item: dict) -> dict:
    """Compare unconditional certificates with a separate affine diagnostic."""
    variants, rows, scales = item["variants"], item["rows"], item["scales"]
    prior = old._bounds(variants, rows, scales, [(None, None)])["laws"][0]["bounds"]
    bounds, diagnostics = [], []
    for v, b in zip(variants, prior, strict=True):
        spec = v["spec"]
        names = coefficients.choose(spec, v["free"])
        trial = coefficients.profile(spec, rows, scales, v["substeps"], names)
        if not np.isclose(trial["before"], v["before"], rtol=1e-8, atol=1e-10):
            raise ValueError("Changed starting forecast")
        diagnostics.append(
            trial | {"id": v["id"], "linear": names, "free": len(v["free"])}
        )
        projection = shared.independent(
            shared.prepare(spec, rows, scales), len(rows) * len(scales)
        )
        signed = flux.prepare(spec, rows, scales).bound()
        value = max(b["floor"], _pad(projection), _pad(signed))
        if value > trial["loss"]:
            raise ValueError("Conditional fit violates unrestricted certificate")
        bounds.append(
            b
            | {
                "previous": b["floor"],
                "projection": projection,
                "flux": signed,
                "floor": value,
            }
        )
    before, after, calls = (
        np.array([v[k] for v in variants]) for k in ("before", "after", "calls")
    )
    validated = old.loss_replay(
        before, bounds, after, calls, labels=[v["truth"] for v in variants]
    )
    return validated | {"bounds": bounds, "diagnostics": diagnostics}


def _limits(item: dict, assessment: list[dict]) -> list[dict]:
    """Compute likelihood limits before requesting any recovery forecast."""
    variants, rows, scales = item["variants"], item["rows"], item["scales"]
    laws = list(dict.fromkeys((sd, length) for sd, length, _ in evidence.GRID))
    prior = old._bounds(variants, assessment, scales, laws)["laws"]
    for j, v in enumerate(variants):
        bound = flux.prepare(v["spec"], assessment, scales)
        b = shared.prepare(v["spec"], assessment, scales)
        ab = shared.prepare(v["spec"], rows + assessment, scales, n_fit=len(rows))
        # A single parameter vector and a common solver for A and B. Cover both
        # a protected improvement and fallback to the precommitted start.
        cap = v["before"] * (1 + 1e-8) + 1e-10
        values = {}
        for law in prior:
            length, sd = law["length"], law["sd"]
            if length not in values:
                values[length] = (
                    shared.independent(
                        b, len(assessment) * len(scales), length=length, assessment=True
                    ),
                    bound.bound(sd=1.0, length=length),
                    shared.linked(ab, len(rows) * len(scales), cap, length),
                )
            rec = law["bounds"][j]
            floor = rec["floor"]
            rec["previous"] = floor
            for stage, x in zip(STAGES[1:], values[length], strict=True):
                floor = max(floor, _pad(x / sd**2))
                rec[stage] = floor
    return prior


def indistinguishable(pred: dict) -> list[dict]:
    """Find opposite mechanism labels with exactly equal assessment forecasts.

    An exhaustive, after-the-fact audit. No such information enters a skip.
    """
    classes = {}
    rows = pred["rows"]
    for j, events in enumerate(pred["predictions"]):
        key = tuple((np.asarray(e, dtype=float)[1:] + 0.0).tobytes() for e in events)
        classes.setdefault(key, []).append(j)
    audit = []
    for i, _ in enumerate(pred["claims"]):
        mixed = [
            g for g in classes.values() if len({rows[j]["truth"][i] for j in g}) > 1
        ]
        audit.append(
            {
                "classes": len(mixed),
                "slots": sum(map(len, mixed)),
                "example": [
                    next(j for j in mixed[0] if rows[j]["truth"][i] == v)
                    for v in (False, True)
                ]
                if mixed
                else [],
            }
        )
    return audit


def _compare(pred: dict, assessment: list, limits: list) -> dict:
    """Evaluate exactly the same posterior using all variants to check skips."""
    times, errors = old._block(assessment, pred)
    labels = np.asarray([r["truth"] for r in pred["rows"]], bool)
    calls = [r["calls"] for r in pred["rows"][1::2]]
    grid = []
    for law in limits:
        sd, length = law["sd"], law["length"]
        ll = evidence._law(times, errors, sd, length).sum(axis=1)
        for weighting in ("pattern", "candidate"):
            prior = evidence._prior(labels[::2], weighting)
            record = {"prior": weighting, "sd": sd, "length": length}
            for stage in STAGES:
                ceilings = -0.5 * np.array([x[stage] for x in law["bounds"]])
                result = fit_mass.assess(
                    ll[::2],
                    ceilings,
                    prior,
                    labels[::2],
                    lambda k, scores=ll: (scores[2 * k + 1], labels[2 * k + 1]),
                    old.EPSILON,
                )
                if np.any(ll > np.repeat(ceilings, 2)):
                    raise ValueError("Exhaustive likelihood violates ceiling")
                record[stage] = fit_mass.verify(result, prior, ll, labels)
            grid.append(record)
    common = {
        stage: sorted(set.intersection(*(set(x[stage]["skipped"]) for x in grid)))
        for stage in STAGES
    }
    return {
        "common": common,
        "scenarios": grid,
        "calls": calls,
        "claims": pred["claims"],
        "saved": {k: sum(calls[i] for i in skipped) for k, skipped in common.items()},
    }


def _assessment(case, fitted, pools, label, source, previous, reference):
    _, assessment, record = census.joint.pilot.archive(previous, source, label)
    if (
        record["choice"] != case["prior"]
        or record["fitting"] != case["inputs"]
        or [r["trajectory_id"] for r in assessment] != case["inputs"]["omitted"]
    ):
        raise ValueError("Changed training split")
    limits = _limits(fitted, assessment)
    masked = [census.joint.integrated_forecast.inputs(r) for r in assessment]
    pred = evidence.forecast(case, pools, masked)
    if reference["records"] != [
        v | {"error": r["error"]}
        for v, r in zip(pred["rows"], reference["records"], strict=True)
    ] or [r["id"] for r in pred["rows"][::2]] != [v["id"] for v in fitted["variants"]]:
        raise ValueError("Changed forecast oracle")
    result = _compare(pred, assessment, limits)
    audit = []
    for s in result["scenarios"]:
        prior = next(
            g
            for g in reference["grid"]
            if (g["prior"], g["sd"], g["correlation"])
            == (s["prior"], s["sd"], s["length"])
        )
        if s["prior"] == "candidate" and not np.allclose(
            prior["all"], s["linked"]["p_full"], rtol=1e-9, atol=1e-10
        ):
            raise ValueError("Changed archived posterior")
        audit.append(prior["scale_warning"])
    return result | {
        "limits": limits,
        "scale_warnings": sum(audit),
        "untested": pred["untested"],
        "equal_forecasts": indistinguishable(pred),
        "inputs": {
            k: [min(v), max(v)]
            for k in assessment[0]["inputs"]
            for v in [[x for r in assessment for x in r["inputs"][k]]]
        },
    }


def run(
    root: Path, *, archive: Path, source: Path, orion: Path, previous: Path
) -> dict:
    """Seal the fitting side before evaluating distinct, omitted training events."""
    inputs = nonlinear_cases.load(archive, source, orion, previous)
    files = [
        __file__,
        checkpoint.__code__.co_filename,
        *(
            m.__file__
            for m in (
                old,
                old.history_certificate,
                old.joint_affine_bound,
                old.specification_contrast,
                fit_mass,
                nonlinear_cases,
                flux,
                shared,
                coefficients,
                evidence,
                census.joint.pilot,
            )
        ),
    ]
    plan = sealed_write(
        root / "plan.json",
        {
            "training_only": True,
            "archive": old.FITS,
            "assessment": old.REFERENCE,
            "code": {Path(f).name: content_hash(Path(f).read_text()) for f in files},
            "implementation": census.implementation(),
            "inventory": content_hash(inputs),
            "settings": list(map(list, evidence.GRID)),
            "tolerance": old.EPSILON,
            "stages": list(STAGES),
        },
    )
    key = plan["artifact_sha256"]
    training = {}
    for name, item in inputs.items():
        if item["variants"]:
            fit = checkpoint(root, name + "/fitting", key, partial(_loss, item))
            training[name] = fit
            print(name, "loss", len(fit["skipped"]), flush=True)
        else:
            training[name] = {"reason": item["reason"]}
    seal = sealed_write(root / "fitting.json", {"plan": key, "loss": training})
    cases = census.inventory(source, orion, previous)
    pools, reference = old.load(archive, cases)
    posteriors = {}
    for name, item in inputs.items():
        if not item["variants"]:
            continue
        compute = partial(
            _assessment,
            cases[name],
            item,
            pools[name],
            name,
            source,
            previous,
            reference[name],
        )
        result = checkpoint(root, name + "/evidence", seal["artifact_sha256"], compute)
        posteriors[name] = result
        print(name, "skipped", *[len(result["common"][k]) for k in STAGES], flush=True)
    return sealed_write(
        root / "results.json",
        {"fitting": seal["artifact_sha256"], "posterior": posteriors},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "archive", "source", "orion", "previous"):
        cli.add_argument("--" + field, type=Path, required=True)
    args = cli.parse_args()
    with _lock(args.root):
        print(run(**vars(args))["artifact_sha256"])
