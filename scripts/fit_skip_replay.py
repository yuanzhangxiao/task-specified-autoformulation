"""Audit training-loss and posterior skips against a sealed protected refit census."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import (
    fit_mass,
    history_certificate,
    joint_affine_bound,
    matched_locks,
    specification_contrast,
)
from scripts import (
    recovery_census as census,
)
from scripts import (
    recovery_evidence as evidence,
)
from scripts.run_public_cstr_discovery import checkpoint

# The identifiers pin an older research archive. This is a read-only comparison
# against historical candidates, with a separately versioned replay implementation.
FITS = "94e02a9ccacddc3690cb994eb781db0fca1d1b01cad92bcdfb6f49dfb37a61df"
REFERENCE = "198feb3c7712bfcab201486590e88e550afe0de6f553688ff7e0dd8a648b9539"
EPSILON = 0.01
PAD = 1e-9


def load(root: Path, cases: dict) -> tuple[dict, dict]:
    """Require the exact old fitting lock, banks, sources and evaluation."""
    lock = sealed_read(root / "fits/locked.json")
    plan = sealed_read(root / "fits/plan.json")
    score = sealed_read(root / "verified/results.json")
    audit = sealed_read(root / "verified/plan.json")
    if not (
        lock["artifact_sha256"] == FITS == audit["fits"]
        and plan["artifact_sha256"] == lock["plan"]
        and plan["inputs"] == content_hash(cases)
        and plan["training_only"]
        and audit["training_only"]
        and cases.keys() == lock["choices"].keys() == score["folds"].keys()
        and score["artifact_sha256"] == REFERENCE
        and score["plan"] == audit["artifact_sha256"]
    ):
        raise ValueError("Incorrect recovery census or assessment")
    pools = {}
    for label, case in cases.items():
        pools[label] = []
        for j, (starting, checksum) in enumerate(
            zip(case["roots"], lock["choices"][label], strict=True)
        ):
            a = sealed_read(root / "fits" / label / str(j) / "pool.json")
            if (
                a["artifact_sha256"] != checksum
                or a["plan"] != lock["plan"]
                or a["label"] != label
                or a["names"] != starting["names"]
                or a["model"] != starting["model"]["artifact_sha256"]
            ):
                raise ValueError("Wrong comparison")
            pools[label].append(a)
    return pools, score["folds"]


def _bounds(variants: list[dict], rows: list[dict], scales: dict, laws: list) -> dict:
    """Build bounds from equations and observed rows, with no fitted rival scores."""
    prepared = [history_certificate.prepare(v["spec"], rows, scales) for v in variants]
    output = []
    for sd, length in laws:
        values = []
        args = {"sd": sd, "length": length}
        for v, ready in zip(variants, prepared, strict=True):
            history = ready.bound(**args)
            joint = joint_affine_bound.loss_bound(v["spec"], rows, scales, **args)
            # Same target errors may contribute to both proofs.
            lower = max(history["lower"], joint)
            values.append(
                history | {"joint": joint, "floor": max(0.0, lower * (1 - PAD) - PAD)}
            )
        output.append({"sd": sd, "length": length, "bounds": values})
    return {"laws": output}


def loss_replay(
    before: np.ndarray,
    bounds: list[dict],
    after: np.ndarray,
    calls: np.ndarray,
    *,
    labels: list[list[bool]],
) -> dict:
    """Check a global minimum and, separately, one minimum per initial pattern."""
    if (
        not bounds
        or len(labels) != len(bounds)
        or any(x.shape != (len(bounds),) for x in [before, after, calls])
        or not np.isfinite([before, calls]).all()
        or (calls < 0).any()
    ):
        raise ValueError("Need verified finite starting and final errors")
    floor = np.array([x["floor"] for x in bounds])
    threshold = float(before.min())
    skip = floor > threshold + PAD
    simple = np.array([x["identical"] for x in bounds]) * (1 - PAD) - PAD
    _, groups = np.unique(labels, axis=0, return_inverse=True)
    groups = groups.ravel()
    local = np.full(groups.max() + 1, np.inf)
    np.minimum.at(local, groups, before)
    within = floor > local[groups] + PAD
    # Only now inspect recovered loss and the optimizer charges.
    if (
        not np.isfinite([floor, simple, after]).all()
        or (after > before).any()
        or (simple > floor).any()
        or (floor < 0).any()
        or (floor > after).any()
        or skip.all()
        or (skip & (after == after.min())).any()
    ):
        raise ValueError("Loss certificate failed")
    for group in range(len(local)):
        mask = groups == group
        if np.any(within[mask] & (after[mask] == after[mask].min())):
            raise ValueError("Within-pattern winner skipped")
    return {
        "start": threshold,
        "winner": float(after.min()),
        "before": before.tolist(),
        "after": after.tolist(),
        "floor": floor.tolist(),
        "skipped": np.flatnonzero(skip).tolist(),
        "history_only": int((simple > threshold + PAD).sum()),
        "within_pattern": np.flatnonzero(within).tolist(),
        "calls": int(calls.sum()),
        "saved": int(calls[skip].sum()),
    }


def _loss(case, pools, source, label):
    first = case["roots"][0]["model"]
    cov = sealed_read(source / label / "coverage.json")
    contract, rows = matched_locks._input(
        label.split("/")[0], case["inputs"], cov["screen"]
    )
    if contract != first["contract"] or set(case["inputs"]["events"]) & set(
        case["inputs"]["omitted"]
    ):
        raise ValueError("Fitting panel changed")
    variants = [v for a in pools for v in a["bank"]["variants"]]
    bounds = _bounds(variants, rows, first["fit"]["scales"], [(None, None)])["laws"][0][
        "bounds"
    ]
    refits = [r for p in pools for r in p["recovery"]]
    before = np.array([r["before_nmse"] for r in refits])
    after = np.array(
        [r["after_nmse"] if r["spec"] else r["before_nmse"] for r in refits]
    )
    calls = np.array([r["calls"] for r in refits])
    replay = loss_replay(
        before, bounds, after, calls, labels=[v["truth"] for v in variants]
    )
    return replay | {
        "variants": len(variants),
        "bounds": bounds,
        "counts_by_start": [len(p["recovery"]) for p in pools],
    }


def _block(rows, pred):
    scales = np.array([pred["scales"][k] for k in pred["targets"]])
    errors = []
    for r, values in zip(rows, zip(*pred["predictions"], strict=True), strict=True):
        obs = np.column_stack([r["targets"][k] for k in pred["targets"]])
        errors.append(
            ((np.asarray(values)[:, 1:] - obs[None, 1:]) / scales).transpose(1, 2, 0)
        )
    return [np.asarray(r["time"]) for r in rows], errors


def _posteriors(pred, rows, variants, reference):
    """Emulate on-demand fits on a frozen roster. B cannot affect any fit."""
    laws = list(dict.fromkeys((sd, length) for sd, length, _ in evidence.GRID))
    bounds = _bounds(variants, rows, pred["scales"], laws)
    prior_labels = np.array([v["truth"] for v in variants], bool)
    labels = np.array([v["truth"] for v in pred["rows"]], bool)
    if not np.array_equal(labels[::2], prior_labels):
        raise ValueError("Changed initial labels")
    times, errors = _block(rows, pred)
    scenarios = []
    for setting in bounds["laws"]:
        sd, length = setting["sd"], setting["length"]
        limits = -0.5 * np.array([r["floor"] for r in setting["bounds"]])
        # Scores are precomputed here for retrospective verification only.
        # The scanner receives starts and an indexed oracle for queried fits.
        ll = evidence._law(times, errors, sd, length).sum(axis=1)
        for prior in ("pattern", "candidate"):
            log_prior = evidence._prior(prior_labels, prior)
            record = fit_mass.assess(
                ll[::2],
                limits,
                log_prior,
                prior_labels,
                lambda j, scores=ll: (scores[2 * j + 1], labels[2 * j + 1]),
                EPSILON,
            )
            if np.any(ll > np.repeat(limits, 2)):
                raise ValueError("Unseen fit violated the likelihood bound")
            checked = fit_mass.verify(record, log_prior, ll, labels)
            old = fit_mass.scan(
                ll[::2], np.zeros_like(limits), log_prior, ll[1::2].__getitem__, EPSILON
            )
            original = next(
                g
                for g in reference["grid"]
                if (g["sd"], g["correlation"], g["prior"]) == (sd, length, prior)
            )
            if (
                prior == "candidate" or np.array_equal(prior_labels, labels[1::2])
            ) and not np.allclose(
                checked["p_full"], original["all"], rtol=1e-9, atol=1e-10
            ):
                raise ValueError("Full probability changed")
            scenarios.append(
                checked
                | {
                    "sd": sd,
                    "length": length,
                    "prior": prior,
                    "baseline_skipped": old["skipped"],
                }
            )
    common = set.intersection(*(set(d["skipped"]) for d in scenarios))
    return {
        "scenarios": scenarios,
        "common": sorted(common),
        "laws": bounds["laws"],
        "labels_changed": int(np.any(prior_labels != labels[1::2], axis=1).sum()),
    }


def _audit(case, pools, label, source, prior, ref):
    _, rows, record = census.joint.pilot.archive(prior, source, label)
    if (
        record["choice"] != case["prior"]
        or case["inputs"] != record["fitting"]
        or [e["trajectory_id"] for e in rows] != case["inputs"]["omitted"]
    ):
        raise ValueError("Changed evaluation panel")
    variants = [v for a in pools for v in a["bank"]["variants"]]
    masked = [census.joint.integrated_forecast.inputs(r) for r in rows]
    pred = evidence.forecast(case, pools, masked)
    if ref["records"] != [
        v | {"error": r["error"]}
        for v, r in zip(pred["rows"], ref["records"], strict=True)
    ]:
        raise ValueError("Replay differs from archived census")
    result = _posteriors(pred, rows, variants, ref)
    calls = [r["calls"] for r in pred["rows"][1::2]]
    return result | {
        "claims": pred["claims"],
        "calls": calls,
        "saved": sum(calls[i] for i in result["common"]),
    }


def run(
    root: Path, *, archive: Path, source: Path, orion: Path, previous: Path
) -> dict:
    """Lock all training-only screens before opening omitted training events."""
    cases = census.inventory(source, orion, previous)
    pools, reference = load(archive, cases)
    files = [
        __file__,
        checkpoint.__code__.co_filename,
        *(
            m.__file__
            for m in (
                fit_mass,
                history_certificate,
                joint_affine_bound,
                specification_contrast,
                evidence,
                matched_locks,
                census,
                census.joint,
                census.joint.pilot,
            )
        ),
    ]
    plan = sealed_write(
        root / "plan.json",
        {
            "training_only": True,
            "reference": REFERENCE,
            "fit_lock": FITS,
            "runtime": _runtime(),
            "source": _source_identity(),
            "code": {Path(f).name: content_hash(Path(f).read_text()) for f in files},
            "epsilon": EPSILON,
            "grid": list(map(list, evidence.GRID)),
        },
    )
    key = plan["artifact_sha256"]
    train = {}
    for name, case in cases.items():
        if not pools[name]:
            train[name] = {"reason": case["reason"]}
            continue
        train[name] = checkpoint(
            root, name + "/loss", key, partial(_loss, case, pools[name], source, name)
        )
        print(name, "loss skips", len(train[name]["skipped"]), flush=True)
    lock = sealed_write(root / "fitting.json", {"plan": key, "train": train})
    posterior = {}
    for name, case in cases.items():
        if pools[name]:
            posterior[name] = checkpoint(
                root,
                name + "/mass",
                lock["artifact_sha256"],
                partial(
                    _audit, case, pools[name], name, source, previous, reference[name]
                ),
            )
            print(name, "common", len(posterior[name]["common"]), flush=True)
    return sealed_write(
        root / "results.json", {"plan": key, "loss": train, "posterior": posterior}
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "archive", "source", "orion", "previous"):
        cli.add_argument("--" + field, type=Path, required=True)
    args = cli.parse_args()
    with _lock(args.root):
        print(run(**vars(args))["artifact_sha256"])
