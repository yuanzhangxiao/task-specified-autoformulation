"""Screen fitted graphs on A, then compare frozen forecasts on disjoint B events."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import blind_pathways
from autoformalism.staged_topology import content_hash
from scripts import (
    fit_skip_replay as old,
)
from scripts import (
    omitted_dynamics_controls as controls,
)
from scripts import (
    recovery_census as census,
)
from scripts import (
    run_integrated_training as training,
)
from scripts import (
    run_response_resolution as reference,
)
from scripts import (
    structural_assessment as sa,
)
from scripts.run_public_cstr_discovery import checkpoint

RESOLUTION = "75a504d6516250ad6461274e1895605881e2061571b9aca0d2067b45e012ce11"
FRACTION = blind_pathways.POLICY["relative_point_error"]


def _roster(pools: list) -> tuple[list, list]:
    """Reproduce the original slot order, retaining fallback fits explicitly."""
    specs, ids = [], []
    for pool in pools:
        pairs = zip(pool["bank"]["variants"], pool["recovery"], strict=True)
        for variant, recovered in pairs:
            fit = recovered["spec"]
            specs.extend([variant["spec"], fit if fit else variant["spec"]])
            ids.extend([variant["id"], content_hash(fit) if fit else variant["id"]])
    return specs, ids


def _prior_scores(pred: dict, rows: list, keep: list[int], method: str) -> list:
    """Forecast without using B to update the original model weights."""
    labels = np.array([r["truth"] for r in pred["rows"]])
    prior = sa.evidence._prior(labels, method)
    mask = np.isin(np.arange(len(labels)), keep)
    weights = np.exp(sa.restrict(prior, mask))
    targets = pred["targets"]
    scales = np.array([pred["scales"][n] for n in targets])
    result = []
    for i, row in enumerate(rows):
        actual = np.column_stack([row["targets"][k] for k in targets])
        forecasts = np.array([pred["predictions"][m][i] for m in keep])
        result.append(
            sa.rr._performance(
                np.asarray(row["time"]),
                actual,
                np.einsum("m,mtk->tk", weights, forecasts),
                scales,
            )
        )
    return result


def _replication(rows: list, pred: dict, guard: dict) -> list:
    """Report independent B contrasts after freezing the retained set on A."""
    checks = sa.revision.screen(
        rows, initialization=guard["initialization"], errors=guard["allowance"]
    )
    lookup = {r["trajectory_id"]: i for i, r in enumerate(rows)}
    findings = []
    for source, evidence in checks.items():
        earlier = guard["inputs"][source]["excluded"].get(sa.revision.NONE, {})
        for target, w in evidence["excluded"].get(sa.revision.NONE, {}).items():
            if target not in earlier:
                continue
            a, b = [lookup[e] for e in w["events"]]
            j = pred["targets"].index(target)
            gap = np.array([np.subtract(f[b], f[a])[:, j] for f in pred["predictions"]])
            absent = [
                i
                for i, errors in enumerate(guard["failures"])
                if {"source": source, "target": target, "exclusion": sa.revision.NONE}
                in errors
            ]
            i = list(rows[a]["time"]).index(w["time"])
            # A supplied auxiliary may separate the runs *after* this witness.
            end = len(rows[a]["time"])
            for name, values in rows[a]["auxiliaries"].items():
                changed = np.flatnonzero(
                    np.not_equal(values, rows[b]["auxiliaries"][name])
                )
                if len(changed):
                    end = min(end, int(changed[0]))
            if i >= end or (absent and np.any(gap[absent, :end] != 0)):
                raise ValueError("An excluded no-path graph changed its prediction")
            kept = gap[guard["kept"], :end]
            findings.append(
                w
                | {
                    "source": source,
                    "omissions": len(absent),
                    "kept_range": [float(kept[:, i].min()), float(kept[:, i].max())],
                    "times": rows[a]["time"][:end],
                    "observed": np.subtract(
                        rows[b]["targets"][target][:end],
                        rows[a]["targets"][target][:end],
                    ).tolist(),
                    "low": kept.min(axis=0).tolist(),
                    "high": kept.max(axis=0).tolist(),
                }
            )
    return findings


def _ablation(guard: dict, rows: list, pred: dict, blocks: dict) -> dict:
    """Apply each input restriction by itself, preserving the original prior."""
    labels = np.array([r["truth"] for r in pred["rows"]])
    prior = sa.evidence._prior(labels, "pattern")
    losses = {}
    for source in sorted({e["source"] for f in guard["failures"] for e in f}):
        keep = np.array(
            [
                all(e["source"] != source for e in failure)
                for failure in guard["failures"]
            ]
        )
        subset = pred | {
            "predictions": [pred["predictions"][i] for i in np.flatnonzero(keep)]
        }
        scores = sa.rr.leave_out(
            {s: b[:, :, keep, :] for s, b in blocks.items()},
            sa.restrict(prior, keep),
            rows,
            subset,
        )
        losses[source] = {
            "retained": int(keep.sum()),
            **{stage: [r["rmse"] for r in scores[stage]] for stage in ("8", "full")},
        }
    return losses


def _fold(
    label: str, case: dict, pools: list, source: Path, previous: Path, base: dict
) -> dict:
    """Validate the locked split, declarations and historical likelihood."""
    if base["status"] != "assessed":
        return base
    info = case["inputs"]
    _, train, receipt = training._input(label.split("/")[0], info["omitted"])
    if receipt != info or set(info["events"]) & set(info["omitted"]):
        raise ValueError("Fitting set changed")
    first = case["roots"][0]["model"]
    specs, ids = _roster(pools)
    guard = sa.screen(
        train,
        specs,
        initialization=first["contract"]["initialization_mode"],
        scales=first["fit"]["scales"],
        fraction=FRACTION,
    )
    result = {
        "guard": guard,
        "events": base["events"],
        "diagnostic_only": base["diagnostic_only"],
        "slots": len(ids),
        "slot_ids": ids,
        "claims": base["claims"],
        "original": base["sensitivity"],
    }
    if guard["status"] != "compare":
        return result | {"status": guard["status"]}

    _, rows, record = census.joint.pilot.archive(previous, source, label)
    if (
        record["choice"] != case["prior"]
        or record["fitting"] != info
        or info["omitted"] != base["events"]
        or [r["trajectory_id"] for r in rows] != base["events"]
    ):
        raise ValueError("Assessment split changed")
    pred = sa.evidence.forecast(
        case, pools, [census.joint.integrated_forecast.inputs(r) for r in rows]
    )
    if (
        ids != [r["active_id"] for r in pred["rows"]]
        or len(ids) != base["slots"]
        or any(base[k] != pred[k] for k in ("targets", "claims", "diagnostic_only"))
    ):
        raise ValueError("Changed slot order or claim labels")
    blocks = sa.rr.likelihoods(
        *old._block(rows, pred), sa.rr.dc.families()["shared"].laws
    )
    updated = sa.assess(guard, rows, pred, blocks)
    labels = np.array([r["truth"] for r in pred["rows"]])
    for method, arm in updated["arms"].items():
        ref = base["arms"][method]
        path = sa.rr.summarize(blocks, sa.evidence._prior(labels, method), labels)
        for stage in ("8", "full"):
            if not np.allclose(
                np.array(path[stage]["log_odds"], float),
                np.array(ref["path"][stage]["log_odds"], float),
                rtol=1e-8,
                atol=1e-6,
                equal_nan=True,
            ):
                raise ValueError("Could not reproduce historical log odds")
        arm["before"] = {k: ref["predictive"][k] for k in ("8", "full")} | {
            "prior": _prior_scores(pred, rows, list(range(len(ids))), method)
        }
        arm["predictive"]["prior"] = _prior_scores(pred, rows, guard["kept"], method)
    return (
        result
        | updated
        | {
            "replication": _replication(rows, pred, guard),
            "single_input": _ablation(guard, rows, pred, blocks),
            "diagnostic_edits": [i for i, r in enumerate(pred["rows"]) if r["edits"]],
        }
    )


def run(
    *,
    root: Path,
    archive: Path,
    source: Path,
    orion: Path,
    previous: Path,
    calibration: Path,
    resolution: Path,
    seed: int,
    draws: int,
) -> dict:
    """Replay verified training inputs. Each fold and known-truth run resumes."""
    original = sealed_read(resolution / "results.json")
    inputs = sealed_read(calibration / "plan.json")
    verified = sealed_read(calibration / "results.json")
    cases = census.inventory(source, orion, previous)
    pools, _ = old.load(archive, cases)
    if (
        original["artifact_sha256"] != RESOLUTION
        or original["folds"].keys() != cases.keys()
        or verified["artifact_sha256"] != reference.CALIBRATION
        or verified["plan"] != inputs["artifact_sha256"]
        or inputs["training_only"] is not True
        or inputs["inventory"] != content_hash(cases)
        or inputs["folds"] != {k: c["inputs"] for k, c in cases.items()}
        or inputs["protocols"]
        != {r: reference.replay._protocol(r) for r in inputs["protocols"]}
    ):
        raise ValueError("Require the verified noise-free training archive")
    paths = [
        __file__,
        checkpoint.__code__.co_filename,
        controls.log_posterior.__code__.co_filename,
        *[
            m.__file__
            for m in (
                old,
                sa,
                sa.rr,
                sa.rr.dc,
                sa.history,
                sa.evidence,
                controls,
                controls.controls,
                controls.mc,
                controls.rc,
                training,
                reference,
                reference.replay,
                census,
                census.joint.pilot,
            )
        ],
    ]
    plan = sealed_write(
        root / "plan.json",
        {
            "resolution": RESOLUTION,
            "training_only": True,
            "code": {Path(p).name: content_hash(Path(p).read_text()) for p in paths},
            "implementation": census.implementation(),
            "fraction": FRACTION,
            "folds": inputs["folds"],
            "seed": seed,
            "draws": draws,
        },
    )
    key = plan["artifact_sha256"]
    folds = {}
    for label, case in cases.items():
        folds[label] = checkpoint(
            root,
            label + "/screen",
            key,
            partial(
                _fold,
                label,
                case,
                pools[label],
                source,
                previous,
                original["folds"][label],
            ),
        )
        print(label, folds[label]["status"], flush=True)
    simulated = checkpoint(root, "controls", key, partial(controls.run, draws, seed))
    return sealed_write(
        root / "results.json", {"plan": key, "controls": simulated, "folds": folds}
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in (
        "root",
        "archive",
        "calibration",
        "source",
        "orion",
        "previous",
        "resolution",
    ):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--seed", type=int, default=4211)
    cli.add_argument("--draws", type=int, default=20000)
    args = cli.parse_args()
    with _lock(args.root):
        print(run(**vars(args))["artifact_sha256"])
