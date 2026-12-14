"""Fit four local peak contrasts while protecting every training event."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import discovery_checks, feature_refit, feature_sensitivity
from autoformalism.research.revision_feasibility import removals
from autoformalism.research.revision_rate_coordinates import identify
from autoformalism.staged_topology import content_hash
from scripts import probe_local_peak as pilot
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/orion-feature-refit-20261214")
SEARCH = "2671951c5cf4ed361e473ad4eb92448305ff911da87a141aff9fe5e88592ddf5"
SUMMARY = "2aa44ba4b1234a08c1c5c8da70e8b6cedcdb31c03b9ce8fd5be5e6f723609fb2"
STARTS = ("retained", "slower")
STAGES = (*STARTS, "sensitivity")


def receipt(root: Path, manifest: dict, label: str) -> dict:
    """Authenticate the trial and its upstream identity."""
    row = sealed_read(root / "runs" / f"{label}.json")
    if content_hash(row["result"]) != manifest["runs"][label] or row[
        "upstream"
    ] != content_hash([manifest["plan"], label]):
        raise ValueError("Different trial or source")
    return row["result"]


def problem(inputs, prior):
    """T2 adapter. Only this layer needs the rate grammar or meal protocol."""
    if prior["fit_ids"] != [r["trajectory_id"] for r in inputs[2]]:
        raise ValueError("Changed fitting subset")
    obj = pilot.source.runner.search.prepare(
        *inputs, pilot.source.runner.search.SETTINGS["seed"]
    )
    e = obj.engine
    e.set_resolution(prior["fit"]["rk4_substeps"])
    peak = pilot.peaks.PeakObjective(e, inputs[1], pilot.localized(prior))

    def differences(a):
        w = a[peak.channel, peak.indices]
        return (w[:, 1:] - w[:, :1]).reshape(-1, a.shape[-1])

    params = prior["fit"]["parameters"]
    baseline = e.replay({"parameters": params})[1]
    events = {
        r["trajectory_id"]: discovery_checks.error([r], e.scales)[0]
        for r in baseline["curves"]
    }
    upper = obj.high.copy()
    rate = identify(obj)
    upper[rate.index] = np.log(rate.maximum * rate.scale)
    return feature_refit.FeatureSearch(
        e,
        params,
        events,
        differences,
        obj.low,
        upper,
        extra=removals(obj),
        contrasts=[(obj.channel, a, b, j) for a, b, j, *_ in obj.pairs],
    )


def probe(model):
    """Replay the suggested local steps, withholding moves outside the box."""
    analysis = model.screen()
    before = model.evaluate(np.zeros(len(model.names)))[0][..., 0]
    for trial in analysis.get("tradeoffs", {}).values():
        step = np.array([trial["direction"].get(k, 0.0) for k in model.names])
        for sign, name in ((1, "forward"), (-1, "reverse")):
            trial[name] = None
            if not np.all((sign * step >= model.lo) & (sign * step <= model.hi)):
                continue
            try:
                errors, _, matrix = model.evaluate(sign * step)
            except ArithmeticError:
                continue
            trial[name] = {
                "prediction_change_rms": float(
                    np.sqrt(np.mean((errors[..., 0] - before) ** 2))
                ),
                "feature_rms_after": float(np.sqrt(matrix[0, 0])),
                "search_constraints_pass": bool(matrix[1:, 0].min() >= -1e-10),
            }
    return analysis


def _trial(case, params):
    model = problem(*case)
    if params is None:
        return probe(model)
    return model.solve(params)


def _job(args):
    root, digest, name, case, params = args
    if (root / "search.json").exists() and not (
        root / "runs" / f"{name}.json"
    ).is_file():
        raise ValueError("Missing sealed trial")
    shot = checkpoint(
        root / "runs",
        name,
        content_hash([digest, name]),
        partial(_trial, case, params),
    )
    print(name, shot.get("calls"), shot.get("stop", shot.get("status")), flush=True)
    return name, content_hash(shot)


def identity():
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (
            Path(__file__),
            Path(feature_refit.__file__),
            Path(feature_sensitivity.__file__),
        )
    } | pilot.identity()


def run(root: Path, workers: int) -> dict:
    """Resume independent trial checkpoints, never changing the earlier campaign."""
    if not 1 <= workers <= 8:
        raise ValueError("Expected 1 to 8 workers")
    with _lock(root):
        cases = pilot.intake()
        source = sealed_read(pilot.ROOT / "search.json")
        if source["artifact_sha256"] != SEARCH:
            raise ValueError("Different weighted search")
        plan = sealed_write(
            root / "plan.json",
            {
                "source": pilot.FROZEN,
                "weighted_search": SEARCH,
                "review": SUMMARY,
                "code": identity(),
                "protocol": "feature-refit-1",
                "stages": list(STAGES),
                "limit": feature_refit.MAX_ITER,
                "event_factor": feature_refit.EVENT_FACTOR,
            },
        )
        tasks = []
        for key, case in cases.items():
            slow = receipt(pilot.ROOT, source, f"{key}-slower-0.1")["parameters"]
            if not slow:
                raise ValueError("Missing slower start")
            for stage, params in zip(
                STAGES, (case[1]["fit"]["parameters"], slow, None), strict=True
            ):
                tasks.append(
                    (root, plan["artifact_sha256"], f"{key}-{stage}", case, params)
                )
        with ProcessPoolExecutor(workers) as pool:
            runs = dict(pool.map(_job, tasks))
        if plan["code"] != identity():
            raise ValueError("Changed search code")
        return sealed_write(
            root / "search.json", {"plan": plan["artifact_sha256"], "runs": runs}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
