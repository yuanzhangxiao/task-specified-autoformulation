"""Isolate two historical training loss choices after the fixed refit comparison."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts import run_reference_refits as run
from scripts.score_reference_refits import dips, errors
from scripts.select_t2_undershoot_gain import GAINS, gain_choice

WEIGHTS = ("pooled", "event", "flat_only", "varying_only")
FOLDER = "objectives"


def denominators(obs: np.ndarray, policy: str) -> np.ndarray:
    """Factor the previous per-run SD rule at its existing numerical floor."""
    if policy not in WEIGHTS:
        raise ValueError("Unknown weighting policy")
    sd = float(obs.std())
    if sd <= 0:
        raise ValueError("No target variation")
    floor = max(1e-12, sd * 1e-6)
    local = obs.std(axis=1, keepdims=True)
    use = {
        "pooled": False,
        "event": True,
        "flat_only": local < floor,
        "varying_only": local >= floor,
    }[policy]
    return np.where(use, np.maximum(local, floor), sd)


def scalar(spec: dict, rows: list[dict], budget: dict, policy: str) -> dict:
    """Repeat the scalar least-squares search, changing only event denominators."""
    training = solver._rows(rows, "train")
    model = solver._Rollout(spec["graph"], spec["formula"], ["T"], 2)
    records = [model.record(r) for r in training]
    obs = np.array([r.targets["T"] for r in training])
    sd = float(obs.std())
    denominator = denominators(obs, policy)
    guess = np.array([spec["formula"]["parameters"][n] for n in model.parameters])
    scale = np.maximum(abs(guess), 0.01)
    rng = np.random.default_rng(budget["seed"])
    calls = 0
    best = None
    loss = np.inf

    def residual(p):
        nonlocal calls, loss, best
        if calls >= stop:
            raise TimeoutError
        calls += 1
        try:
            pred = np.concatenate([y for y, _ in model.run(records, p)], axis=0)
            delta = ((pred - obs) / denominator).ravel()
        except ArithmeticError:
            return np.full(obs.size, 1.0e10)
        score = np.mean(delta**2)
        if score < loss:
            best = p.copy()
            loss = score
        return delta

    for i in range(budget["starts"]):
        stop = (i + 1) * budget["max_evaluations"] // budget["starts"]
        start = guess if not i else guess + rng.normal(size=len(guess)) * 0.25 * scale
        try:
            least_squares(residual, start, x_scale=scale)
        except TimeoutError:
            continue
    if best is None:
        raise ValueError("No finite diagnostic fit")
    return {
        "evaluations": calls,
        "parameters": dict(zip(model.parameters, best.tolist(), strict=True)),
        "scales": {"T": sd},
        "loss": float(loss),
        "denominators": {
            r.trajectory_id: float(s)
            for r, s in zip(training, denominator[:, 0], strict=True)
        },
    }


def check(spec, fit, rows, split):
    """Evaluate each diagnostic on two grids with the original pooled units."""
    names = sorted(fit["scales"])
    out = solver._check_grid(
        spec["graph"],
        spec["formula"],
        solver._rows(rows, split),
        fit["parameters"],
        names,
        np.array([fit["scales"][n] for n in names]),
        curves=True,
    )
    if out["status"] != "scored" or any(out["negative_samples"].values()):
        raise ValueError("Diagnostic rollout failed")
    curves = out["curves"]
    metrics = errors(curves, fit["scales"])
    if "I" in names:
        level = spec["calibration"]["resting_insulin"]["basal_level"]
        metrics.update(dips(curves, level, split))
        absolute = []
        for c in curves:
            i = 1 + int(np.argmin(c["observed"]["I"][1:]))
            absolute.append(abs(c["observed"]["I"][i] - c["predicted"]["I"][i]))
        metrics["observed_nadir_mae"] = float(np.mean(absolute))
    return metrics


def profile(spec, baseline, rows):
    """Reuse the training-only basal vector and vary one gain on the earlier grid."""
    trials = []
    for k in GAINS:
        fit = {
            "parameters": baseline["parameters"] | {"k": float(np.sqrt(k))},
            "scales": baseline["scales"],
        }
        metrics = check(spec, fit, rows, "train")
        trials.append({"gain": k, "fit": fit, "metrics": metrics, "complete": True})
    return {
        "trials": trials,
        "chosen": {p: gain_choice(trials, p) for p in ("nmse", "observed_nadir_mae")},
    }


def diagnose(root: Path) -> dict:
    """Seal all training decisions separately from the primary comparison."""
    with _lock(root):
        frozen, plan, training = run.frozen_inputs(root)
        folder = root / FOLDER
        key = content_hash(
            [
                frozen["artifact_sha256"],
                GAINS,
                hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            ]
        )

        def task(name):
            return plan["tasks"][name]

        def old_fit(name):
            path = root / "fits" / f"{name}-least_squares.json"
            record = sealed_read(path)
            if (
                record["artifact_sha256"] != frozen["fits"][path.name]
                or record["fit"]["status"] != "fitted"
            ):
                raise ValueError("Missing primary fit for diagnostic")
            return record["fit"]

        temp = "cstr-scalar"
        mod = "t2-modulated"
        specs = plan["models"]
        rows = training[task(temp)]
        for loss in WEIGHTS:
            path = folder / f"{loss}.json"
            if not path.exists():
                fit = scalar(specs[temp], rows, plan["budget"], loss)
                stats = check(specs[temp], fit, rows, "train")
                sealed_write(
                    path, {"key": key, "loss": loss, "fit": fit, "training": stats}
                )
        path = folder / "minima.json"
        if not path.exists():
            result = profile(specs[mod], old_fit("t2-fixed"), training[task(mod)])
            sealed_write(path, {"key": key, "loss": "minima", **result})
        records = {s: sealed_read(folder / f"{s}.json") for s in (*WEIGHTS, "minima")}
        if any(rec["key"] != key or rec["loss"] != s for s, rec in records.items()):
            raise ValueError("Diagnostic receipt differs")
        pooled = records["pooled"]["fit"]
        original = old_fit(temp)
        if pooled["evaluations"] != original["evaluations"] or any(
            not np.isclose(v, original["parameters"][n], rtol=1.0e-7, atol=1.0e-8)
            for n, v in pooled["parameters"].items()
        ):
            raise ValueError("Pooled control did not reproduce the original search")
        receipt = sealed_write(
            folder / "frozen.json",
            {s: r["artifact_sha256"] for s, r in records.items()},
        )
        validation = {name: run.events(task(name), "val") for name in (mod, temp)}
        scores = {}
        for loss in WEIGHTS:
            scores[loss] = check(
                specs[temp], records[loss]["fit"], validation[temp], "val"
            )
        for policy, gain in records["minima"]["chosen"].items():
            selected = next(t for t in records["minima"]["trials"] if t["gain"] == gain)
            scores[policy] = check(
                specs[mod], selected["fit"], validation[mod], "val"
            ) | {"gain": gain}
        return sealed_write(
            folder / "summary.json",
            {
                "frozen": receipt["artifact_sha256"],
                "parent": frozen["artifact_sha256"],
                "scores": scores,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=run.ROOT)
    for loss, v in diagnose(parser.parse_args().root)["scores"].items():
        print(loss, {k: x for k, x in v.items() if k != "event_mse"})
