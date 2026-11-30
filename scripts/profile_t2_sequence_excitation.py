"""Training-only profile of how well one decaying excitation can fit insulin."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_sequence_revision as trial


def nonnegative_amplitude(residual, response) -> tuple[float, float]:
    """Minimize squared error over a single shared nonnegative multiplier."""
    residual, response = (np.asarray(d, dtype=float) for d in (residual, response))
    if (
        response.shape != residual.shape
        or not response.size
        or not np.isfinite(response).all()
        or not np.isfinite(residual).all()
    ):
        raise ValueError("Require matching finite nonempty residual and response")
    den = float(np.sum(response * response))
    gain = max(0.0, float(np.sum(response * residual)) / den) if den else 0.0
    return gain, float(np.mean((gain * response - residual) ** 2))


def peak_dip(time, y, peak, dip):
    """Describe measured and predicted extrema using the observed trough as a cutoff."""
    y, time = np.asarray(y), np.asarray(time)
    p = int(np.argmax(y[:dip]))
    d = p + 1 + int(np.argmin(y[p + 1 :]))
    return {
        "peak_time_before_observed_trough": float(time[p]),
        "peak_level": float(y[p]),
        "trough_time_after_peak": float(time[d]),
        "trough_level": float(y[d]),
        "at_observed_peak": float(y[peak]),
        "at_observed_trough": float(y[dip]),
    }


def profile(root: Path, source: Path) -> dict:
    """Profile the linear excitation amplitude without altering the locked endpoints."""
    plan = sealed_read(root / "plan.json")
    parent_plan = sealed_read(source / "plan.json")
    choice = sealed_read(root / "selection/full.json")
    lock = sealed_read(root / "choices.json")
    export = sealed_read(root / "model.json")
    rows = trial.base.load_rows()
    if (
        choice["artifact_sha256"] != lock["full"]
        or lock["artifact_sha256"] != export["choices"]
        or plan["artifact_sha256"] != lock["plan"]
        or parent_plan["artifact_sha256"] != plan["source_plan"]
        or parent_plan["training_sha256"] != content_sha256(rows)
    ):
        raise ValueError("Training source or frozen comparison identity differs")
    train = sorted(rows)
    ep = export["endpoint"]
    if set(train) != set(ep["parent"]["fit_ids"]):
        raise ValueError("Unexpected full-model fitting cohort")
    parent = ep["parent"]
    notes = choice["nominations"]["I"]
    witnesses = notes["evidence"]["needs_rise"]
    oriented = {
        tuple(sorted(r["choice"]["revision"].items()))
        for r in choice["candidates"]
        if r["choice"] and r["choice"]["target"] == "I"
    }
    series = np.asarray([rows[i]["time"] for i in train], dtype=float)
    times = series[0]
    if not np.all(series == times) or not np.allclose(
        np.diff(times), times[1] - times[0]
    ):
        raise ValueError(
            "Shared linear basis requires the common equally spaced T2 grid"
        )
    # Freeze this diagnostic separately to retain its retrospective status.
    durations = np.geomspace(times[1] - times[0], times[-1] - times[0], 65)
    label = sealed_write(
        root / "profile/plan.json",
        {
            "protocol": "frozen-parent-excitation-profile-1",
            "training_model": export["artifact_sha256"],
            "choices": lock["artifact_sha256"],
            "source_code": trial.metrics.prior._hash(Path(__file__)),
            "durations": durations.tolist(),
            "fit": "Shared gain minimizing insulin squared error after t0",
            "sets": {"all_training": train, "quiet_witnesses": witnesses},
            "meaningful_activation": "At least 1% of the gate's training maximum",
            "diagnostic_only": True,
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )
    p = model_predictions(parent, rows, train)
    observed = np.asarray([rows[i]["targets"]["I"] for i in train])
    residual = observed - p
    substeps = parent["substeps"]
    dense = np.linspace(times[0], times[-1], (len(times) - 1) * substeps + 1)
    kernels = []
    for tau in durations:
        unit = np.exp(-(dense - dense[0]) / tau)
        kernels.append(
            trial.base.ode._lag(
                unit[None, :],
                np.zeros(1),
                np.exp(parent["parameters"]["log_tau_insulin"]),
                dense[1] - dense[0],
            )[0, ::substeps]
        )
    cal = trial.generic.Calibration(**notes["calibration"])
    gates, fits = {}, {}
    for rev_tup in sorted(oriented):
        rev = trial.generic.Revision(**dict(rev_tup))
        key = f"{rev.source}:{rev.direction:+d}"
        init = [
            (rows[i]["targets"] | rows[i]["auxiliaries"] | rows[i]["inputs"])[
                rev.source
            ][0]
            for i in train
        ]
        amplitude = trial.generic.pulse_drive(rev, times, init, cal, 1.0, 1.0)[:, 0]
        largest = amplitude.max()
        if not largest:
            continue
        gates[key] = {
            "values": dict(zip(train, amplitude.tolist(), strict=True)),
            "fraction_max": dict(
                zip(train, (amplitude / largest).tolist(), strict=True)
            ),
            "active_at_one_percent": [
                i for i, a in zip(train, amplitude, strict=True) if a >= 0.01 * largest
            ],
        }
        fits[key] = {}
        for fit_label, ids in label["sets"].items():
            indices = [train.index(i) for i in ids]
            if not indices:
                continue
            path = []
            for tau, kernel in zip(durations, kernels, strict=True):
                response = amplitude[:, None] * kernel
                gain, mse = nonnegative_amplitude(
                    residual[indices, 1:], response[indices, 1:]
                )
                path.append({"duration": float(tau), "gain": gain, "insulin_mse": mse})
            best_index = min(range(len(path)), key=lambda n: path[n]["insulin_mse"])
            best = path[best_index]
            response = amplitude[:, None] * kernels[best_index] * best["gain"]
            fits[key][fit_label] = {
                "best": best,
                "profile": path,
                "witness_forecasts": _describe(
                    p + response,
                    observed,
                    witnesses,
                    train,
                    times,
                    parent["basal_level"],
                ),
            }
            model = {
                "parent": parent,
                "calibration": notes["calibration"],
                "choice": {
                    "target": "I",
                    "revision": dict(rev_tup),
                    "gain": best["gain"],
                    "tau": best["duration"],
                },
            }
            for i in indices:
                check = trial.predict(model, rows[train[i]])["I"]
                np.testing.assert_allclose(
                    check, p[i] + response[i], atol=1e-9, rtol=1e-12
                )
    cosine = {}
    for i, (a, ga) in enumerate(gates.items()):
        for b, gb in list(gates.items())[i + 1 :]:
            x, y = [np.asarray(list(g["values"].values())) for g in (ga, gb)]
            cosine[a + "|" + b] = float(
                np.clip(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)), -1, 1)
            )
    comparisons = {}
    for name, model in [
        ("parent", ep | {"choice": None}),
        ("ordered", ep),
        ("nmse", sealed_read(root / "nmse-model.json")["endpoint"]),
    ]:
        y = np.asarray([trial.predict(model, rows[i])["I"] for i in train])
        comparisons[name] = {
            "training_insulin_mse": float(np.mean((y[:, 1:] - observed[:, 1:]) ** 2)),
            "witness_forecasts": _describe(
                y, observed, witnesses, train, times, parent["basal_level"]
            ),
        }
    return sealed_write(
        root / "profile/summary.json",
        {
            "plan": label["artifact_sha256"],
            "gates": gates,
            "gate_cosines": cosine,
            "fits": fits,
            "frozen_endpoints": comparisons,
            "training_parent_qualified": parent["qualified"],
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


def model_predictions(parent, rows, ids):
    """Collect frozen parent insulin time series with legal forecast inputs."""
    return np.asarray(
        [trial.base.predict(parent, trial.forecast_inputs(rows[i]))["I"] for i in ids]
    )


def _describe(y, observed, witnesses, ids, times, level):
    results = {}
    for key in witnesses:
        i = ids.index(key)
        actual, forecast = observed[i], y[i]
        rec = trial.generic.ordered_excursion(
            times, actual, forecast, level, trial.TOLERANCE
        )
        pi, di = rec["observed_peak_index"], rec["observed_dip_index"]
        if pi is None:
            continue
        results[key] = {
            "observed": peak_dip(times, actual, pi, di),
            "forecast": peak_dip(times, forecast, pi, di),
            "sequence": rec["predicted_sequence"],
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=trial.DEFAULT)
    parser.add_argument("--parent", type=Path, default=trial.prior.trial.DEFAULT)
    args = parser.parse_args()
    with _lock(args.output / "profile"):
        result = profile(args.output, args.parent)
    print(
        json.dumps(
            {k: f["all_training"]["best"] for k, f in result["fits"].items()}, indent=2
        )
    )


if __name__ == "__main__":
    main()
