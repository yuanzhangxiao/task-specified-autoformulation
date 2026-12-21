"""Independent RK4 validation and checks of a portable expansion archive."""

from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from hashlib import sha256
from pathlib import Path

import numpy as np

from autoformalism.staged_topology import content_hash

from . import assess, design, formula, simulator


def rk4(
    t: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    initial: np.ndarray,
    model: dict,
    steps: int = 8,
) -> np.ndarray:
    """Check the convolution with an independent loop of explicit Runge-Kutta steps."""
    # Integrated grids in this archive are uniform. No analytic filter or
    # convolution weights from the training/evaluation implementation are used.
    h = np.diff(t)
    if steps < 1 or np.any(h <= 0) or not np.allclose(h, h[0]):
        raise ValueError("Expected increasing equal intervals")
    grid = np.arange(steps * 2) / (2 * steps)

    def fine(y):
        mids = y[:, :-1, None] + np.diff(y, axis=1)[:, :, None] * grid
        return np.column_stack((mids.reshape(len(y), -1), y[:, -1]))

    a, b = fine(u), fine(v)
    xy = {"u": np.tanh(a), "v": np.tanh(b)}
    w = model["beta"]
    rates = w[0] + w[1] * a + w[2] * b
    for g, term in zip(w[3:], model["terms"], strict=True):
        rates += g * design.rate(term, xy)
    y = initial.copy()
    result = [y]
    dt = float(h[0] / steps)
    for j in range(0, rates.shape[1] - 1, 2):
        d1 = rates[:, j] - 0.45 * y
        d2 = rates[:, j + 1] - 0.45 * (y + 0.5 * dt * d1)
        d3 = rates[:, j + 1] - 0.45 * (y + 0.5 * dt * d2)
        d4 = rates[:, j + 2] - 0.45 * (y + dt * d3)
        y = y + dt * (d1 + 2 * d2 + 2 * d3 + d4) / 6
        if (j + 2) % (steps * 2) == 0:
            result.append(y)
    return np.column_stack(result)


def _check_truth(data: dict):
    """Compare each numerical reader assignment against the independent simulator."""
    law = simulator.Law(**data["law"])
    u, v = np.random.default_rng(719381).uniform(-1, 1, (2, 2048))
    x, y = np.tanh(u), np.tanh(v)
    phi = formula.compile_form(data["formula"])
    np.testing.assert_allclose(
        phi.values(x, y, data["parameters"]), law.raw(x, y), atol=1e-13, rtol=1e-13
    )


def inspect(path: Path) -> dict:
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Damaged archive")
        for entry in archive.read("MANIFEST.sha256").decode().splitlines():
            digest, name = entry.split("  ", 1)
            if sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError("Checksum failure")
        models = json.loads(archive.read("models.json"))
        summary = json.loads(archive.read("summary.json"))
        event_csv = archive.read("events.csv")
        results = archive.read("forecasts.npz")
    maximum = {}
    screened = {}
    secondary = {}
    raw = {}
    check_columns = 0
    seen = set()
    with np.load(io.BytesIO(results), allow_pickle=False) as arrays:
        for key, item in models.items():
            _check_truth(item)
            t, u, v, obs = (
                arrays[key + "_" + k] for k in ("time", "u", "v", "observed")
            )
            for j, d in item["draws"].items():
                for method, model in d["models"].items():
                    entry = d["scores"][method]
                    if entry["status"] != "ok":
                        continue
                    ident = (key, content_hash(model))
                    if ident not in seen:
                        out = rk4(t, u, v, obs[:, 0], model)
                        nmse = float(
                            np.mean(((out[:, 1:] - obs[:, 1:]) / item["scale"]) ** 2)
                        )
                        seen.add(ident)
                        if not np.isfinite(nmse):
                            raise ArithmeticError("Failed independent rollout")
                        maximum[ident] = float(abs(nmse - entry["nmse"]))
                    if method in ("deterministic", "combined", "20b"):
                        raw[key, j, method] = maximum[ident]
                        if "guarded_" + method not in d["models"]:
                            screened[key, j, method] = maximum[ident]
                    elif method.startswith("guarded_") and method[8:] in (
                        "deterministic",
                        "combined",
                        "20b",
                    ):
                        screened[key, j, method[8:]] = maximum[ident]
                    elif method.startswith("requested_") or method == "arguments":
                        secondary[key, j, method] = maximum[ident]
                    check_columns += 1
        events = list(csv.DictReader(io.StringIO(event_csv.decode())))
        scores = {}
        for row in events:
            if row["status"] != "ok":
                continue
            k, j, m = row["case"], row["draw"], row["method"]
            n = int(row["schedule"])
            cell = (k, j, m)
            if cell not in scores:
                observed = arrays[k + "_observed"]
                forecast = arrays[k + "_" + row["curve"]]
                np.testing.assert_array_equal(observed[:, 0], forecast[:, 0])
                scores[cell] = np.mean(
                    ((forecast[:, 1:] - observed[:, 1:]) / models[k]["scale"]) ** 2,
                    axis=1,
                )
            if not np.isclose(
                scores[cell][n], float(row["nmse"]), rtol=1e-9, atol=1e-13
            ):
                raise ValueError("Schedule score differs")
        if len(scores) != check_columns:
            raise ValueError("Missing forecasts")
        if raw.keys() != screened.keys():
            raise ValueError("Missing screened result")
        for m in assess.METHODS:
            for g in (*simulator.GROUPS, "overall"):
                vals = [
                    s
                    for (k, j, method), s in scores.items()
                    if method == m
                    and (g == "overall" or models[k]["law"]["group"] == g)
                ]
                saved = summary["methods"][g][m]
                if not saved["failed"]:
                    np.testing.assert_allclose(
                        np.mean(vals), saved["mean"], rtol=1e-10, atol=1e-14
                    )
                if "domain" in summary:
                    checked = [
                        scores.get((k, j, "guarded_" + m), s)
                        for (k, j, method), s in scores.items()
                        if method == m
                        and (g == "overall" or models[k]["law"]["group"] == g)
                    ]
                    np.testing.assert_allclose(
                        np.mean(checked),
                        summary["domain"]["methods"][g][m]["mean"],
                        rtol=1e-10,
                        atol=1e-14,
                    )
        for mode, stats in summary.get("arguments", {}).items():
            m = "arguments" if mode == "open" else "requested_arguments"
            for g, entry in stats.items():
                checked = [
                    s
                    for (k, j, method), s in scores.items()
                    if method == m
                    and (g == "overall" or models[k]["law"]["group"] == g)
                ]
                if len(checked) != entry["draws"]:
                    raise ValueError("Missing argument forecast")
                np.testing.assert_allclose(
                    np.mean(checked), entry["mean"], rtol=1e-10, atol=1e-14
                )
    return {
        "cases": len(models),
        "forecast_decisions": check_columns,
        "events": len(events),
        "independent_rk4_models": len(seen),
        "max_nmse_difference": max(maximum.values()),
        "over_1e-6": sum(x > 1e-6 for x in maximum.values()),
        "largest_case": max(maximum, key=maximum.get)[0],
        "primary_total": len(screened),
        "primary_raw_max_difference": max(raw.values(), default=0.0),
        "primary_screened_max_difference": max(screened.values(), default=0.0),
        "secondary_over_1e-6": [
            [*idx, delta] for idx, delta in secondary.items() if delta > 1e-6
        ],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    print(json.dumps(inspect(cli.parse_args().archive), indent=2))
