"""Add up the paths to one measured response and simulate their separate removal.

A retrospective explanation of a fitted graph. It cannot rank alternatives
or provide evidence about causality outside the fitted ODE.
"""

from __future__ import annotations

import argparse
from math import sqrt, tanh
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import study as roster
from scripts.closed_response import dynamics
from scripts.forecast_all import graph
from scripts.graph_choice import score
from scripts.graph_extrapolation.train import execute
from scripts.graph_findings import replay
from scripts.graph_panel.freeze import _independent
from scripts.graph_release import locks, release
from scripts.shape_response import landmarks, measure


def _sources(g, p, x, dx, u):
    """Independently reconstruct the lagged, rising and direct source terms."""
    cx, cv = g["cap"]
    v = x[0] / sqrt(1 + (x[0] / cx) ** 2)
    up = 0.5 * dx * (1 + tanh(dx / (0.001 * cv)))
    rho = up / sqrt(1 + (up / cv) ** 2)
    k = p["response_rate"]
    gain = p["rise"] + p.get("rise_by_level", 0.0) * v
    return np.array(
        [
            k * x[-1],
            k * gain * rho,
            *(p.get(f"drive{j}_1", 0.0) * a for j, a in enumerate(u[2:])),
        ]
    )


def decompose(model, request):
    """Separate response contributions along one path and rerun after deletion."""
    g, p = model["graph"], model["coefficients"]
    t, initial, u = dynamics.signals(g, request)
    v = dynamics.vector(g, p)
    m = dynamics.dimensions(g)
    start = np.r_[initial, np.zeros(m - len(initial))]
    labels = ["lag", "rise", *(f"input{i}" for i in range(len(g["ports"])))]
    k = p["response_rate"]

    def calc(z, signal):
        f = dynamics.rhs(g, z, signal, v)
        terms = _sources(g, p, z, f[0], signal)
        if abs(sum(terms) - k * z[1] - f[1]) > 1e-10 * (
            1 + sum(abs(terms)) + abs(k * z[1])
        ):
            raise ArithmeticError("Contributions do not sum to the equation")
        return f, terms

    def augmented(z, signal):
        f, terms = calc(z[:m], signal)
        return np.concatenate((f, terms - k * z[m:]))

    def predicted(trace):
        raw = trace[:, :2] * np.asarray(g["units"]) + np.asarray(g["center"])
        return {key: y.tolist() for key, y in zip(g["targets"], raw.T, strict=True)}

    raw = replay.piecewise(t, u, np.r_[start, np.zeros(len(labels))], augmented)
    curves = {"intact": predicted(raw)}
    names = g["targets"]
    scale = g["units"][1]
    baseline = g["center"][1] + scale * initial[1] * np.exp(-k * (t - t[0]))
    parts = {
        "initial": baseline.tolist(),
        **{name: (scale * raw[:, m + j]).tolist() for j, name in enumerate(labels)},
    }
    summed = np.sum(list(parts.values()), axis=0)
    error = float(np.max(abs(summed - curves["intact"][names[1]])) / abs(scale))
    if not np.isfinite(error) or error > 1e-6:
        raise ArithmeticError("Undeclared response term")
    for j, key in enumerate(labels):
        if j >= 2 and (p.get(f"drive{j - 2}_1", 0.0) == 0 or not np.any(u[:, j])):
            curves[key] = curves["intact"]
            continue

        def cut(z, signal, idx=j):
            f, terms = calc(z, signal)
            f[1] -= terms[idx]
            return f

        curves[key] = predicted(replay.piecewise(t, u, start, cut))
    return {"parts": parts, "reconstruction_sd": error, "curves": curves}


def _run(out, tag, binding, choice, scales, domains, requests, forecasts):
    key = content_hash([binding, tag, choice, requests, scales, domains, forecasts])

    def work():
        results = {}
        for eid, req in requests.items():
            item = decompose(choice["model"], req)
            prior = forecasts[eid]["attempts"]["compact"]
            if prior["status"] != "forecast":
                raise ValueError("Missing intact graph")
            gap = max(
                replay.difference(
                    item["curves"]["intact"], prior["predicted"], scales
                ).values()
            )
            if gap > 1e-3:
                raise ArithmeticError("Intact replay differs")
            results[eid] = {
                **item,
                "gap": gap,
                "selected": forecasts[eid]["methods"]["selected"] == "compact",
            }
        return {
            "targets": choice["model"]["graph"]["targets"],
            "domains": domains,
            "scales": scales,
            "events": results,
            "inputs": choice["model"]["graph"]["external"],
        }

    with _lock(out / tag):
        result = locks.stage(out / tag, "effects", key, work)
        if sorted(result["events"]) != sorted(requests):
            raise ValueError("Incomplete effects")
        print("decomposed", tag, len(requests), flush=True)
        return tag, content_hash(result)


def score_paths(paths, out, ledger):
    all_cases = []
    for p in sorted(paths):
        records = release.packet(p)[1]
        rows = {r["trajectory_id"]: r for r in records}
        drivers = landmarks.support(records)
        pulses = drivers[0]["events"] if len(drivers) == 1 else {}
        for tag, digest in sorted(ledger.items()):
            name, fold = tag.split("/")
            if name != p.name:
                continue
            r = sealed_read(out / tag / "effects.json")["value"]
            if content_hash(r) != digest:
                raise ValueError("Changed decomposition")
            for eid, event in r["events"].items():
                metrics = {}
                for key, v in event["curves"].items():
                    attempt = {
                        "status": "forecast",
                        "predicted": v,
                        "warnings": graph.domain_issues([v], r["domains"]),
                    }
                    metrics[key] = measure.curves(
                        rows[eid], r["scales"], attempt, pulses.get(eid)
                    )
                all_cases.append(
                    {
                        "packet": p.name,
                        "fold": fold,
                        "event": eid,
                        "selected": event["selected"],
                        "scores": metrics,
                        "gap": event["gap"],
                        "reconstruction_sd": event["reconstruction_sd"],
                        "targets": r["targets"],
                    }
                )
    return all_cases


def run(root, base, compact, out, paths, workers):
    for folder in (root, base, compact):
        _independent(out, folder, paths)
    source = score.verify(root, base, compact, paths)
    code = {
        "graph": content_hash(score.study.identity()),
        "files": {
            p.parent.name + "/" + p.name: content_hash(p.read_text())
            for p in [
                Path(__file__),
                *(Path(a.__file__) for a in (score, replay, measure, landmarks)),
            ]
        },
    }
    with _lock(out):
        binding = locks.pin(out, source, code)
    tasks = []
    for tag, _, _, requests in roster.jobs(paths):
        choice = sealed_read(root / tag / "choice.json")
        if choice["name"] != "compact":
            continue
        c = sealed_read(compact / tag / "decision.json")["contract"]
        forecast = sealed_read(root / "issued" / tag / "curves.json")["value"]
        tasks.append(
            (out, tag, binding, choice, c["scales"], c["domains"], requests, forecast)
        )
    if not tasks:
        raise ValueError("No supported coupled response")
    ledger = execute(_run, tasks, workers)
    with _lock(out):
        locked = sealed_write(
            out / "decomposed.json", {"plan": binding, "ledger": ledger}
        )
        events = score_paths(paths, out, ledger)
        return sealed_write(
            out / "audit.json",
            {
                "source": locked["artifact_sha256"],
                "events": events,
                "max_gap": max(r["gap"] for r in events),
                "max_error": max(r["reconstruction_sd"] for r in events),
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "base", "compact", "out"):
        cli.add_argument("--" + option, required=True, type=Path)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("paths", nargs="+", type=Path)
    print(run(**vars(cli.parse_args()))["artifact_sha256"])
