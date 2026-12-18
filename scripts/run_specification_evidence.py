"""Training-only specification evidence pilot on saved, selected ODEs."""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict, dataclass
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import integrated_forecast as forecast
from autoformalism.research import trajectory_function_fitting as solver
from scripts import specification_contrast, specification_simulation
from scripts.run_integrated_training import _input
from scripts.run_public_cstr_discovery import checkpoint
from scripts.specification_contrast import contrast, log_bf, whiten

# This retrospective panel identifies saved equations, not rules for construction.
# The accompanying proof of affinity is specific to these immutable equations.
LOCK = "ae46a44d42b6a603c2f552b81cc2057164c55a33cc88a8aeecee507a677dc6d8"
NOISE = (0.1, 0.25, 0.5)
LENGTH = (0.0, 0.05, 0.2)
SPREAD = (0.0, 0.5, 1.0)


@dataclass(frozen=True)
class Question:
    """One tested coefficient and the competing linear response columns."""

    label: str
    output: str
    gain: str
    common: tuple[str, ...]
    instantaneous: str | None = None
    positive: bool = False


def question_record(q: Question) -> dict:
    """Round-trip tuples through the sealed JSON format."""
    return asdict(q) | {"common": list(q.common)}


def panel() -> dict[str, list[Question]]:
    """List scientific comparisons explicitly, including unexcited controls."""
    temp = Question(
        "Linear feed temperature term",
        "T",
        "pb1",
        ("pb", "pb0", "pb2", "pc0", "pc1", "pg0", "pg1", "pq"),
    )
    other = ("auto2a", "auto2b1", "auto2b2", "auto2b3")
    return {
        **{f"cstr-hard/fold-{i}": [temp] for i in range(4)},
        "t2-easy/fold-1": [
            Question(
                "Delayed insulin contribution",
                "U",
                "auto2b0",
                (*other, "sharedResponseGain"),
                "I",
                True,
            ),
            Question(
                "Extra infusion contribution",
                "U",
                "sharedResponseGain",
                (*other, "auto2b0"),
                "I",
            ),
        ],
    }


def archive(revised: Path, source: Path, label: str) -> tuple[dict, list, dict]:
    """Verify both decisions and exact training membership down to event values."""
    task, split = label.split("/")
    lock, previous = (sealed_read(p / "locked.json") for p in (revised, source))
    plan, prior = (sealed_read(p / "plan.json") for p in (revised, source))
    selected, original = (
        sealed_read(p / label / "choice.json") for p in (revised, source)
    )
    coverage = sealed_read(source / label / "coverage.json")
    case = prior["construction"]["cases"][task]
    _, all_rows, data = _input(task, [])
    omitted = case["splits"][split]
    _, _, train = _input(task, omitted)
    if not (
        lock["artifact_sha256"] == LOCK
        and plan["source"] == previous["artifact_sha256"]
        and prior["policy"]["training_only"]
        and plan["policy"]["training_only"]
        and selected["plan"] == lock["plan"] == plan["artifact_sha256"]
        and original["plan"] == previous["plan"] == prior["artifact_sha256"]
        and selected["artifact_sha256"] == lock["choices"][label]
        and selected["original"]
        == previous["choices"][label]
        == original["artifact_sha256"]
        and coverage["artifact_sha256"] == original["coverage"]
        and data == case["data"]
        and coverage["input"] == train
        and selected["omitted"] == original["omitted"] == omitted
        and set(omitted)
        and not set(omitted).intersection(train["events"])
    ):
        raise ValueError(f"Unverified training complement or locked ODE for {label}")
    rows = [r for r in all_rows if r["trajectory_id"] in omitted]
    return (
        selected["model"],
        rows,
        {"choice": selected["artifact_sha256"], "fitting": train, "pool": data},
    )


def _columns(model: dict, signals: list, q: Question) -> list[np.ndarray]:
    """Compute affine contrasts using the solver, never future observations."""
    predicted = forecast.predict(model, signals)
    masked = [
        {k: v for k, v in e.items() if k != "initial"}
        | {
            "trajectory_id": f"train_contrast_{i}",
            "targets": {n: [x] * len(e["time"]) for n, x in e["initial"].items()},
        }
        for i, e in enumerate(signals)
    ]
    fit, spec = model["fit"], model["spec"]
    names = sorted(fit["scales"])
    grid = solver.replay_grid(fit["rk4_substeps"])[1]
    ode = solver._Rollout(spec["graph"], spec["formula"], names, grid)
    records = [ode.record(r) for r in solver._rows(masked, "train")]
    p = fit["parameters"]

    def rollout(params: dict) -> np.ndarray:
        values = ode.run(records, [params[k] for k in ode.parameters])
        return np.concatenate([y[names.index(q.output)] for y, _ in values])

    # These are algebraic bases for a statistical diagnostic only. A point
    # with a gain set to zero need not meet the production admission checks.
    parent = np.concatenate([r[q.output] for r in predicted])
    if not np.array_equal(rollout(p), parent):
        raise ValueError("Analysis solver disagrees with locked predictions")
    if q.gain in q.common or len(set(q.common)) != len(q.common) or not p[q.gain]:
        raise ValueError("Expected a unique active gain")
    null = rollout(p | {q.gain: 0.0})
    response = parent - null
    common = [rollout(p | {k: p[k] + 1.0}) - parent for k in q.common]
    # Falsification check for bookkeeping errors, not a proof of linearity.
    probe = rollout(p | {q.gain: 0.5 * p[q.gain]} | {k: p[k] + 0.25 for k in q.common})
    if not np.allclose(
        probe, null + 0.5 * response + 0.25 * sum(common), atol=1e-9, rtol=1e-11
    ):
        raise ValueError("Non-affine response or unreliable replay")
    if q.instantaneous:
        common.append(np.concatenate([r[q.instantaneous] for r in predicted]))
    matrix = np.column_stack((null, response, *common))
    return np.split(matrix, np.cumsum([len(e["time"]) for e in signals])[:-1])


def score(
    blocks: list[np.ndarray],
    times: list[np.ndarray],
    values: list[np.ndarray],
    sigma: float,
    length_fraction: float,
    positive: bool,
    illustrate: bool = False,
) -> dict:
    """Use one shared set of nuisance coefficients across all events."""
    parts, raw = [], []
    for block, t, y in zip(blocks, times, values, strict=True):
        # Initial readings are conditioned on and never scored.
        if len(t) < 2 or not np.all(np.diff(t) > 0) or y.shape != t.shape:
            raise ValueError("Need aligned event observations and increasing times")
        residual = y - block[:, 0]
        data = np.column_stack((residual, block[:, 1:]))
        raw.append(data[1:])
        parts.append(whiten(t[1:], data[1:], sigma, length_fraction * (t[-1] - t[0])))
    z = np.vstack(parts)
    c = contrast(z[:, 0], z[:, 1], z[:, 2:])
    result = {
        **asdict(c),
        "sigma": sigma,
        "length_fraction": length_fraction,
        "log_bf": [
            float(log_bf(c.score, c.information, sd=sd, positive=positive))
            for sd in SPREAD
        ],
    }
    if illustrate:
        # Show the same two projected columns in the original output units.
        # These diagnostics use the observations and are never forecasts.
        n = z[:, 2:]
        norms = np.linalg.norm(n, axis=0)
        scales = np.where(norms > 0, norms, 1)
        weights, _, rank, _ = np.linalg.lstsq(n / scales, z[:, :2], rcond=None)
        if rank != c.rank:
            raise ValueError("Unstable rank in contrast plot")
        result["events"] = []
        for t, y, block, part in zip(times, values, blocks, raw, strict=True):
            projected = part[:, :2] - (part[:, 2:] / scales) @ weights
            result["events"].append(
                {
                    "time": t[1:].tolist(),
                    "observed": y[1:].tolist(),
                    "predicted": (block[1:, 0] + block[1:, 1]).tolist(),
                    "adjusted_observed": projected[:, 0].tolist(),
                    "adjusted_effect": projected[:, 1].tolist(),
                }
            )
    return result


def compare(model: dict, rows: list[dict], q: Question) -> dict:
    """Compute conditional evidence at a prespecified grid of discrepancy laws."""
    blocks = _columns(model, [forecast.inputs(e) for e in rows], q)
    times = [np.asarray(e["time"]) for e in rows]
    values = [np.asarray(e["targets"][q.output]) for e in rows]
    scale = model["fit"]["scales"][q.output]
    return {
        "question": question_record(q),
        "gain": model["fit"]["parameters"][q.gain],
        "equations": model["spec"]["formula"]["equations"],
        "parameters": model["fit"]["parameters"],
        "scale": scale,
        "initializers": model["spec"]["formula"]["initializers"],
        "peak_change": {
            r["trajectory_id"]: float(np.max(np.abs(b[1:, 1])))
            for r, b in zip(rows, blocks, strict=True)
        },
        "grid": [
            score(
                blocks,
                times,
                values,
                s * scale,
                length,
                q.positive,
                illustrate=(s == NOISE[1] and length == LENGTH[1]),
            )
            | {"sd_fraction": s}
            for s in NOISE
            for length in LENGTH
        ],
    }


def run(root: Path, revised: Path | None, source: Path | None) -> dict:
    """Resume by simulation and training fold with frozen upstream identities."""
    if (revised is None) != (source is None):
        raise ValueError("Supply both archive roots or neither")
    cases = panel() if source else {}
    loaded = {k: archive(revised, source, k) for k in cases}
    files = [
        __file__,
        specification_contrast.__file__,
        specification_simulation.__file__,
        forecast.__file__,
        solver.__file__,
        _input.__code__.co_filename,
        checkpoint.__code__.co_filename,
    ]
    plan = sealed_write(
        root / "plan.json",
        {
            "scripts": {
                Path(f).name: sha256(Path(f).read_bytes()).hexdigest() for f in files
            },
            "python": platform.python_version(),
            "versions": {
                n: version(n)
                for n in (["numpy", "scipy"] + (["casadi"] if cases else []))
            },
            "archives": {k: v[2] for k, v in loaded.items()},
            "questions": {
                k: [question_record(q) for q in qs] for k, qs in cases.items()
            },
            "noise": list(NOISE),
            "lengths": list(LENGTH),
            "spread": list(SPREAD),
            "training_only": True,
        },
    )
    key = plan["artifact_sha256"]
    control = checkpoint(root, "simulation", key, specification_simulation.simulate)
    bank = checkpoint(root, "mixture", key, specification_simulation.rate_panel)
    results = {}
    for label, qs in cases.items():
        model, rows, _ = loaded[label]
        results[label] = [
            checkpoint(root, f"{label}/{q.gain}", key, partial(compare, model, rows, q))
            for q in qs
        ]
    return sealed_write(
        root / "results.json",
        {
            "plan": key,
            "simulation": control,
            "mixture": bank,
            "comparisons": results,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--revised", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    with _lock(args.root):
        result = run(args.root, args.revised, args.source)
    print(json.dumps({"result": result["artifact_sha256"], "training_only": True}))


if __name__ == "__main__":
    main()
