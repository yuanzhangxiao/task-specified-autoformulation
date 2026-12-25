"""Check issued trajectories independently with a matrix exponential."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from scripts.formal_evaluation import identity as ids
from scripts.transfer_hybrid import operators
from scripts.transfer_hybrid import records as r

from . import display, evidence, freeze, study


def response(mode: str, x: np.ndarray, k: float, zeta: float) -> np.ndarray:
    """Integrate the continuous state vector from zero at the left of each sample."""
    if mode == "direct":
        return x
    if mode == "integral":
        return np.c_[np.zeros(len(x)), np.cumsum(x[:, :-1], axis=1)]
    if mode == "lag":
        generator = [[-k, k], [0.0, 0.0]]
        readout = [1.0]
    elif mode in ("cascade", "adapt"):
        generator = [[-k, 0.0, k], [k, -k, 0.0], [0.0, 0.0, 0.0]]
        readout = [0.0, 1.0] if mode == "cascade" else [1.0, -1.0]
    elif mode in ("ring", "velocity"):
        generator = [[0.0, k, 0.0], [-k, -2 * zeta * k, k], [0.0, 0.0, 0.0]]
        readout = [1.0, 0.0] if mode == "ring" else [0.0, 1.0]
    else:
        raise ValueError("Unknown state dynamics")
    transition = expm(np.asarray(generator))[:-1]
    state = np.zeros((len(readout) + 1, len(x)))
    output = np.empty_like(x, dtype=float)
    for tick, signal in enumerate(x.T):
        output[:, tick] = np.matmul(readout, state[:-1])
        state[-1] = signal
        state[:-1] = transition @ state
    return output


def channel(name: str, x: np.ndarray) -> np.ndarray:
    """Interpret only a single channel or one of the three two-channel arguments."""
    tokens = re.fullmatch(r"x([1-9][0-9]?)(?:([+*-])x([1-9][0-9]?))?", name)
    if not tokens or max(int(tokens[1]), int(tokens[3] or 1)) > x.shape[-1]:
        raise ValueError("Unknown driver")
    value = x[..., int(tokens[1]) - 1]
    op = tokens[2]
    if not op:
        return value
    second = x[..., int(tokens[3]) - 1]
    if op == "*":
        return value * second
    return (value + (1 if op == "+" else -1) * second) / np.sqrt(2.0)


def replay(model: dict, normalized: np.ndarray, memory: dict) -> np.ndarray:
    """Reconstruct the additive observation law with the same safe static functions."""
    y = np.full(normalized.shape[:2], model["refit"][0], float)
    for term, gain in zip(model["pick"]["terms"], model["refit"][1:], strict=True):
        key = tuple(sorted(term.items()))
        if key not in memory:
            x = channel(term["driver"], normalized)
            if not term["after"]:
                x = operators.transform(term["op"], x, term["scale"])
            y0 = response(term["mode"], x, term["rate"], term["zeta"])
            if term["after"]:
                y0 = operators.transform(term["op"], y0, term["scale"])
            memory[key] = y0
        y += gain * memory[key]
    return y


def check(values: np.ndarray, reference: np.ndarray, sigma: float) -> float:
    """Scale the discrepancy even for small signals."""
    if (
        values.shape != reference.shape
        or not np.isfinite(values).all()
        or not sigma > 0
    ):
        raise ValueError("Invalid reconstruction")
    ratio = np.abs(values - reference) / np.maximum(sigma, np.abs(reference))
    peak = float(ratio.max())
    if not peak <= 1e-6:
        raise ValueError(f"State-space reconstruction differs by {peak:.4g}")
    return peak


def confirm(source: evidence.Source):
    for key, spec, row, _, _, summary, lock, _ in evidence.load(
        source, reproduce=False
    ):
        training = r.training(source.data, key, spec)
        est = training.split()[0]
        req = r.request(source.data, key, spec)
        if not np.array_equal(est.rms, row["scale"]):
            raise ValueError("Incorrect input scaling")
        u = req.x / est.rms
        ids_sorted = sorted(row["models"])
        pred = r.load(
            source.dest / "forecasts" / (key + ".npz"),
            lock["arrays"],
            *["p" + m for m in ids_sorted],
        )
        (y,) = r.load(source.data / "vault" / (key + ".npz"), spec["answers"], "y")
        sigma = float(np.std(training.full.y))
        cache = {}
        maximum = diff = 0.0
        signals = 0
        for name, original in zip(ids_sorted, pred, strict=True):
            model = row["models"][name]
            if name in lock["issues"]:
                # A fallback cannot verify the ODE.
                continue
            actual = replay(model, u, cache)[:, req.cut :]
            maximum = max(maximum, check(actual, original, sigma))
            errors = [
                float(np.linalg.norm(p - r0) ** 2 / (sigma * sigma * len(r0)))
                for p, r0 in zip(actual, y, strict=True)
            ]
            published = summary["scores"][name]
            if not np.allclose(errors, published["events"], rtol=1e-6, atol=1e-10):
                raise ValueError("Record score differs")
            loss = math.fsum(errors) / len(errors)
            diff = max(
                diff, abs(loss - published["mean"]) / max(1.0, abs(published["mean"]))
            )
            signals += actual.size
        yield (
            key,
            {
                "models": len(ids_sorted),
                "fallbacks": len(lock["issues"]),
                "checked_points": signals,
                "max_scaled_response_error": maximum,
                "max_scaled_nmse_error": diff,
            },
        )


def run(
    root: Path, destination: Path, result: str | None, earlier: Path | None
) -> dict:
    if earlier is not None:
        if result:
            raise ValueError("Specify a single study")
        sheet = ids.read(root / "past-summary.json", display.OLD_MAIN)
        paths = [(earlier, root / "development")]
    else:
        report = ids.read(root / "outcomes.json", result)
        sheet = ids.read(root / "fresh-summary.json", report["primary"])
        paths = [freeze.paths(root, label) for label in study.enrollment(root)]
    records = {}
    for (data, dest), link in zip(paths, sheet["inputs"], strict=True):
        source = evidence.Source(data, dest, link["scores"], link["independent"])
        for k, row in confirm(source):
            if k in records:
                raise ValueError("Duplicate output")
            records[k] = row
    metrics = {
        x: sum(v[x] for v in records.values())
        for x in ("models", "fallbacks", "checked_points")
    }
    for x in ("max_scaled_response_error", "max_scaled_nmse_error"):
        metrics[x] = max(v[x] for v in records.values())
    saved = ids.write(
        destination,
        {
            "source": ids.sha(Path(__file__)),
            "scores": sheet[ids.DIGEST],
            "outputs": records,
            "summary": metrics,
        },
    )
    return {ids.DIGEST: saved[ids.DIGEST], **metrics}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("target", type=Path)
    options = p.add_mutually_exclusive_group(required=True)
    options.add_argument("--earlier", type=Path)
    options.add_argument("--outcomes")
    a = p.parse_args()
    print(run(a.root, a.target, a.outcomes, a.earlier))
