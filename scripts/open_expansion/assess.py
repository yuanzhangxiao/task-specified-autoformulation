"""Post-selection scoring of sealed synthetic systems, with no return to search."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.curve_families import subsets
from scripts.equal_expansion import study
from scripts.graph_release import locks

from . import access, design, experiment, formula, novelty, profile, search, simulator

PROBES = 6219139
METHODS = (
    "common",
    "deterministic",
    "20b",
    "combined",
    "time",
    "full",
    "registry",
    "20b_old",
    "combined_old",
)
ATOL = 1e-5
APPROX = 0.01


def _normalized_error(model: dict, law: simulator.Law) -> float:
    """Compare the entire fitted forcing, including changes in linear gains."""
    u, v = np.random.default_rng(PROBES).uniform(-1, 1, (2, 1024))
    xy = {"u": np.tanh(u), "v": np.tanh(v)}
    extra = law.value(xy["u"], xy["v"])
    beta = model["beta"]
    residual = (beta[0] - 0.12) + (beta[1] - 0.35) * u + (beta[2] + 0.31) * v - extra
    for g, t in zip(beta[3:], model["terms"], strict=True):
        residual += g * design.rate(t, xy)
    return float(np.linalg.norm(residual) / np.linalg.norm(extra))


def single(problem: profile.Problem, t: dict) -> dict:
    """Replay a profiled term by itself at its original inner parameters."""
    col = problem.design.weights * problem.design.column(t)
    a = np.column_stack((problem.matrix, col))
    fixed = problem.matrix.shape[1]
    expected = search._direct(a, problem.target, fixed, (0,))
    beta = subsets.coefficients(a, problem.target, fixed, (0,), expected)
    return {"beta": beta, "terms": [t], "loss": expected}


def control(law: simulator.Law, train: search.Training) -> dict:
    """Fit the actual family blindly with respect to its generating coefficients."""
    axis = train.axis if train.pair == ("u", "v") else train.axis[::-1]
    offer = profile.optimize(train.problem, law.form(), ("u", "v"), axis, "supplied")
    if offer["status"] != "fitted":
        raise ArithmeticError("Expected a runnable control")
    return single(train.problem, offer)


def _layout(box: dict, rows: list[dict], order: int):
    # No post-initial target measurements are supplied to the integrator.
    signals = [{"inputs": r["inputs"], "time": r["time"]} for r in rows]
    inputs = tuple(box["case"]["contract"]["external_inputs"])
    return design.build(
        signals, inputs, box["slots"], box["decay"], box["scale"], order
    )


def _score(
    model: dict,
    law: simulator.Law,
    train: profile.Problem,
    grids: tuple,
    observed: np.ndarray,
    scale: float,
) -> dict:
    """Recheck the training decision and forecast starts before using later outputs."""
    rows = train.design
    beta = np.asarray(model["beta"])
    trained = train.matrix @ beta[: train.matrix.shape[1]]
    for g, t in zip(beta[train.matrix.shape[1] :], model["terms"], strict=True):
        trained += rows.weights * rows.column(t) * g
    check = float(np.square(trained - train.target).sum())
    if not np.isclose(check, model["loss"], atol=2e-11, rtol=1e-7):
        raise ArithmeticError("Training loss differs after serialization")
    result = {"train": check, "terms": len(model["terms"])}
    try:
        preds = [np.array(g.predict(observed[:, 0].tolist(), model)) for g in grids]
        primary, refined = preds
        error = (primary - observed[:, 1:]) / scale
        values = np.mean(error**2, axis=1)
        check_values = np.mean(((refined - observed[:, 1:]) / scale) ** 2, axis=1)
        if not np.isfinite([values, check_values]).all():
            raise ArithmeticError("Nonfinite loss")
        result.update(
            status="ok",
            nmse=float(values.mean()),
            events=values.tolist(),
            refined_nmse=float(check_values.mean()),
            max_grid_delta=float(np.max(np.abs(primary - refined)) / scale),
        )
    except (formula.DomainError, ArithmeticError):
        result.update(status="invalid_forecast", nmse=None)
    try:
        rate = _normalized_error(model, law)
        result["relative_rate"] = rate if np.isfinite(rate) else None
    except (formula.DomainError, ArithmeticError):
        result["relative_rate"] = None
    return result


def _profile_audit(
    law: simulator.Law, p: profile.Problem, offers: list[dict]
) -> list[dict]:
    """Separate offering a close single term from selecting one in the final model."""
    summary = []
    for t in offers:
        out = {"status": t["status"]}
        if t["status"] == "fitted":
            try:
                err = _normalized_error(single(p, t), law)
                if np.isfinite(err):
                    out["relative_rate"] = err
            except (formula.DomainError, ArithmeticError):
                pass
        summary.append(out)
    return summary


def score(i: int, record: dict) -> dict:
    law = simulator.draw()[i]
    box = record["box"]
    if (
        box["case"]["target"] != "y"
        or box["case"]["contract"]["external_inputs"] != ["u", "v"]
        or box["case"]["rows"] != simulator.simulate(i)
    ):
        raise ValueError("Observed training data differ from the blinded system")
    train = search.Training.make(record)
    positive = control(law, train)
    fresh = simulator.simulate(i, forecast=True)
    fine = simulator.simulate(i, forecast=True, order=64)
    observations = np.array([r["targets"]["y"] for r in fresh])
    other = np.array([r["targets"]["y"] for r in fine])
    delta = float(np.max(np.abs(observations - other)) / box["scale"])
    grids = tuple(_layout(box, fresh, k) for k in (32, 64))
    result = {
        "law": asdict(law),
        "form": law.form(),
        "scale": box["scale"],
        "simulator_max_delta": delta,
        "supplied_model": positive,
    }
    scores = {}

    def evaluate(model):
        key = content_hash(model)
        if key not in scores:
            scores[key] = _score(
                model, law, train.problem, grids, observations, box["scale"]
            )
        return scores[key]

    result["supplied_score"] = evaluate(positive)
    result["extra"] = {
        "scores": {
            m: evaluate(record["extra"][m]["winner"]) for m in ("20b", "combined")
        },
        "20b_profiles": _profile_audit(
            law, train.problem, record["extra"]["20b"]["offers"]
        ),
    }
    result["draws"] = {}
    for k, decision in record["decisions"].items():
        models = decision["choices"]["models"] | {
            "registry": decision["registry"]["winner"]
        }
        if set(models) != set(METHODS):
            raise ValueError("Missing staged decision")
        result["draws"][k] = {
            "scores": {m: evaluate(models[m]) for m in METHODS},
            "20b_profiles": _profile_audit(
                law, train.problem, decision["20b"]["offers"]
            ),
        }
    return result


def _plan(root: Path) -> tuple[dict, dict]:
    # This is the only entry point for the scored panel. Both primary and
    # extra controls must have a complete frozen ledger before simulation.
    decisions, records = experiment.load(root)
    registry = access.load(root, records)
    extra = novelty.load(root, records)
    plan = {
        "choices": decisions["artifact_sha256"],
        "registry": registry["artifact_sha256"],
        "extra": extra["artifact_sha256"],
        "module": content_hash(Path(__file__).read_text()),
        "methods": list(METHODS),
        "schedules": simulator.FRESH,
        "probe_seed": PROBES,
    }
    return plan, records


def _one(args: tuple) -> tuple[str, str]:
    folder, pin, i, record = args
    key = study.case(i)
    result = locks.stage(
        folder, key, content_hash([pin, key]), lambda: score(i, record)
    )
    return key, content_hash(result)


def assess(root: Path, workers: int) -> dict:
    cfg, records = _plan(root)
    folder = root / "scored"
    with _lock(folder):
        plan = sealed_write(folder / "plan.json", cfg)
        pin = plan["artifact_sha256"]
        args = [(folder, pin, i, records[study.case(i)]) for i in range(len(records))]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = dict(pool.map(_one, args))
        return sealed_write(folder / "summary.json", {"plan": pin, "items": results})


def load(root: Path) -> tuple[dict, dict]:
    cfg, records = _plan(root)
    folder = root / "scored"
    plan = sealed_read(folder / "plan.json")
    saved = sealed_read(folder / "summary.json")
    if (
        plan != {**cfg, "artifact_sha256": content_hash(cfg)}
        or saved["plan"] != plan["artifact_sha256"]
        or set(records) != set(saved["items"])
    ):
        raise ValueError("Wrong score ledger")
    for key, row in records.items():
        scored = sealed_read(folder / (key + ".json"))
        if scored["plan"] != content_hash([saved["plan"], key]) or saved["items"][
            key
        ] != content_hash(scored["value"]):
            raise ValueError("Score checkpoint changed")
        row["score"] = scored["value"]
    return saved, records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    summary = assess(args.root, args.workers)
    if load(args.root)[0] != summary:
        raise RuntimeError("Score read-back failed")
    print(summary["artifact_sha256"], len(summary["items"]))
