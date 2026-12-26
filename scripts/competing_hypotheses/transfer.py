"""Stress a generic memory claim when neither explanation contains the truth."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from scipy.stats import chi2, ncx2

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.formal_task import Path as InputPath
from autoformalism.research.formal_task import Task
from scripts.graph_release import locks
from scripts.graph_release.bayes import Branch
from scripts.ordered_assessment.storage import export
from scripts.pathway_assessment import inference, questions
from scripts.pathway_assessment.public import public_code

from . import evaluation
from .controls import Control
from .grammar import compile_program
from .numerics import response

SEED = 710334
RATE = 32.0
SIGMA = 0.25
C = (0.0, 0.025, 0.25)


def contract(x: str = "x", u: str = "u", y: str = "y") -> Task:
    """Declare only roles and one memory obligation for this artificial example."""
    return Task.model_validate(
        {
            "interpolation": "piecewise_linear",
            "target_access": "initial_only",
            "supplied_histories": "inputs_and_auxiliaries",
            "parameters": "shared",
            "observation_error": "unspecified",
            "initialization": "common_hidden_preparation",
            "channels": [
                {"name": y, "unit": "", "role": "targets"},
                *(
                    {
                        "name": v,
                        "unit": "",
                        "role": "external_inputs",
                        "use": "required",
                    }
                    for v in (x, u)
                ),
            ],
            "mechanisms": [{"source": x, "target": y, "kind": "memory"}],
        }
    )


def drives(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Two independent linear splines for each of four experiments."""
    knots = np.column_stack((np.zeros(8), rng.normal(size=(8, 5))))
    t = np.linspace(0, 1, 41)
    signals = np.array([np.interp(t, t[::8], v) for v in knots]).reshape(2, 4, -1)
    return t, signals


def compile_design(task: Task, t: np.ndarray, signals: np.ndarray) -> Control:
    """Realize a scalar path grammar at a fixed rate. The first sample is exact."""
    drivers = task.names("external_inputs")
    if (
        len(task.names("targets")) != 1
        or t.ndim != 1
        or len(t) < 2
        or signals.ndim != 3
        or signals.shape[0] != len(drivers)
        or signals.shape[-1] != len(t)
        or t[0] != 0
        or np.any(signals[:, :, 0] != 0)
        or task.names("auxiliaries")
        or any(
            not isinstance(m, InputPath) or m.source not in drivers
            for m in task.mechanisms
        )
    ):
        raise ValueError("Expected independent zero-start scalar input paths")
    program = compile_program(task)
    (y,) = task.names("targets")
    terms = {}
    for key, v in zip(drivers, signals, strict=True):
        terms[f"{key}/{y}"] = (v, RATE * response(t, v, RATE))
    drift = np.tile(1 - np.exp(-RATE * t), (signals.shape[1], 1))
    bank = []
    for graph in program.bank:
        columns = [drift]
        for slot, mode in graph.choice.items():
            direct, lag = terms[slot]
            if mode in ("direct", "both"):
                columns.append(direct)
            if mode in ("lag", "both"):
                columns.append(lag)
        matrix = np.column_stack([v[:, 1:].ravel() for v in columns]) / SIGMA
        bank.append(Branch(graph.key, graph.facts, np.zeros(len(matrix)), matrix))
    labels = {
        r.key: tuple(r.key not in g.fails for g in program.bank)
        for r in program.requirements
    }
    return Control(program.bank, tuple(bank), labels)


def distance(b: Branch, target: np.ndarray) -> float:
    """Post-simulation audit of coverage in standard deviations."""
    d = target - b.mu
    coef = np.linalg.lstsq(b.loadings, d, rcond=None)[0]
    return float(np.linalg.norm(d - b.loadings @ coef))


def assess(
    c: Control, mean: np.ndarray, noise: np.ndarray, truth: dict[str, bool]
) -> dict:
    """Hold the residual test and the observations common across both arms."""
    if truth.keys() != c.labels.keys() or any(
        type(x) is not bool for x in truth.values()
    ):
        raise ValueError("Need independent truth labels for every requirement")
    truth = truth | {"entire": all(truth.values())}
    masks = {
        "deletion": np.array([h.base for h in c.roster]),
        "expanded": np.ones(len(c.bank), bool),
    }
    fit = inference.compare(
        c.bank,
        noise + mean,
        probabilities=evaluation.weights(c, masks["expanded"]),
        alpha=evaluation.ALPHA,
    )
    gaps = np.array([distance(b, mean) for b in c.bank])
    result = {}
    for name, mask in masks.items():
        subset = evaluation.restrict(fit, mask, evaluation.weights(c, mask))
        labels = {k: tuple(np.asarray(v)[mask].tolist()) for k, v in c.labels.items()}
        report = questions.summarize(subset, labels)
        answers = {}
        errors = np.zeros(len(noise), bool)
        for key, a in (report.components | {"entire": report.entire}).items():
            answers[key], wrong = evaluation._metric(a, np.full(len(noise), truth[key]))
            errors |= wrong
        result[name] = {
            "size": int(mask.sum()),
            "gap": float(gaps[mask].min()),
            "answers": answers,
            "any_wrong": int(errors.sum()),
        }
    # Here one graph spans every tested direction, so no survivor in the
    # expanded arm is exactly a rejection by the shared residual test.
    if min(fit.branch_df) != 0 or not np.array_equal(
        fit.survives.any(axis=1), fit.common_p >= evaluation.ALPHA / 2
    ):
        raise ArithmeticError("Missing the encompassing linear model")
    cutoff = chi2.isf(evaluation.ALPHA / 2, fit.common_df)
    result["predicted_empty"] = float(ncx2.sf(cutoff, fit.common_df, gaps.min() ** 2))
    return result


def simulate(index: int, n: int) -> dict:
    """Construct truth independently of the candidate labels or predictions."""
    if n < 1:
        raise ValueError("Need positive replication count")
    rng = np.random.default_rng([SEED, index])
    t, signals = drives(rng)
    x, u = signals
    control = compile_design(contract(), t, signals)
    noise = rng.normal(size=(n, u[:, 1:].size))
    # Closed-form propagation for each linear interval, independent of the
    # matrix exponential used to construct the candidate observation laws.
    z = np.zeros_like(x)
    for i, h in enumerate(np.diff(t)):
        inc = -np.expm1(-RATE * h)
        z[:, i + 1] = (
            z[:, i]
            + inc * (x[:, i] - z[:, i])
            + (x[:, i + 1] - x[:, i]) * (1 - inc / (RATE * h))
        )
    return {
        f"{kind}/{c}": assess(
            control,
            (w + u + c * u**2)[:, 1:].ravel() / SIGMA,
            noise,
            {"use/x": True, "use/u": True, "mechanism/1/memory": kind == "lag"},
        )
        for kind, w in (("lag", z), ("instant", x))
        for c in C
    }


def run(root: Path, *, smoke: bool = False) -> dict:
    """Cache a complete paired block per randomized design."""
    cfg = {
        "name": "rival_transfer_v1",
        "smoke": smoke,
        "seed": SEED,
        "rate": RATE,
        "sd": SIGMA,
        "alpha": evaluation.ALPHA,
        "quadratic": C,
        "n": 8 if smoke else 512,
        "designs": 1 if smoke else 16,
    }
    paths = (
        "graph_release/topology",
        "graph_release/bayes",
        "graph_release/causal_assess",
        *(
            "pathway_assessment/" + n
            for n in (
                "__init__",
                "inference",
                "geometry",
                "specification",
                "questions",
                "public",
            )
        ),
        *(
            "competing_hypotheses/" + n
            for n in (
                "__init__",
                "generation",
                "lag",
                "grammar",
                "numerics",
                "controls",
                "evaluation",
                "transfer",
            )
        ),
    )
    with _lock(root):
        plan = locks.pin(root, cfg, public_code(paths))
        designs = [
            locks.stage(root, f"design_{i:02d}", plan, partial(simulate, i, cfg["n"]))
            for i in range(cfg["designs"])
        ]
        digest = export(
            root / "results.json", {"plan": plan, "config": cfg, "designs": designs}
        )
        return {"plan": plan, "digest": digest, "designs": len(designs)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    print(json.dumps(run(a.root, smoke=a.smoke), indent=2))
