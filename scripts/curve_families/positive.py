"""Controlled substitution of known families, independently of any LLM."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import fit, parents, run

# Independent synthetic fixtures. Fixed common rate in all controls.
RATE = 0.45
TRUTHS = ("linear", "product", "attenuation", "oscillation")
SUPPLIED = ("X/(1+Y**2)", "sin(X)*exp(-Y**2)", "tanh(X+Y)")
POLICIES = ("refit", "small", "wide", "progressive", "three_shapes", "supplied")


def _coefficients(t, u, v, truth: str):
    """Integrate a linear filter of continuous inputs by Gauss-Legendre quadrature."""
    x, w = np.polynomial.legendre.leggauss(16)
    q = 0.5 * (1 + x)
    dt = np.diff(t)[:, None]

    def line(a):
        return a[:-1, None] + np.diff(a)[:, None] * q

    left, right = line(u), line(v)
    a, b = np.tanh(left), np.tanh(right)
    h = {
        "linear": np.zeros_like(a),
        "product": 0.9 * a * b,
        "attenuation": 0.4 * (3 * a) / (1 + (3 * b) ** 2),
        "oscillation": 0.7 * np.sin(3 * a) * np.exp(-((3 * b) ** 2)),
    }[truth]
    rhs = np.stack([np.ones_like(a), left, right, h], axis=2)
    weights = dt * 0.5 * w * np.exp(-RATE * dt * (1 - q))
    delta = np.einsum("ij,ijk->ik", weights, rhs)
    out = np.zeros((len(t), 4))
    for i, h in enumerate(np.diff(t)):
        out[i + 1] = np.exp(-RATE * h) * out[i] + delta[i]
    return out


def simulate(truth: str, seed: int, n: int):
    """Independent schedules with zero starts and no observation noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(65) / 8
    rows, design = [], []
    for j in range(n):
        knots = rng.uniform(-1, 1, (2, 8))
        knots[:, 0] = [(-1) ** j, (-1) ** (j // 2)]
        u, v = [np.interp(t, np.arange(9), np.r_[0.0, p]) for p in knots]
        features = _coefficients(t, u, v, truth)
        obs = features @ np.array([0.12, 0.35, -0.31, 1])
        rows.append(
            {
                "trajectory_id": f"train_{j:03d}",
                "time": t.tolist(),
                "inputs": {"u": u.tolist(), "v": v.tolist()},
                "auxiliaries": {},
                "covariates": {},
                "targets": {"y": obs.tolist()},
            }
        )
        design.append(features[:, :3])
    return rows, np.vstack(design)


def make(truth: str) -> dict:
    """Fit the affine part. Hide the truth and its name from search."""
    rows, matrix = simulate(truth, 107, 10)
    theta = np.linalg.lstsq(
        matrix, np.concatenate([r["targets"]["y"] for r in rows]), rcond=None
    )[0]
    spec = {
        "graph": {
            "variable_types": {"y": "differential"},
            "sources": {"y": ["u", "v", "y"]},
            "initializers": {"y": {"mode": "observed_initial", "channel": "y"}},
        },
        "formula": {
            "equations": {"y": f"a+b*u+c*v-{RATE}*y"},
            "parameters": dict(zip("abc", theta.tolist(), strict=True)),
            "initializers": {},
        },
        "evidence": {"assignments": []},
    }
    contract = {
        "targets": ["y"],
        "mode": "system",
        "external_inputs": ["u", "v"],
        "auxiliaries": [],
        "required_inputs": ["u", "v"],
        "requirements": [],
        "required_paths": [],
        "directions": [],
        "target_domains": {"y": "unspecified"},
        "initialization_mode": "common_hidden_preparation",
        "descriptions": {
            "u": "first signal",
            "v": "second signal",
            "y": "system output",
        },
    }
    case = {
        "spec": spec,
        "contract": contract,
        "target": "y",
        "rows": rows,
        "drivers": ["u", "v", "y"],
        "prompt": "A signed output responds to two prescribed signals.",
    }
    slots, patterns, meta = parents.samples(case)
    return {"case": case, "slots": slots, "patterns": patterns, **meta}


def score(spec: dict, new_rows: list[dict], sd: float) -> float:
    """Only the initial observation reaches the numerical solver."""
    model = solver._Rollout(spec["graph"], spec["formula"], ["y"], 8)
    rows = solver._rows(new_rows, "train")
    masked = [
        r.model_copy(update={"targets": {"y": (r.targets["y"][0],) * len(r.time)}})
        for r in rows
    ]
    values = model.run(
        [model.record(r) for r in masked],
        [spec["formula"]["parameters"][k] for k in model.parameters],
    )
    return float(
        np.mean(
            [
                np.mean(((a[0, 1:] - r.targets["y"][1:]) / sd) ** 2)
                for (a, _), r in zip(values, rows, strict=True)
            ]
        )
    )


def control(root: Path, truth: str, pin: str) -> dict:
    box = make(truth)
    parent = locks.stage(root, "reference", pin, partial(fit.reference, box["case"]))
    stored = {}
    for arm in POLICIES:
        route = "proposed" if arm == "supplied" else arm
        idea = {"forms": list(SUPPLIED)} if arm == "supplied" else {}
        path = root / arm
        path.mkdir(exist_ok=True)
        key = content_hash([pin, arm, idea])
        stored[arm] = locks.stage(
            path,
            "result",
            key,
            partial(run.matched, path, key, box, parent, route, idea),
        )
    # The out-of-sample controls are generated after freezing all choices.
    rows, _ = simulate(truth, 418, 6)
    scale = parent["report"]["fit"]["scales"]["y"]
    record = {
        "parent": {
            "selected": box["case"]["spec"],
            "scores": parent["scores"],
            "solves": 0,
            "edits": [],
        },
        **stored,
    }
    return {
        arm: {
            "training": s["scores"]["nmse"],
            "fresh": score(s["selected"], rows, scale),
            "terms": s["edits"],
            "solves": s["solves"],
        }
        for arm, s in record.items()
    }


def experiment(root: Path) -> dict:
    with _lock(root):
        pin = locks.pin(
            root,
            {"family_list": list(SUPPLIED), "truths": list(TRUTHS)},
            {
                "procedure": run.identity(),
                "control": content_hash(Path(__file__).read_text()),
            },
        )
        cases = {}
        for name in TRUTHS:
            folder = root / name
            folder.mkdir(exist_ok=True)
            key = content_hash([pin, name])
            row = locks.stage(
                folder, "scores", key, partial(control, folder, name, key)
            )
            cases[name] = row
            print(name, {k: v["fresh"] for k, v in row.items()}, flush=True)
        return sealed_write(
            root / "summary.json",
            {
                "plan": pin,
                "cases": cases,
                "source": "Manually supplied families. No LLM calls.",
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    print(experiment(cli.parse_args().root)["artifact_sha256"])
