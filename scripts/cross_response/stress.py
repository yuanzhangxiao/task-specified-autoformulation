"""Known-equation controls for exact protection, including a tied coefficient.

The only arguments to the editor are the supplied flawed incumbent and its fitting
events. The mechanism flag and hidden time scales belong to this evaluator.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import candidate_fitting as fitting
from autoformalism.research import integrated_forecast as forecast
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import audit, controls, design, policy, strict, structure


def cascade(t, u, rate):
    """Integrate the second of two serial linear memories of a linear spline."""
    # State (area, downstream, upstream, input, slope).
    a = np.zeros((5, 5))
    a[0, 1] = a[3, 4] = 1
    a[1, 1:3] = a[2, 2:4] = (-rate, rate)
    x = np.asarray([0.0, u[0], u[0], u[0], 0.0])
    ts, dt = np.unique(np.diff(t), return_inverse=True)
    propagators = [expm(h * a) for h in ts]
    values = [0.0]
    for i, j in enumerate(dt):
        x[3:] = u[i], (u[i + 1] - u[i]) / ts[j]
        x = propagators[j] @ x
        values.append(x[0])
    return np.array(values)


def fixture(kind: str, tau: float, rescale: bool):
    """Keep the task, fitting schedules and predictor blind to the generator."""
    if kind not in {"tied", "one", "two", "confounded", "correct"}:
        raise ValueError("Unknown control")
    m, rows, held = controls.fixture(
        tau, rescale=rescale, correct=kind == "correct", confounded=kind == "confounded"
    )
    if kind not in {"tied", "two"}:
        return m, rows, held
    spec, contract = m["spec"], m["contract"]
    form = spec["formula"]
    params = form["parameters"]
    y = next(k for k, v in spec["graph"]["sources"].items() if len(v) == 2)
    b = next(x for x in spec["graph"]["sources"] if x != y)
    u = spec["graph"]["sources"][b][0]
    d = next(x for x in spec["graph"]["sources"][y] if x != u)
    if kind == "tied":
        # One positive coefficient drives both target contrasts.
        factor = params.pop("g") / params["j"]
        form["equations"][y] = f"k*{d}+{factor}*j*{u}"
    else:
        for row in [*rows, *held]:
            t = np.asarray(row["time"])
            force = np.asarray(row["inputs"][u])
            trend = np.asarray(row["inputs"][d])
            result = row["targets"][y][0] + params["k"] * controls._area(t, trend)
            delayed = cascade(t, force, params["j"] / tau)
            row["targets"][y] = (result - params["g"] * delayed).tolist()
    support = fitting.analyze_support(contract, spec, rows)
    e = fitting._Engine(contract, spec, rows, support, 0)
    m["fit"], _ = e.replay({"parameters": params})
    m["pin"] = content_hash(rows)
    m.pop("artifact_sha256")
    m["artifact_sha256"] = content_hash(m)
    structure.verify(m)
    return m, rows, held


def fit(folder, scope, model, rows):
    """Use identical nomination, optimizers and decision rules for all controls."""
    first = policy.experiment(folder, scope, model, rows)
    pair = first["diagnostic"]["primary"]
    attempts = []
    allowed = []
    if pair:
        ref, curves = audit.baseline(model, rows)
        ref["curves"] = list(curves.values())
        allowed = structure.isolated(model, rows, pair["target"])
        if allowed:
            for slot in range(design.SLOTS):
                item = locks.stage(
                    folder,
                    f"private-{slot}",
                    scope,
                    lambda slot=slot: strict.refit(
                        model, rows, ref, pair, allowed, slot
                    ),
                )
                if item["slot"] != slot:
                    raise ValueError("Unexpected control slot")
                attempts.append(item)
    keys = {"public": content_hash(rows), "parent": model["artifact_sha256"]}
    second = keys | {"primary": pair, "attempts": attempts}
    options = strict.compare(model, keys | {"experiment": first}, second)
    return {
        "experiment": first,
        "isolated": second,
        "permitted": allowed,
        "models": {k: v["id"] if v else None for k, v in options.items()},
    }


def _assess(model, events, decision):
    sample = decision["isolated"]
    options = strict.compare(
        model,
        {
            "public": sample["public"],
            "parent": model["artifact_sha256"],
            "experiment": decision["experiment"],
        },
        sample,
    )
    if decision["models"] != {k: v["id"] if v else None for k, v in options.items()}:
        raise ValueError("Wrong locked model")
    items = {
        "original": None,
        "joint": policy.candidate(decision["experiment"]),
        **options,
    }
    inputs = [forecast.inputs(q) for q in events]
    parent = forecast.predict(model, inputs)
    out = {}
    for k, item in items.items():
        chosen = item["model"] if item else model
        protected = []
        if sample["primary"]:
            y = sample["primary"]["target"]
            protected = [c for c in model["contract"]["targets"] if c != y]
        pred = forecast.predict(chosen, inputs)
        equal = all(
            a[c] == b[c] for a, b in zip(pred, parent, strict=True) for c in protected
        )
        if k in options and not equal:
            raise ValueError("Control changed a protected output")
        challenge = controls.challenge(chosen, events)
        out[k] = {
            "choice": item["id"] if item else None,
            "extra_states": structure.complexity(chosen)[0]
            - structure.complexity(model)[0],
            "unchanged": equal if protected else None,
            "contrast_errors": [p["relative_rmse"] for p in challenge["contrasts"]],
            **{n: challenge[n] for n in ("nmse", "expected", "passed")},
        }
    return {
        "permitted": decision["permitted"],
        "nominated": sample["primary"] is not None,
        "arms": out,
    }


def run(root):
    cases = [
        ("correct", 0.0),
        ("confounded", 0.0),
        ("tied", 0.0),
        ("one", 0.0),
        ("one", 0.7),
        ("one", 3.1),
        ("one", 6.7),
        ("two", 1.3),
        ("two", 3.1),
    ]
    specs = {
        f"{kind}-{i}-{int(rescale)}": (kind, tau, rescale)
        for i, (kind, tau) in enumerate(cases)
        for rescale in [False, True]
    }
    code = {
        "method": strict.implementation(),
        "fixtures": {
            p.name: content_hash(p.read_text())
            for p in [Path(__file__), Path(controls.__file__)]
        },
    }
    with _lock(root):
        plan = locks.pin(root, locks.plain(specs), code)
        all_fits = {}
        for lab, settings in specs.items():
            m, x, _ = fixture(*settings)
            folder = root / lab
            folder.mkdir(exist_ok=True)
            scope = content_hash([plan, lab, m, x])
            all_fits[lab] = fit(folder, scope, m, x)
            print(lab, all_fits[lab]["models"], flush=True)
        lock = sealed_write(root / "decisions.json", {"plan": plan, "fits": all_fits})
        scores = {}
        for lab, settings in specs.items():
            m, _, held = fixture(*settings)
            scores[lab] = _assess(m, held, all_fits[lab])
        return sealed_write(
            root / "summary.json",
            {
                "decisions": lock["artifact_sha256"],
                "design": locks.plain(specs),
                "scores": scores,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.out)["artifact_sha256"])
