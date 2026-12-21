"""Exercise the method with a different number of inputs, names and dynamics."""

import numpy as np

from scripts.curve_families import subsets
from scripts.equal_expansion import fit, menus, study


def test_three_input_change_of_coordinates():
    inputs = ("kick", "bias", "ramp")
    target = "response"
    graph = {
        "variable_types": {target: "differential"},
        "sources": {target: [*inputs, target]},
        "initializers": {target: {"mode": "observed_initial", "channel": target}},
    }
    equation = "base+r*kick+s*bias+h*ramp-1.1*response"
    template = {
        "target": target,
        "drivers": [*inputs, target],
        "spec": {
            "graph": graph,
            "formula": {
                "equations": {target: equation},
                "parameters": dict.fromkeys(["base", "r", "s", "h"], 0.0),
                "initializers": {},
            },
            "evidence": {"assignments": []},
        },
        "contract": {
            "external_inputs": list(inputs),
            "targets": [target],
            "target_domains": {target: "unspecified"},
        },
    }
    t = np.linspace(0, 3, 18)
    rows = []
    for j in range(4):
        rng = np.random.default_rng(100 + j)
        z = rng.uniform(-1, 1, (3, len(t)))
        z[:, 0] = 0
        z[:, 1] = 1
        rows.append(
            {
                "trajectory_id": f"train_{j:03d}",
                "time": t.tolist(),
                "inputs": dict(zip(inputs, z.tolist(), strict=True)),
                "targets": {target: [0.0] * len(t)},
                "auxiliaries": {},
                "covariates": {},
            }
        )
    term = "sin(tanh(kick)+tanh(bias))"
    matrix, _ = subsets.design(rows, target, inputs, (term,), 1.1, 1.0)
    data = (matrix @ np.array([-1.1, 0.2, 2.1, 1.0, -0.9])).reshape(4, -1) * np.sqrt(
        len(rows) * (len(t) - 1)
    )
    for record, observations in zip(rows, data, strict=True):
        record["targets"][target][1:] = observations.tolist()
    box = study.prepare_parent(template, rows, 1.1)
    options = menus.portfolio(box["slots"], {"status": "unavailable"}, ["sin(X+Y)"])
    chosen = fit.solve(box, box["decay"], options["wide"], options["20b"])
    assert fit.selected(chosen)["training"] < 1e-12
    assert fit.selected(chosen)["terms"][0]["arguments"] == ["kick", "bias"]
    assert chosen["primary_supports"] == menus.charge(len(options["wide"]), 2)
