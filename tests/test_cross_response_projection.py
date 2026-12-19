"""End-to-end tests of shared-gain fitting on analytic controls."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import trajectory_function_fitting as tf
from scripts.cross_response import measure as me
from scripts.cross_response import projection, structure


def controls(scale=1.0, label="angle", rate=1.0, sign=1):
    """One inactive and one ramp input. The correct output integrates the ramp."""
    names = [label, "position"]
    c = {"targets": names, "external_inputs": ["drive"], "required_inputs": ["drive"]}
    g = {
        "variable_types": dict.fromkeys(names, "differential"),
        "sources": {n: ["drive"] for n in names},
        "initializers": {n: {"mode": "observed_initial", "channel": n} for n in names},
    }
    form = {
        "equations": {label: "k*drive", "position": "h*drive"},
        "initializers": {},
        "parameters": {"k": scale * sign / rate, "h": 2.0 / rate},
    }
    parent = {
        "contract": c,
        "layout": {"inputs": ["drive"], "initial": names},
        "status": "selected",
        "guarded": False,
        "artifact_sha256": "fixture",
        "fit": {
            "rk4_substeps": 2,
            "status": "fitted",
            "scales": {label: scale, "position": 1.0},
        },
    }
    model = structure.bind(
        parent,
        {"graph": g, "formula": form, "evidence": {}},
        form["parameters"],
        "ramp",
    )
    rows = []
    for j in range(2):
        t = np.linspace(0, 4, 17)
        rows.append(
            {
                "trajectory_id": f"train_{j}",
                "time": (t * rate).tolist(),
                "inputs": {"drive": (j * t).tolist()},
                "auxiliaries": {},
                "covariates": {},
                "targets": {
                    label: (scale * (10.0 - j * t**2 / 2)).tolist(),
                    "position": (1 + j * t**2).tolist(),
                },
            }
        )
    return model, rows


def analyse(m, rows):
    f = m["fit"]
    c = m["contract"]
    y = c["targets"]
    e = tf._Rollout(m["spec"]["graph"], m["spec"]["formula"], y, 4)
    pred = e.run(
        [e.record(r) for r in tf._rows(rows, "train")],
        [f["parameters"][n] for n in e.parameters],
    )
    curves = {
        r["trajectory_id"]: {
            "trajectory_id": r["trajectory_id"],
            "time": r["time"],
            "observed": r["targets"],
            "predicted": dict(zip(y, v.tolist(), strict=True)),
        }
        for r, (v, _) in zip(rows, pred, strict=True)
    }
    return me.describe(c, rows, {"curves": list(curves.values())}, f["scales"]), curves


@pytest.mark.parametrize(
    "scale,name,rate", [(1, "angle", 1), (1000, "distance", 60), (0.01, "x", 0.1)]
)
def test_isolated_profile_recovers_training_and_new_schedule(scale, name, rate):
    m, rows = controls(scale, name, rate)
    ref, curves = analyse(m, rows)
    (p,) = me.priorities(ref)
    assert p["target"] == name
    before = deepcopy(m)
    trial, info = projection.profile(m, rows, curves, ref, p)
    assert m == before and info["keys"] == ["k"]
    assert trial["fit"]["parameters"] == pytest.approx(
        {"k": -scale / rate, "h": 2.0 / rate}
    )
    new, _ = analyse(trial, rows)
    assert me.preserved(ref, new, p) == [] and me.lookup(new, p)["resolved"]
    newrow = deepcopy(rows[1])
    newrow["trajectory_id"] = "train_challenge"
    newrow["inputs"]["drive"] = [2.0] * len(newrow["time"])
    _, curves = analyse(trial, [rows[0], newrow])
    assert curves["train_challenge"]["predicted"][name] == pytest.approx(
        scale * (10 - 2 * np.array(newrow["time"]) / rate)
    )


def test_shared_gain_and_binding_failures():
    m, rows = controls(sign=-1)
    assert not me.priorities(analyse(m, rows)[0])
    m2 = deepcopy(m)
    m2["spec"]["formula"]["equations"]["position"] = "k*drive+h"
    assert structure.isolated(m2, rows, "angle") == []
    with pytest.raises(ValueError, match="Unbound"):
        structure.verify(m2)
    with pytest.raises(ValueError, match="affine"):
        projection.basis(m, rows, "angle", ["h"])
    pair = {"target": "angle"}
    with pytest.raises(ValueError, match="Unknown external"):
        structure.expand(m, rows, pair, "angle", "direct", None)
    child = structure.expand(m, rows, pair, "drive", "filtered", 4.0)
    assert (
        child["spec"]["graph"]["sources"]["angle"]
        != m["spec"]["graph"]["sources"]["angle"]
    )
    assert analyse(child, rows)[1] == analyse(m, rows)[1]
