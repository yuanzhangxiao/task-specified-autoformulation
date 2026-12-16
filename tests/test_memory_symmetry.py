"""The lower bound counts shared errors once, excluding the initial sample."""

import numpy as np
import pytest

from autoformalism.research import memory_symmetry as symmetry


def _case(split=False, mismatch=False):
    data = {"contract": {"targets": ["T"]}, "train": []}
    for i in range(16):
        cf = {1: 1, 2: -1, 13: 0.7}.get(i, 0)
        tf = {5: 1, 6: -1, 13: -0.7, 14: 0.7}.get(i, 0)
        j = {9: 1, 10: -1, 14: -0.7}.get(i, 0)
        error = {0: -2, 1: 1, 2: 1}.get(i, 0) if mismatch else 0
        data["train"].append(
            {
                "trajectory_id": f"train_{i:03d}",
                "time": [0, 1, 2],
                "inputs": {
                    "Cf": [1, 1 + cf, 1],
                    "Tf": [350, 350 + tf, 350],
                    "Tjf": [330, 330 + j, 330],
                },
                "targets": {
                    "T": [360 + (i == 15), 360 + cf + tf + j, 360 + j * j + error]
                },
                "auxiliaries": {},
                "covariates": {},
            }
        )
    scale = float(np.std([r["targets"]["T"] for r in data["train"]]))
    for arm in ("parent", "control", "child"):
        data[arm] = {"fit": {"scales": {"T": scale}}}
        equations = symmetry._laws(split, arm == "child")
        initial = {"pz0": "pc0", **({"pz1": "pc1"} if split else {})}
        param = ["pb", "pb0", "pb1", "pb2", "pg0", "pg1", "pq", "pr", "pr0", "pc0"]
        sources = {"T": ["Cf", "Tf", "Tjf", "T", "pz0"], "pz0": ["Cf", "pz0"]}
        if split:
            param.extend(["pr1", "pc1"])
            sources["T"].append("pz1")
            sources["pz1"] = ["Tjf", "pz1"]
        else:
            sources["pz0"].append("Tjf")
        rules = {k: {"mode": "value", "scope": "shared_training"} for k in initial}
        rules["T"] = {"mode": "observed_initial", "channel": "T"}
        if arm == "child":
            rules["revisionZ"] = {
                "mode": "map",
                "public_initials": [],
                "state_initials": [],
            }
            initial["revisionZ"] = "0"
            sources["T"].append("revisionZ")
            sources["revisionZ"] = ["T", "revisionZ"]
            param.extend(["revisionGain0", "revisionLogRate"])
        data[arm + "_spec"] = {
            "graph": {
                "variable_types": dict.fromkeys(equations, "differential"),
                "sources": sources,
                "initializers": rules,
            },
            "formula": {
                "equations": equations,
                "initializers": initial,
                "parameters": dict.fromkeys(param, 0.1),
            },
        }
    return data


@pytest.mark.parametrize("split", [False, True])
def test_projection_counts_only_orthogonal_error(split):
    assert symmetry.bound(_case(split))["training_nmse_lower_bound"] < 1e-25
    data = _case(split, mismatch=True)
    data["train"].reverse()
    report = symmetry.bound(data)
    # At the final sample (-2,1,1) is already orthogonal to the allowed span.
    sd = data["parent"]["fit"]["scales"]["T"]
    assert report["training_nmse_lower_bound"] == pytest.approx(6 / (16 * 2 * sd**2))
    assert report["identities"][0]["observed_rms_K"] == pytest.approx(6 / np.sqrt(2))


@pytest.mark.parametrize(
    "bad", ["time", "pulse", "initial", "domain", "law", "scope", "scale"]
)
def test_reject_invalid_assumptions(bad):
    data = _case()
    r = data["train"][2]
    if bad == "time":
        r["time"][1] = 0.9
    elif bad == "pulse":
        r["inputs"]["Cf"][-1] = 0
    elif bad == "initial":
        r["targets"]["T"][0] += 1
    elif bad == "domain":
        r["trajectory_id"] = "foreign_002"
    elif bad == "law":
        data["child_spec"]["formula"]["equations"]["T"] += "+T*T"
    elif bad == "scope":
        data["control_spec"]["graph"]["initializers"]["pz0"]["scope"] = "individual"
    else:
        data["parent"]["fit"]["scales"]["T"] *= 2
    with pytest.raises(ValueError):
        symmetry.bound(data)
