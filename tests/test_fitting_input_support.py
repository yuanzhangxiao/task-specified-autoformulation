"""Fitting support must depend only on the supplied graph and fitting rows."""

import json

import pytest

from autoformalism.research.fitting_input_support import analyze_support


def _example():
    contract = {
        "external_inputs": ["drive", "other"],
        "targets": ["out"],
        "required_inputs": ["drive", "other"],
        "required_paths": [
            {
                "requirement_id": "memory",
                "source": "drive",
                "target": "out",
                "kind": "delayed_path",
            }
        ],
    }
    spec = {
        "graph": {
            "variable_types": {"z": "differential", "out": "algebraic"},
            "sources": {"z": ["drive", "z"], "out": ["z"]},
            "initializers": {"z": {"mode": "value", "scope": "shared_training"}},
        },
        "formula": {
            "equations": {"z": "p**2*((drive-0.0)/1.5)-z", "out": "z"},
            "parameters": {"p": 0.5},
            "initializers": {"z": "0"},
        },
    }
    rows = [
        {
            "trajectory_id": f"train_{i}",
            "time": [0, 1, 2],
            "targets": {"out": [0, 1, 2]},
            "inputs": {"drive": [0, int(i == 2), 0], "other": [int(i == 1)] * 3},
            "auxiliaries": {},
            "covariates": {},
        }
        for i in range(3)
    ]
    return contract, spec, rows


def test_no_path_and_no_excitation_are_different():
    contract, spec, rows = _example()
    report = analyze_support(contract, spec, rows)
    assert report == analyze_support(contract, spec, rows[::-1])
    assert report["missing"] == []
    assert report["unused_inputs"] == report["missing_inputs"] == ["other"]
    assert report["inputs"]["drive"]["reachable_targets"] == ["out"]
    assert report["inputs"]["other"]["support_ids"] == ["train_1"]
    assert report["rare_events"] == ["train_2"]
    assert not report["fixed"]
    del contract["required_inputs"]
    reduced = analyze_support(contract, spec, rows[:-1])
    assert reduced["unused_inputs"] == ["other"] and not reduced["missing_inputs"]
    assert reduced["inputs"]["drive"]["status"] == "unexcited"
    assert reduced["fixed"] == {"p": 0.5}
    assert not reduced["rare_events"]
    json.dumps(reduced, allow_nan=False)


def test_direct_path_cannot_replace_required_memory():
    contract, spec, rows = _example()
    spec["graph"]["sources"]["out"] = ["drive"]
    spec["formula"]["equations"]["out"] = "drive"
    report = analyze_support(contract, spec, rows)
    assert report["missing"][0]["status"] == "missing_dynamic_path"
    contract["required_paths"][0]["source"] = "other"
    assert analyze_support(contract, spec, rows)["missing"][0]["status"] == (
        "missing_required_path"
    )


def test_constant_offset_does_not_hide_a_single_departure():
    contract, spec, rows = _example()
    for row in rows:
        row["inputs"]["drive"] = [330, 330, 330]
    result = analyze_support(contract, spec, rows)
    assert result["inputs"]["drive"]["status"] == "constant"
    assert not result["fixed"] and not result["rare_events"]
    rows[1]["inputs"]["drive"][1] = 320
    result = analyze_support(contract, spec, rows)
    assert result["inputs"]["drive"]["constant_baseline"] == 330
    assert result["rare_events"] == ["train_1"]
    rows[2]["inputs"]["drive"][1] = 340
    assert not analyze_support(contract, spec, rows)["rare_events"]


@pytest.mark.parametrize(
    ("term", "initial", "fixed"),
    [
        ("drive*abs(p)", "0", True),
        ("p*drive", "0", True),
        ("p*drive", "p", False),
        ("p*drive+p", "0", False),
        ("drive/p", "0", False),
        ("log(p)*drive", "0", False),
    ],
)
def test_only_certified_inactive_gains_are_fixed(term, initial, fixed):
    contract, spec, rows = _example()
    spec["formula"]["equations"]["z"] = f"{term}-z"
    spec["formula"]["initializers"]["z"] = initial
    assert bool(analyze_support(contract, spec, rows[:2])["fixed"]) is fixed


def test_refuse_wrong_split_missing_channel_and_unsafe_equation():
    contract, spec, rows = _example()
    with pytest.raises(ValueError, match="train"):
        analyze_support(contract, spec, [rows[0] | {"trajectory_id": "val_0"}])
    with pytest.raises(ValueError, match="roles"):
        analyze_support(contract | {"external_inputs": ["drive"]}, spec, rows)
    spec["formula"]["equations"]["z"] = "arbitrary(p, drive)-z"
    with pytest.raises(ValueError):
        analyze_support(contract, spec, rows)
