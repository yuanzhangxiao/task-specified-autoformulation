"""Standalone operation packets, without a benchmark contract or fitted model."""

import json

import numpy as np
import pytest
from pydantic import ValidationError

from scripts.shape_arguments import nominate, portability, screen


def example():
    # Exact exponential integration on linear input segments.
    rng = np.random.default_rng(711)
    q, w = np.polynomial.legendre.leggauss(24)
    t = np.linspace(0, 2, 36)
    r = 0.23
    h = t[1] - t[0]
    rows = []
    for _ in range(6):
        a, b = rng.uniform(-1, 1, (2, len(t)))

        def at_nodes(x):
            return x[:-1, None] + np.diff(x)[:, None] * (q + 1) / 2

        x, y = np.tanh(at_nodes(a)), np.tanh(at_nodes(b))
        force = 0.7 + 2 * at_nodes(a) + np.sin(3 * x * y)
        delta = force @ (w * h / 2 * np.exp(r * h * (q - 1) / 2))
        z = [2.0]
        for d in delta:
            z.append(z[-1] * np.exp(-r * h) + d)
        rows.append(
            {
                "time": t.tolist(),
                "inputs": {"feed": a.tolist(), "load": (5 * b + 7).tolist()},
                "targets": {"pressure": z},
            }
        )
    return {
        "target": "pressure",
        "train": rows,
        "decay": r,
        "operations": {
            "first": "sin(T)",
            "second": "unavailable(T)",
            "third": "T;open()",
        },
        "coordinates": {
            "feed": {"center": 0, "scale": 1},
            "load": {"center": 7, "scale": 5},
        },
    }


def test_nomination_cli_resume_and_invalid_slots(tmp_path):
    request = example()
    path = tmp_path / "input.json"
    path.write_text(json.dumps(request))
    result = nominate.run(path, tmp_path / "locked")
    assert result["first"]["ranking"][0]["choices"][0]["argument"] == screen.PRODUCT
    assert result["second"]["status"] == "unknown_operation"
    assert result["third"]["status"] == "invalid_operation"
    assert result == nominate.run(path, tmp_path / "locked")
    path.write_text(json.dumps(request | {"decay": 0.5}))
    with pytest.raises(ValueError, match="frozen artifact"):
        nominate.run(path, tmp_path / "locked")


def test_duplicate_coordinates_and_no_signal():
    request = example()
    request["coordinates"]["copy"] = request["coordinates"]["load"]
    for event in request["train"]:
        event["inputs"]["copy"] = event["inputs"]["load"]
    result = nominate.nominate(nominate.Request.model_validate(request))
    assert result["first"]["status"] == "tied_pairs"
    assert result["first"]["top_pairs"] == 2
    request["pair"] = ["load", "feed"]
    for event in request["train"]:
        event["targets"]["pressure"] = [0.0] * len(event["time"])
    result = nominate.nominate(nominate.Request.model_validate(request))
    assert result["first"]["status"] == "uninformative"
    assert not result["first"]["ranking"][0]["choices"]


@pytest.mark.parametrize(
    "override",
    [
        {"target": "feed"},
        {"validation": []},
        {"pair": ["load", "load"]},
        {"pair": ["a", "b"]},
        {"decay": float("nan")},
    ],
)
def test_reject_unknown_data_and_bad_roles(override):
    with pytest.raises(ValidationError):
        nominate.Request.model_validate(example() | override)


def test_signal_names_and_measurement_units():
    packet = example()
    pair = ["load", "feed"]
    entry = {
        "box": {
            "slots": packet["coordinates"],
            "decay": packet["decay"],
            "case": {"rows": packet["train"], "target": packet["target"]},
        },
        "evidence": {"argument_order": pair},
    }
    reply = {"forms": list(packet["operations"].values())}
    original = nominate.nominate(
        nominate.Request.model_validate(packet | {"pair": pair})
    )
    after = portability.transform(entry, reply)
    compared = nominate.nominate(nominate.Request.model_validate(after))
    for k in original:
        a, b = (r[k]["ranking"][0] for r in (original, compared))
        assert a["drivers"] != b["drivers"]
        assert a["status"] == b["status"]
        for x, y in zip(a["choices"], b["choices"], strict=True):
            assert x["argument"] == y["argument"]
            assert x["score"] == pytest.approx(y["score"], abs=5e-13)
