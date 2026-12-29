"""Verify portable forecasts without refitting or reading future targets."""

from dataclasses import asdict

import numpy as np
import pytest

from autoformalism.benchmarks.audited_release import seal
from autoformalism.research.integrated_forecast import inputs as schedule
from scripts.formal_evaluation import identity as ids
from scripts.function_comparison import submission as s
from scripts.model_discovery import inputs
from scripts.process_evidence.coordinates import Link
from tests.test_function_revision_policy import prepared
from tests.test_model_discovery_inputs import fresh
from tests.test_process_evidence_coordinates import varying


def test_affine_readout_and_guarded_discrepancy(monkeypatch):
    b, rows, d = varying()
    spec = Link("linear", "level", "linear", 1.0, "u1", "y1")
    q = schedule(rows[0])
    fit = {
        "option": {"readout": asdict(spec)},
        "result": {"theta": [0.01, 0.2, -0.15], "issues": []},
    }
    model = {"settings": d.info, "fit": fit}
    issued, audit = s.checked(b, model, q)
    assert not issued["fallback"] and audit["max_sd"] < 1e-5
    reference = s.comparison(b, model, q)
    monkeypatch.setattr(
        s, "comparison", lambda *_: reference + 0.002 * d.info["sd"]["position"]
    )
    out, log = s.checked(b, model, q)
    assert out["fallback"] and log["max_sd"] > s.BOUND
    assert np.allclose(out["targets"]["position"], q["initial"]["position"])


def test_compact_selected_model_and_hidden_preparation():
    data, old = prepared(lambda x: x**5)
    fit = {"option": {"model": old["model"]}, "result": old["result"]}
    case = {
        "primary": "p",
        "settings": data.data.data.info,
        "inputs": {"training": {}},
        "packet": "demo",
        ids.DIGEST: "x",
        "strategies": {
            "p": {
                "forecast": "i",
                "selected": {"i": {"fit": fit}, "junk": {"fit": None}},
            }
        },
    }
    model = s.compact(case)
    assert model["fit"] == fit and "junk" not in str(model)
    out, audit = s.checked(data.data.brief, model, schedule(data.data.rows[0]))
    assert not out["fallback"] and audit["max_sd"] < s.BOUND
    assert not s.compact(case, eligible=False)["fit"]
    fit["result"]["issues"] = ["failed"]
    with pytest.raises(ValueError):
        s.compact(case)


def test_submission_on_invented_inputs_only(tmp_path):
    public = tmp_path / "public"
    (public / "packets").mkdir(parents=True)
    packet, request, _ = fresh(public / "packets")
    problem = inputs.load(packet, request)
    q = schedule(problem.data.rows[0])
    slot = ids.content_hash([packet.name, 0, q])
    requests = {"packet": packet.name, "batch": [{"slot": slot, "schedule": q}]}
    seal(public / "requests" / (packet.name + ".json"), requests)
    model = {
        "primary": None,
        "packet": packet.name,
        "inputs": {"training": inputs.files(packet)},
        "settings": problem.data.data.info,
        ids.DIGEST: "x",
    }
    data = s.compact(model)
    key = ids.content_hash(data)
    directory = tmp_path / "portable"
    ids.write(directory / (key + ".json"), data)
    args = (public, directory, "demo.s0", packet.name, key, tmp_path / "out")
    report = s.run(*args)
    assert report["audit"][slot]["issues"]
    assert report == s.run(*args, verify=True)
    with pytest.raises(ValueError):
        s.run(*args[:2], "../demo", *args[3:])
    (packet / "train.json").write_text("{}")
    with pytest.raises(ValueError):
        s.run(*args)
