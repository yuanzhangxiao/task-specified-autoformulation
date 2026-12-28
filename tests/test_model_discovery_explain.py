"""Physical evidence belongs to one frozen mathematical model only."""

from dataclasses import asdict, replace

from scripts.feedback_paths import graph
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.model_discovery import describe, explain, inputs, pipeline
from scripts.process_evidence.coordinates import Link
from tests.test_model_discovery_inputs import fresh, sketches
from tests.test_model_discovery_pipeline import one
from tests.test_process_evidence_coordinates import varying


def test_separate_identity_and_pinned_equations(tmp_path, monkeypatch):
    one(monkeypatch)
    packet, s, d = fresh(tmp_path)
    u = pipeline.run(packet, s, d)
    pin = u[ids.DIGEST]
    tag = explain.run(packet, s, d, pin)
    report = ids.read(d / "interpretation.json", tag)
    name = report["mapping"]["revision"]["forecast"]
    row = report["models"][name]
    assert row["formal_support"] and row["identity"] == "unestablished"
    assert len(row["equations"]) == 3
    assert row["equations"][0].startswith("dy1/ds")
    assert report["aliases"]["u1"]["channel"] == "drive"
    assert report["selection"] == pin and report["time_divisor"] > 0
    assert tag == explain.run(packet, s, d, pin, verify=True)
    assert u == pipeline.run(packet, s, d, verify=True)


def test_no_name_transfer_to_a_modified_graph(tmp_path):
    p, r, _ = fresh(tmp_path)
    q = inputs.load(p, r)
    b = q.data.brief
    a = sketches(b)
    records = inputs.sketches(b, a)
    q = replace(q, records=records)
    model = graph.from_sketch(b, records[0]["answer"])
    trial = {"option": {"model": locks.plain(asdict(model))}}
    assert explain.hypotheses(q, trial)[0]["roles"] == {"z1": "stretch"}
    trial["option"]["model"]["hidden"][0] = "stock"
    assert not explain.hypotheses(q, trial)


def test_named_functions_and_readout():
    b, _, _ = varying()
    link = Link("odds", "ratio", "mixed", 1.0, "u1", "y1")
    eq = describe.equations(
        b,
        {
            "option": {"readout": asdict(link)},
            "result": {"theta": [0.1] * len(link.names)},
        },
    )
    assert "y1³" in eq[0] and "log" in eq[3] and "log" in eq[4]
    assert describe.term("log", "x", 0.5) == "asinh(x/0.5)"
