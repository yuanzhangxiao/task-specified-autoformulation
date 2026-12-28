"""Repeat the optimizer on numerically equal inputs with no physical names."""

import json

import pytest

from autoformalism.benchmarks.audited_release import read_seal
from scripts.formal_evaluation import identity as ids
from scripts.mechanism_integration import anonymity
from scripts.model_discovery import construct, inputs, pipeline
from tests.test_model_discovery_inputs import fresh, sketches
from tests.test_model_discovery_pipeline import one


def test_anonymized_construction_and_refit(tmp_path, monkeypatch):
    p, r, d = fresh(tmp_path)
    root = tmp_path / "public"
    x = root / "inputs" / p.name
    x.parent.mkdir(parents=True)
    p.rename(x)
    spec = root / "requests" / "masked" / (p.name + ".json")
    spec.parent.mkdir(parents=True)
    b = inputs.load(x, r).data.brief
    spec.write_text(json.dumps(json.loads(r.read_bytes()) | {"sketches": sketches(b)}))
    a = inputs.load(x, spec)
    e = anonymity.erase(a, read_seal(x / "observation.json"))
    assert not e.data.brief.text and not set(b.keys.values()) & set(
        e.data.brief.keys.values()
    )
    assert e.records[0]["answer"]["hypothesis"] == "opaque"
    assert construct.nominate_all(e) == construct.nominate_all(a)
    one(monkeypatch)
    model = pipeline.run(x, spec, d, controls=True)
    args = (root, d, tmp_path / "out", "masked", p.name, model[ids.DIGEST])
    name, tag = anonymity.reproduce((*args, False))
    assert anonymity.reproduce((*args, True)) == (name, tag)
    assert name == "masked/" + p.name
    with pytest.raises(ValueError, match="differs"):
        anonymity.reproduce((*args[:-1], "1" * 64, True))
