"""Keep the compact message comparison blind and require all physical replies."""

import json

import numpy as np
import pytest

from scripts.curve_families import grammar, search
from scripts.interaction_evidence import challenge, compact, forecast, transfer
from tests.test_prompt_20b_transport import reply, run


def test_untuned_draw_is_joint_distinct_and_legal():
    laws = challenge.draw()
    challenge.draw.cache_clear()
    assert laws == challenge.draw()
    assert len(set(laws)) == challenge.COUNT == 12
    slots = {k: {"text": k} for k in ("u", "v")}
    for truth in laws:
        grammar.bind(grammar.compile_shape(truth), 3, "u", "v")
        assert not forecast.similarity(slots, list(search.families("wide", 0)), truth)[
            "match"
        ]
    box = challenge.training(0)
    assert set(box["slots"]) == set(slots)
    fresh, _ = challenge.simulate(0, challenge.FRESH, 2)
    assert fresh[0]["inputs"] != box["case"]["rows"][0]["inputs"]
    fit = forecast.oracle(box, laws[0], fresh)
    assert np.isfinite(fit["fresh"]) and fit["fresh"] < 1e-6
    with pytest.raises(ValueError):
        challenge.simulate(-1, 0, 1)


@pytest.mark.parametrize("group", ["random", "crossed"])
def test_pair_hides_simulator_and_requires_unmodified_prompts(
    tmp_path, monkeypatch, group
):
    challenge.draw()
    monkeypatch.setattr(transfer, "N", 2)
    monkeypatch.setattr(compact, "identity", lambda: {"code": 10})
    i = compact.freeze(tmp_path, group)
    assert i == compact.freeze(tmp_path, group)
    root = tmp_path / group
    with pytest.raises(ValueError, match="Incomplete"):
        compact.answers(root)

    def mock(_, body):
        text = body["messages"][1]["content"]
        assert "case-" not in text and "train_" not in text
        for formula in challenge.draw():
            assert formula not in text
        result = {"first": "sin(X-Y)", "second": "X**5", "third": "X*Y"}
        return reply(body, json.dumps(result))

    run(root / "20b", mock)
    code, out = compact.answers(root)
    assert code == i["artifact_sha256"]
    for j in range(2):
        a = out[f"case-{j:02d}"]["answers"]
        assert a["plain"]["seed"] == a["guided"]["seed"] == 100 + j
        assert a["plain"]["forms"] == ["sin(X-Y)", "X*Y"]
    monkeypatch.setattr(compact, "identity", lambda: {"code": 11})
    with pytest.raises(ValueError, match="Changed"):
        compact.answers(root)
