"""No domain dictionary, channel-order convention or measurement heuristic."""

import pytest

from autoformalism.research.explicit_policies import facts


@pytest.mark.parametrize("symbol", ["ramp", "Xm_6", "v", "A12"])
def test_literal_symbols_and_conflicting_directives(symbol):
    sentence = f"Use input {symbol}. Keep level nonnegative. Omit {symbol}."
    actual = facts(sentence, ["level", "LEVEL"], ["other", symbol])
    assert actual == {
        "inputs." + symbol: {"value": "unresolved", "evidence": "L1"},
        "nonnegative.level": {"value": "explicit", "evidence": "L2"},
    }
    assert (
        facts(f"Never use {symbol} in the model.", [], [symbol])["inputs." + symbol][
            "value"
        ]
        == "forbidden"
    )


@pytest.mark.parametrize(
    "line",
    [
        "Run the filter with a causal path.",
        "Use causal initialization if the sensors start late.",
        "If convenient, include a prior, but use causal initialization.",
        "Every hidden state must not have causal initialization.",
        "Use both inputs in the equations.",
        "If active, keep height nonnegative.",
        "Height is nonnegative.",
        "Omit pump when possible.",
        "The hidden initial values are shared parameters for group A.",
        "All equations and parameters are shared across trials.",
        "Use pump to color the chart.",
        "Use these inputs in the equations.",
        "Use all inputs except pump.",
        "The first packet reports a nonnegative rate.",
    ],
)
def test_no_invention(line):
    assert not facts(line, ["height"], ["pump", "b", "a"])


def test_direct_instructions_are_independent():
    source = """Initialise all states causally.
    Latent starting conditions must be identical across all trials.
    Use both inputs in the model. k >= 0."""
    d = facts(source, ["k"], ["signal", "offset"])
    assert {k: v["value"] for k, v in d.items()} == {
        "causal_initialization": "explicit",
        "hidden_preparation": "common",
        "inputs.signal": "required",
        "inputs.offset": "required",
        "nonnegative.k": "explicit",
    }

    assert (
        facts(
            "Filtering is optional, but every state must have a causal initialization.",
            [],
            [],
        )["causal_initialization"]["value"]
        == "explicit"
    )


def test_transfer_prompt_has_no_case_name_or_label(tmp_path):
    import json

    from scripts import probe_policy_language as probe

    cases = [
        {
            "id": "private_" + str(i),
            "text": t,
            "targets": ["w"],
            "external_inputs": ["q"],
            "expected": {"inputs": {"q": "secret"}},
        }
        for i, t in enumerate(("Supply q.", "q is optional."))
    ]
    idx = probe.prepare(tmp_path, cases)
    plan = probe.transport.worker.load_manifest(tmp_path)
    assert "private_" not in str(plan) and "secret" not in str(plan)
    assert idx == probe.prepare(
        tmp_path, [dict(c, expected={}) for c in reversed(cases)]
    )
    with pytest.raises(ValueError):
        probe.prepare(tmp_path, cases[:1])

    def serve(_, body):
        obj = {
            "causal_initialization": "unspecified",
            "hidden_preparation": "unspecified",
            "inputs": {"q": "unspecified"},
            "nonnegative": {"w": "unspecified"},
        }
        return {
            "model": body["model"],
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps({"a": obj, "b": obj})},
                }
            ],
        }

    probe.transport.worker.transport.run(
        tmp_path,
        "http://127.0.0.1:1234",
        serve,
        read_manifest=probe.transport.worker.load_manifest,
    )
    assert probe.assess(tmp_path, cases, idx)["metrics"]["complete"] == [0, 2]
