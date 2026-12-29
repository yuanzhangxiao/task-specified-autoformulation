"""Disallow unrequested transfers, profile changes and scientific fallback credit."""

from types import SimpleNamespace

import pytest

from scripts.discovery_llm import protocol as p
from scripts.discovery_llm.dialogue import Dialogue
from scripts.function_revision import deploy, runner
from scripts.model_discovery import cli
from tests.test_process_evidence_interpret import B


@pytest.mark.parametrize(
    "flags",
    [
        ["--function-expansion"],
        ["--function-expansion", "library", "--repetition", "0"],
        ["--function-reply", "unused", "wrong"],
        ["--function-expansion", "library", "--function-reply", "unused", "wrong"],
        ["--function-expansion", "library", "--llm-feedback"],
        ["--function-expansion", "library", "--order", "feedback"],
        ["--function-expansion", "--model", "gpt-oss-120b", "--verify", "--live"],
    ],
)
def test_incompatible_modes_fail_before_opening_a_packet(flags):
    with pytest.raises(ValueError, match="Check expansion mode"):
        cli.main(["fit", "packet", "request", "destination", *flags])


def test_require_same_profile_when_resuming_an_online_base(tmp_path):
    profile = p.profile("gpt-oss-120b", 1)
    base = {
        "language": {
            "profile": profile,
            "turns": [{"draws": [{"response_id": "before"}]}],
        }
    }
    assert runner._profile(base, "auto", None, None) == profile
    assert runner._profile(base, "library", None, None) is None
    with pytest.raises(ValueError, match="same language"):
        runner._profile(base, "auto", "gpt-oss-120b", 2)
    with pytest.raises(ValueError, match="Select a model"):
        runner._profile({}, "auto", None, None)
    with pytest.raises(ValueError, match="No new model"):
        runner._profile(base, "library", "gpt-oss-120b", None)
    dialog = runner._dialogue(tmp_path, profile, base, False, False, None)
    assert dialog.ids == {"before"}


def test_no_fit_and_algebraic_fit_cannot_spend_an_invitation(tmp_path):
    stopped = runner._unsupported(None, None)
    assert not stopped["gate"]["ask"] and stopped["selected"] is None
    primary = {
        "fit": {"option": {"readout": {"input": "u1"}}, "result": {"loss": 0.2}},
        "assessment": {"grade": "unresolved"},
    }
    kept = runner._unsupported(primary, None)
    assert kept["gate"] == {"ask": False, "reason": "algebraic_readout"}
    assert kept["selected"]["result"] == primary["fit"]["result"]
    assert kept["effort"]["logical_calls"] == kept["effort"]["starts"] == 0
    dialog = Dialogue(tmp_path / "language", p.profile("gemma-4-31b-it", 0))
    dialog.received["unexpected"] = {}
    with pytest.raises(ValueError, match="No language turn"):
        runner._unsupported(primary, dialog)


def test_neither_missing_fit_nor_failure_can_support_a_forecast(monkeypatch):
    q = {"time": [0, 1, 2], "initial": {"position": -0.3}}
    t = SimpleNamespace(brief=B)

    def unavailable(*_):
        raise ArithmeticError("ill-conditioned trajectory")

    monkeypatch.setattr(deploy, "_simulate", unavailable)
    for winner in (None, {"source": "proposal"}):
        row = deploy.answer(t, {"selected": winner, "supported": True}, q)
        assert row["served"] == "persistence" and not row["supported"]
        assert row["issues"] and row["curve"]["fallback"]
        assert row["curve"]["targets"]["position"] == [-0.3] * 3
