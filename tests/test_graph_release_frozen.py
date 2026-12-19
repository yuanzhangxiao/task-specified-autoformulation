"""The outer freeze must preserve refusals, safety and scientific scope."""

import json
from copy import deepcopy

import numpy as np
import pytest

from scripts.graph_release import frozen as s
from tests.test_graph_release_bounded import fixture
from tests.test_graph_release_construct import PROMPT, records
from tests.test_graph_release_guard import TWO, _pair


def test_public_cli_decision_and_replay_with_heldout_targets_rejected(tmp_path, capsys):
    rows = records()
    (tmp_path / "proposer_prompt.txt").write_text(PROMPT + " u must influence y.")
    (tmp_path / "train.json").write_text(json.dumps({"name": "train", "rows": rows}))
    root = tmp_path / "decision"
    s.main(["fit", "--public", str(tmp_path), "--root", str(root)])
    assert json.loads(capsys.readouterr().out)["models"]
    export = s.fit_packet(root, tmp_path)
    assert export == s.sealed_read(root / "export.json")
    source = tmp_path / "signals.json"
    source.write_text(json.dumps([s.inputs(rows[0])]))
    out = tmp_path / "y.json"
    s.main(
        [
            "predict",
            "--events",
            str(source),
            "--out",
            str(out),
            "--export",
            str(root / "export.json"),
        ]
    )
    assert s.sealed_read(out)["predictions"][0]["y"] == pytest.approx(
        rows[0]["targets"]["y"]
    )
    for change in ["review", "payload"]:
        altered = deepcopy(export)
        altered[change] = None
        with pytest.raises(ValueError):
            s.predict(altered, [s.inputs(rows[0])])
    with pytest.raises(ValueError):
        s.predict(export, [rows[0]])
    with pytest.raises(ValueError):
        s.predict(export, [s.inputs(rows[1])], alternative=-1)
    with pytest.raises(ValueError, match="frozen"):
        s.fit_packet(root, tmp_path, rule="paired")


def test_hidden_cancellation_and_unread_instructions_are_withheld(tmp_path):
    p = (
        TWO + " u must affect b through a hidden state."
        " Error bound for a=.0001. Error bound for b=.0001."
    )
    o = s.fit(tmp_path / "hidden", p, _pair())
    assert o["route"] == "abstain" and o["payload"] is None
    assert o["action"] == "review_forecast_guard" and "hidden_missing" in o["reason"]
    o = s.fit(tmp_path / "unsupported", PROMPT + " Do something else.", records())
    assert o["route"] == "abstain" and o["action"] == "clarify_unread_instruction"


def test_admissible_bounded_recovery_uses_its_own_guard_and_exports(tmp_path):
    text, rows = fixture()
    o = s.fit(tmp_path, text, rows)
    assert o["route"] == "warning" and o["engine"] == "bounded"
    assert o["review"]["verdict"] == "pass" and o == s.fit(tmp_path, text, rows[::-1])
    assert s.predict(o, [s.inputs(rows[1])])[0]["y"] == pytest.approx([10, 10.9])
    assert len(s.summary(o)["models"]) == 1
    with pytest.raises(ValueError):
        s.predict(o, [rows[1]])


def test_known_aliases_are_disclosed(tmp_path):
    rows = records(same=True)
    out = s.fit(tmp_path, PROMPT, rows)
    assert out["aliases"] == [["u", "v"]]
    assert out["route"] == "warning"
    assert out["action"] == "inseparable_supplied_signals"


def test_resolution_alarm_survives_no_legacy_claim(tmp_path):
    rows = records(n=12)
    for r in rows:
        r["targets"]["y"] = [10000.000000000004] * 17
    p = PROMPT + " u cannot affect y. Gaussian SD for y=1e-12."
    o = s.fit(tmp_path, p, rows)
    assert o["action"] == "resolve_measurement_or_assessment"
    assert o["evidence"]["reason"] == "measurement_precision" and o["payload"] is None
    assert "prohibition_contradicted" not in json.dumps(o)


@pytest.mark.parametrize("rule", ["gaussian", "paired"])
def test_challenged_or_permitted_with_measured_starts(tmp_path, rule):
    rows = records(n=24)
    for i, r in enumerate(rows):
        v = np.linspace(0, 1, 17) * (i + 1)
        r["inputs"] = {"u": v.tolist()}
        r["targets"] = {"y": (2.0 + v).tolist()}
    for phrase, expected in (("cannot", "abstain"), ("must", "original")):
        p = PROMPT + f" u {phrase} affect y. Gaussian SD for y=.01."
        o = s.fit(tmp_path / phrase, p, rows, rule=rule)
        assert o["evidence"]["status"] == "assessed"
        if expected == "abstain":
            assert o["route"] == "abstain" and o["action"] == "review_prohibition"
            assert o["evidence"]["review"]["review_only"]["examples"]
        else:
            assert o["route"] in ("original", "warning") and not o["unmet"]
            assert s.predict(o, [s.inputs(rows[1])])[0]["y"] == pytest.approx(
                rows[1]["targets"]["y"]
            )
