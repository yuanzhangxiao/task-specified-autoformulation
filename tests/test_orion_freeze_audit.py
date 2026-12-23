"""Independent checks of the training review with small synthetic records only."""

import io
import json
import math
from copy import deepcopy
from hashlib import sha256
from zipfile import ZipFile

import pytest

from scripts import orion_freeze_audit as audit


def row():
    return {
        "time": [0, 1, 4],
        "trajectory_id": "train_0",
        "targets": {"a": [0, 1, 2], "b": [2, 4, 6]},
        "inputs": {"u": [0, 1, 1]},
        "auxiliaries": {},
        "covariates": {},
    }


def packet(name):
    r = row()
    r["external_inputs"] = r.pop("inputs")
    r["fixed_covariates"] = r.pop("covariates")
    value = {"name": name, "rows": [r]}
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return json.dumps({"value": value, "sha256": sha256(raw).hexdigest()}).encode()


def test_training_only_and_start_only():
    (r,) = audit.read_rows(packet("train"))
    assert r == row()
    x = audit.request(r)
    assert x["initial"] == {"a": 0, "b": 2}
    assert x.keys() == {"initial", "time", "inputs", "auxiliaries", "covariates"}
    r["targets"]["a"][1] = 1000
    assert x == audit.request(r)
    with pytest.raises(ValueError, match="training packet"):
        audit.read_rows(packet("other"))


def test_pooled_scale_includes_starts_and_loss_omits_them():
    sd = audit.scales([row(), {"targets": {"a": [0, 0], "b": [1, 1]}}])
    assert sd["a"] == pytest.approx(0.8)
    assert audit.loss([0, 1, 2], [99, 1, 4], sd["a"]) == pytest.approx(3.125)
    with pytest.raises(ValueError, match="Undefined"):
        audit.scales([{"targets": {"zero": [0.1] * 19}}])
    for curve in ([0, 2], [0, 2, math.inf], [math.nan, 1, 1]):
        with pytest.raises(ValueError, match="Invalid curve"):
            audit.loss([0, 1, 2], curve, 1)


def test_equal_target_weights_and_start_domain_guards():
    r = row()
    series, expected = {}, {}
    for k, pred, nmse in (("a", [0, 1, 4], 3.0), ("b", [3, 4, 6], 0.0)):
        key = r["trajectory_id"], k
        series[key] = {
            "time": r["time"],
            "observed": r["targets"][k],
            **dict.fromkeys(audit.ARMS, pred),
        }
        expected[key] = {
            "training_sd": audit.scales([r])[k],
            "event_mean": 1.5,
            **dict.fromkeys(audit.ARMS, nmse),
        }

    def calculate(measured):
        return audit.score_events(
            [r],
            audit.scales([r]),
            series,
            expected,
            measured,
            {"a": "nonnegative", "b": "positive"},
        )

    assert calculate({"a"})["mean"]["final"] == pytest.approx(1.5)
    with pytest.raises(ValueError, match="measured start"):
        calculate({"a", "b"})
    series["train_0", "b"]["final"] = [0, 4, 6]
    with pytest.raises(ValueError, match="domain"):
        calculate({"a"})
    series["train_0", "b"]["observed"] = [3, 4, 6]
    with pytest.raises(ValueError, match="observation"):
        calculate({"a"})


def test_panel_preserves_roles_and_whole_columns():
    r = row()
    other = deepcopy(r)
    other["targets"] = {"x": r["targets"]["a"], "y": r["targets"]["b"]}
    assert audit.panel([r, r]) == audit.panel([other, other])
    mixed = deepcopy(other)
    mixed["targets"] = {"x": other["targets"]["y"], "y": other["targets"]["x"]}
    assert audit.panel([r, r]) != audit.panel([other, mixed])
    mixed["inputs"], mixed["auxiliaries"] = mixed["auxiliaries"], mixed["inputs"]
    assert audit.panel([other]) != audit.panel([mixed])


def test_stage_aggregates_preserve_empty_slots():
    stages = {
        k: dict.fromkeys(
            (
                "slots",
                "attempts",
                "calls",
                "audits",
                "derivative_replays",
                "integrations",
            ),
            0,
        )
        for k in audit.CAPS
    }
    stages["refit"].update(slots=2, attempts=1, calls=36, audits=3)
    assert audit.budget(stages)["attempts"] == 1
    for k, value in (("calls", 37), ("audits", 4), ("slots", 9), ("attempts", 0)):
        changed = deepcopy(stages)
        changed["refit"][k] = value
        with pytest.raises(ValueError, match="Inconsistent work"):
            audit.budget(changed)


def test_exact_and_practical_comparisons_differ():
    pairs = audit.compare(
        [
            {"parent": 1.0, "final": 0.99},
            {"parent": 0.01, "final": 0.009},
            {"parent": 0.0, "final": 0.0001},
        ],
        "parent",
    )
    assert pairs["practical"] == {"tie": 2, "lower": 1}
    assert pairs["numeric"] == {"lower": 2, "higher": 1}


def test_event_presentation_and_group_weights_are_distinct():
    def case(panel, values):
        events = {
            i: {"mean": dict.fromkeys(audit.ARMS, x)} for i, x in enumerate(values)
        }
        return {
            "panel": panel,
            "mean": audit.average([e["mean"] for e in events.values()]),
            "events": events,
            "stages": {"final": 0.0},
            "effort": {k: {"attempts": 1} for k in audit.CAPS},
            "starts": [{"gap": 0.0, "measured": True} for _ in values],
            "samples": len(values) * 2,
            "domains": {"signal": "positive"},
            "max_csv_gap": 0.0,
            "identical_to_previous": True,
            "replay": None,
        }

    stats = audit.aggregate(
        [case("a", [0.0]), case("a", [2.0]), case("b", [1.0, 2.0, 6.0])]
    )
    assert stats["all"]["final"]["mean"] == pytest.approx(5 / 3)
    assert stats["all"]["final"]["event_mean"] == pytest.approx(11 / 5)
    assert stats["grouped"]["means"]["final"] == 2
    assert stats["distinct_panel_events"] == 4
    assert stats["all"]["final"]["worst_event"] == 6


def test_wrong_mask_and_member_checksum_fail():
    data = io.BytesIO()
    with ZipFile(data, "w") as z:
        z.writestr(
            "forecasts.csv",
            "variant,event,target,time,scored,observed,parent,final,previous\na,b,c,0,True,1,1,1,1\n",
        )
        z.writestr("checksums.txt", "bad  forecasts.csv\n")
    with ZipFile(data) as z:
        with pytest.raises(ValueError, match="Changed member"):
            audit.members(z)
        with pytest.raises(ValueError, match="mask"):
            audit.curves(z)


def test_even_digest_matching_fallback_is_rejected(monkeypatch):
    from scripts.protected_rehearsal import predict

    x = audit.request(row())
    preds = row()["targets"]
    rec = {"design": audit.digest(x), "predicted": preds, "fallback": True}
    monkeypatch.setattr(predict, "implementation", lambda: "demo")
    monkeypatch.setattr(predict, "one", lambda *_: rec)
    with pytest.raises(ValueError, match="fallback"):
        audit.replay_model(
            ({"implementation": "demo"},), [x], [preds], audit.digest([rec])
        )
