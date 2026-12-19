"""Training-only evidence and nesting of the proportional-pulse comparison."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import recovery_pulse as pulse
from scripts import recovery_search
from scripts.protected_response import _engine
from scripts.run_pulse_revision_panel import run
from tests.test_candidate_fitting import _case
from tests.test_scalar_recovery_terms import _forecast


def problem(power):
    c, s, t = _case()
    for n in (2, 3):
        row = deepcopy(t[2])
        row["trajectory_id"] = f"train_{n + 1}"
        row["inputs"]["u"][1] = n
        row["targets"]["y"] = [3, 4.5 + n**power, 6 + 2 * n**power, 7 + 2 * n**power]
        t.append(row)
    s["formula"]["parameters"].update(a=1.0, b=2.0)
    e = _engine(c, s, t, 100, 8)
    report = recovery_search.replay(e, s["formula"]["parameters"])["report"]
    return e, report


def test_superposition_and_insufficient_amplitudes():
    e, ref = problem(1)
    assert not list(pulse.groups(e, ref))
    e, ref = problem(2)
    group, other = pulse.groups(e, ref)
    assert {group["off"], other["off"]} == {"train_0", "train_1"}
    assert group["driver"] == "u"
    assert group["targets"]["y"]["floor"] > 0
    for pair in ref["contrasts"]["pairs"]:
        if pair["on"] == "train_4":
            pair["changed_auxiliaries"] = ["other"]
    assert not list(pulse.groups(e, ref))


def test_nested_pulse_and_rank_failure(tmp_path):
    e, ref = problem(2)
    group, other = pulse.groups(e, ref)
    assert {group["off"], other["off"]} == {"train_0", "train_1"}
    anchor = e.spec["formula"]["parameters"]
    child = pulse.extend(e.spec, anchor, group, 2)
    np.testing.assert_allclose(_forecast(child, e.train), _forecast(e.spec, e.train))
    changed = deepcopy(child)
    changed["formula"]["parameters"]["pulseGain0"] = 1.0
    assert not np.allclose(_forecast(changed, e.train), _forecast(child, e.train))
    extended = _engine(e.contract, child, e.train, 100, 8)
    shot = pulse.fit(extended, ref, 0)
    assert shot["success"]
    assert all(shot["parameters"][k] == v for k, v in anchor.items())
    guarded = pulse.extend(e.spec, anchor, group | {"stress": "domain"}, 2)
    assert pulse.fit(_engine(e.contract, guarded, e.train, 100, 8), ref, 1)["success"]
    # With just one nonzero dose, the six correction columns lose rank.
    with pytest.raises(ArithmeticError, match="unresolved"):
        pulse.fit(_engine(e.contract, child, e.train[:3], 100, 8), ref, 0)
    with pytest.raises(ValueError, match="separate"):
        run(tmp_path, tmp_path, tmp_path, 1)
