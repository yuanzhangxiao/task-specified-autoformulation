"""Protected phase checks must survive a sorted JSON round trip."""

from copy import deepcopy

import pytest

from scripts import continue_guarded_response as release
from tests.test_intervention_guards import _example


def test_saved_reference_matches_live_phases_and_detects_a_regression(tmp_path):
    _, live = _example()
    path = tmp_path / "reference.json"
    release.sealed_write(path, live)
    saved = release.sealed_read(path)
    phases = live["response_shape"]["pairs"][0]["phase_errors"]
    assert list(phases) != list(saved["response_shape"]["pairs"][0]["phase_errors"])
    assert release._losses(saved, live) == []
    assert release._losses(live, saved) == []
    phases["rise"]["rmse"] = 0.1
    assert release._losses(saved, live) == ["train_1/flow/rise"]


def test_each_response_uses_its_own_phase_limit_independent_of_order():
    _, ref = _example()
    pairs = ref["response_shape"]["pairs"]
    other = deepcopy(pairs[0])
    other["off"] = "train_2"
    other["phase_errors"]["peak"]["rmse"] = 0.5
    pairs.append(other)
    trial = deepcopy(ref)
    trial["response_shape"]["pairs"].reverse()
    assert release._losses(ref, trial) == []
    trial["response_shape"]["pairs"][1]["phase_errors"]["peak"]["rmse"] = 0.2
    assert release._losses(ref, trial) == ["train_1/flow/peak"]


@pytest.mark.parametrize("change", ["duplicate", "missing", "extra", "onset"])
def test_ambiguous_or_changed_response_is_rejected(change):
    _, ref = _example()
    trial = deepcopy(ref)
    pairs = trial["response_shape"]["pairs"]
    if change == "duplicate":
        pairs.append(deepcopy(pairs[0]))
    elif change == "missing":
        del pairs[0]["phase_errors"]["peak"]
    elif change == "extra":
        pairs[0]["phase_errors"]["tail"] = {"rmse": 0.01}
    else:
        pairs[0]["start"] += 1
    with pytest.raises(ValueError, match="response identity"):
        release._losses(ref, trial)
    with pytest.raises(ValueError, match="response identity"):
        release._losses(trial, ref)
