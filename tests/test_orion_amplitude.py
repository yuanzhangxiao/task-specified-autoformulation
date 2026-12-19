"""The secondary stress design cannot use glucose, temperature or other outcomes."""

from copy import deepcopy

import pytest

from scripts import orion_amplitude as stress
from tests.test_matched_locks import _publish
from tests.test_staged_fitting import _example


def _events():
    _, _, rows = _example()
    events = []
    for i in range(5):
        item = deepcopy(rows[0])
        item["inputs"]["u"] = [0, i, 2 * i, 0]
        item["trajectory_id"] = f"train_{i}"
        events.append(item)
    return events


def test_schedule_alone_defines_eligible_omission():
    rows = _events()
    expected = {"driver": "u", "event": "train_4", "peak": 8, "next_peak": 6}
    assert stress.highest(rows) == expected
    for item in rows:
        item.pop("targets")
        item.pop("auxiliaries")
    assert stress.highest(rows[::-1]) == expected
    assert stress.highest(rows[:-1]) is None
    assert stress.highest(rows[1:]) is None
    rows[-1]["inputs"]["u"] = [0, 8, 4, 0]
    assert stress.highest(rows) is None
    rows[-1]["inputs"]["u"] = [0, 3, 6, 0]
    assert stress.highest(rows) is None


def test_amplitude_end_to_end_abstention_and_changed_inputs(tmp_path):
    release, root = tmp_path / "release", tmp_path / "fit"
    release.mkdir()
    rows = _events()
    _publish(release / "train.json", rows)
    text = release / "proposer_prompt.txt"
    text.write_text("Unsupported statement")
    result = stress.run(root, [release], 1)
    assert result == stress.run(root, [release], 1)
    (score,) = result["scores"].values()
    assert score["recovery"]["status"] == "abstained"
    assert score["baseline"]["event"] == "train_4"
    text.write_text("Another public task")
    with pytest.raises(ValueError, match="frozen"):
        stress.run(root, [release], 1)
