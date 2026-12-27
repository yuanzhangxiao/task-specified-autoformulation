"""A resumed experiment cannot silently overwrite a result or use a changed ticket."""

import json

import pytest

from scripts.mechanism_effects import cohort


def test_immutable_checkpoints_and_verified_repeat(tmp_path):
    ticket = {"panel": "a", "slot": "test", "data": "abc"}
    root = tmp_path / "rows"
    original = cohort.receipt(root, ticket, lambda: {"result": True})
    assert cohort.receipt(root, ticket, lambda: pytest.fail("recomputed")) == original
    with pytest.raises(ValueError):
        cohort.receipt(root, ticket, lambda: {"result": False}, verify=True)
    f = next(root.glob("*.json"))
    f.write_text(json.dumps(original | {"ticket": ticket | {"slot": "other"}}))
    with pytest.raises(ValueError):
        cohort.receipt(root, ticket, lambda: None)
