"""Only the matching development rows and scores are acceptable."""

from types import SimpleNamespace

import pytest

from scripts.verification_feedback import parity


def test_discard_unrequested_descriptors_and_refuse_duplicates():
    items = [SimpleNamespace(split="validation", event_id=str(i)) for i in range(4)]
    other = SimpleNamespace(split="other")
    assert parity.select([other, *items]) == parity.select(reversed(items))
    with pytest.raises(ValueError):
        parity.select([*items[:3], items[0]])


def test_no_undetected_score_or_role_change():
    a = [{"nmse": i / 5} for i in range(4)]
    b = [v | {"role": "forecast"} for v in a]
    parity.validate_scores(a, b)
    with pytest.raises(ValueError):
        parity.validate_scores(a, b[:-1])
    b[-1]["nmse"] += 1e-12
    with pytest.raises(ValueError):
        parity.validate_scores(a, b)
