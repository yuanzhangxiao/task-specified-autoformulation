"""The independent reviewer should see distinct realizations, not arm labels."""

from dataclasses import asdict, replace

import pytest

from scripts.mechanism_scope import refit, review
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator


def test_active_challenge_skips_renamed_or_reordered_equations():
    _, m = oscillator()
    flipped = replace(m, flows=tuple(reversed(m.flows)))
    no_loss = replace(m, flows=m.flows[:-1])

    def row(model):
        return {"option": {"model": asdict(model)}}

    records = {"a": row(m), "b": row(flipped), "c": row(no_loss)}
    item = {
        "choices": {k: {"key": "a"} for k in review.REFERENCE},
        "models": {
            k: {"strict": {"loss": x, "findings": [{"status": "conflict"}]}}
            for k, x in zip(records, [0.1, 0.2, 0.3], strict=True)
        },
    }
    assert review.challenge(brief(), item, records)["comparison"]["key"] == "c"
    records.pop("c")
    assert "comparison" not in review.challenge(brief(), item, records)


def test_do_not_overwrite_prior_ledger(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        refit.run(tmp_path, tmp_path / refit.SOURCES, 1)
