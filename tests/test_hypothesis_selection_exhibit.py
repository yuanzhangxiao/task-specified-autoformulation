"""Check provenance, text escaping and duplicate prediction handling."""

import json
from copy import deepcopy

import pytest

from scripts.hypothesis_selection import exhibit, release


def test_cannot_execute_proposed_hypotheses_or_literal_reviewer_text():
    text = 'a < b </script><script>throw new Error("bad")</script> & !'
    page = exhibit.render({"hypothesis": text})
    payload = page.split('<script type="application/json" id="data">')[1].split(
        "</script>"
    )[0]
    assert text not in page and json.loads(payload)["hypothesis"] == text
    assert ".innerHTML" not in page


def test_curves_are_shared_by_exact_fitted_identity_and_event_only():
    forecasts = {
        "indices": [0],
        "forecasts": [
            {
                "arms": {
                    label: {
                        "selected": ("x" if label == "protected/H" else "y"),
                        "predicted": {
                            "signal": [1, 3 if label == "protected/H" else 0]
                        },
                    }
                    for label in release.LABELS
                }
            }
        ],
    }
    ratings = {"events": [{"event": 0, "scores": {}}]}
    entries = [{"id": "pulse"}]
    exhibit._join(entries, forecasts, ratings, "A")
    section = entries[0]["omitted"]
    assert set(section["curves"]) == {"x", "y"}
    assert section["curves"][section["selection"]["protected/H"]]["signal"][-1] == 3
    with pytest.raises(ValueError, match="assignment"):
        exhibit._join(entries, forecasts, ratings, "B")
    wrong = deepcopy(ratings)
    wrong["events"][0]["event"] = 1
    with pytest.raises(ValueError, match="assignment"):
        exhibit._join(entries, forecasts, wrong, "full")
