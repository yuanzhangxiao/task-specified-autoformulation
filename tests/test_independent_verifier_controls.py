"""Small controls on a linear step, without a proposer or simulator."""

import pytest

from scripts.independent_verifier import controls


def demo():
    return {
        "id": "example",
        "A": [[-1, -1], [0, -1]],
        "b": [1, 1],
        "role": "required",
        "property": "u1/y1/opposition",
        "satisfied": True,
        "reason": "y'=u-y-z, z'=u-z, hidden contribution opposes the drive.",
    }


def test_matrix_exponential_and_active_bypass():
    original = demo()
    r = controls.grade(original)
    assert r["loss"] < 1e-15
    assert r["methods"]["effects"]["status"] == "consistent"
    bypass = controls.grade(
        original | {"property": "u1/y1/exclusive_relay", "satisfied": False}
    )
    assert bypass["methods"]["effects"]["status"] == "conflict"
    assert controls.grade(original | {"satisfied": False}) == r


@pytest.mark.parametrize(
    "bad",
    [
        {"A": [[1]]},
        {"b": [0, float("nan")]},
        {"property": "u2/y1/negative_path"},
        {"role": "required?"},
        {"satisfied": 1},
    ],
)
def test_invalid_control(bad):
    with pytest.raises(ValueError):
        controls.grade(demo() | bad)
