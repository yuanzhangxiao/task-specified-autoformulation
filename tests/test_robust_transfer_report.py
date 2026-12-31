"""Offline reading, tamper protection and safe presentation of supplied text."""

import json

import pytest

from scripts.robust_transfer import report


def test_output_is_local_and_labels_cannot_become_code(tmp_path):
    label = "</script><script>alert(12)</script>&"
    user_data = [{"name": label, "x": [0.1, 2, 3.14]}]
    text = report.render(user_data)
    assert label not in text and "src=" not in text and "fetch(" not in text
    raw = text.split('type="application/json">')[1].split("</script>")[0]
    assert json.loads(raw) == user_data
    assert report.SENTINEL not in text
    dest = tmp_path / "view.html"
    assert report.publish(dest, text) == report.publish(dest, text)
    with pytest.raises(ValueError, match="fresh path"):
        report.publish(dest, text + "changed")
    with pytest.raises(ValueError, match="distinct"):
        report.render(user_data * 2)


def test_no_graph_or_no_schedule_is_never_imputed_as_a_success():
    summary = report._model(
        {
            "boundary": {"status": "no_differential_model"},
            "history": None,
            "training_nmse": None,
            "size": None,
            "supported": False,
            "equations": [],
        }
    )
    assert summary["floor"] is None and not summary["formal"]
    assert summary["loss"] is None and not summary["equations"]
