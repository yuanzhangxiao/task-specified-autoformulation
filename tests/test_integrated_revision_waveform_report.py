"""Verify difference orientation and an adverse comparison, with a nonzero offset."""

import numpy as np
import pytest

from scripts.information_revision import waveform_report as figures
from scripts.information_revision.evidence import Evidence
from scripts.information_revision.waveforms import Responses
from tests.test_integrated_revision_evidence import TARGETS, A, B, pair


def test_difference_and_label_orientation(monkeypatch):
    t = pair(A, B, TARGETS, starts=(1.0, 1.0))
    ev = Evidence(t)
    zeros = np.zeros_like(t.data.reference)
    focus = Responses(ev, ev.pairs).summary(zeros)
    monkeypatch.setattr(figures, "_delta", lambda a, b: zeros)
    (item,) = figures.pairs(t, dict.fromkeys(figures.ARMS), focus)
    assert item["curves"]["observed"][0] == 0
    assert item["curves"]["observed"][-1] < 0
    assert item["benefit"] == 0
    focus["pairs"][0]["rmse_sd"] = 0.0
    with pytest.raises(ArithmeticError):
        figures.pairs(t, dict.fromkeys(figures.ARMS), focus)


def test_extremes_include_harm():
    def row(delta, amp):
        return {"benefit": delta, "evidence": {"peak": amp}}

    assert figures._extremes([row(1, 5), row(0, 2), row(-1, 1), row(1, -8)]) == [
        row(1, -8),
        row(-1, 1),
    ]
    with pytest.raises(ValueError):
        figures._extremes([])
