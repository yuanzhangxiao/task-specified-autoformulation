"""The observation split is upstream of allocation and forecasting."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.fit_allocation import measured as m


@pytest.mark.parametrize("info", m.PANEL)
def test_single_record(info):
    info = replace(info, rows=83)
    table = np.arange(
        83 * (1 + len(info.inputs) + int(info.timestamp)), dtype=float
    ).reshape(83, -1)
    a = m.split(info, table)
    assert a.future.cut == 62
    assert a.fitting.full.x.shape == (1, 62, len(info.inputs))
    assert a.fitting.split()[0].y.size == 46
    assert np.array_equal(a.outcome[0], table[62:, -1])
    assert np.array_equal(a.future.x[0], table[:, int(info.timestamp) : -1])
    assert a.fitting.dt == (info.dt or 1.0)
    assert a.fitting.description == info.text
    with pytest.raises(ValueError, match="layout"):
        m.split(info, table[:, :-1])
    if info.timestamp:
        with pytest.raises(ValueError, match="Unordered"):
            m.split(info, table[::-1])
