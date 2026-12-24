from dataclasses import replace

import numpy as np
import pytest

from scripts.transfer_hybrid import devices as d
from scripts.transfer_hybrid.records import Request


def test_split_with_zero_target_feedback():
    x = np.arange(512, dtype=float)
    one = d._single("device", "public", 0.2, x, x + 1)
    assert one.fitting.full.x.shape == (1, 384, 1)
    np.testing.assert_equal(one.future.x[0, :, 0], x)
    np.testing.assert_equal(one.outcome[0], x[384:] + 1)
    with pytest.raises(ValueError):
        replace(one, future=Request(one.future.x + 1, 384))
    other = d._multiple(
        "new",
        "probe",
        1.0,
        x.reshape(16, 32, 1),
        x.reshape(16, 32),
        np.repeat([1, 2], 8),
        6,
    )
    assert other.future.x.shape == (4, 32, 1)
    np.testing.assert_equal(other.future.x[:, 0, 0], 32 * np.array([6, 7, 14, 15]))
    assert other.fitting.split()[0].x.shape == (8, 32, 1)


def test_refuse_unrecognized_archive(tmp_path):
    for f in d.ARCHIVES:
        (tmp_path / f).write_bytes(b"wrong")
    with pytest.raises(ValueError):
        list(d.physical(tmp_path))
