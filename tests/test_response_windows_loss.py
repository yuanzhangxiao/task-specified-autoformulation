import numpy as np
import pytest

from scripts.response_windows.loss import Aligned, build, ends, weights


@pytest.mark.parametrize(
    "t,where",
    [
        ([0, 1], [0]),
        ([0, 1, 2, 3, 4, 5, 6], [0, 1, 3, 5]),
        ([1, 2, 8, 9, 10, 13], [0, 1, 2, 4]),
    ],
)
def test_stops(t, where):
    assert np.array_equal(ends(t), where)


def test_exact_sparse_prefix_and_tangent():
    t = np.arange(17, dtype=float)
    source = np.r_[np.zeros(3), np.ones(14)]
    y = np.arange(len(t), dtype=float)
    d = np.cumsum(source) ** 2
    op = build([Aligned(t, source, y + d), Aligned(t, source * 0, y)])
    assert op.links == [{"a": 0, "b": 1, "interval": 2}]
    assert op.describe(op.truth)["prefix"] == 0
    assert op.describe(op.truth * 0)["whole"] == pytest.approx(1.0)
    assert op.describe(op.truth * 0)["prefix"] == pytest.approx(1.0)
    e = np.sin(t[3:])
    errors = np.r_[np.zeros(2), e, np.zeros(16)]
    exact = np.mean(
        [np.sum(e[:h] ** 2) / np.sum(d[3 : 3 + h] ** 2) for h in (1, 2, 4, 8, 14)]
    )
    assert op.describe(op.truth + errors)["prefix"] == pytest.approx(exact)
    tangent = op.prefix @ np.column_stack([op.truth, errors])
    assert tangent[:, 1] @ tangent[:, 1] == pytest.approx(exact)
    assert op.describe(-op.truth)["aligned"] == [False]


def test_units_and_noise_floor():
    t = np.arange(9, dtype=float)
    y = np.r_[np.zeros(3), np.arange(6)]
    u = np.r_[np.zeros(2), np.arange(7)]
    blocks = []
    for scale, offset in [(1, 0), (-4, 10)]:
        a = Aligned(t * abs(scale) + offset, scale * u + offset, scale * y + offset)
        b = Aligned(a.t, u * 0 + offset, 0 * y + offset)
        op = build([b, a])
        blocks.append(op.describe(op.truth + scale * np.r_[np.sin(t[1:]), np.zeros(8)]))
    for key in ("whole", "prefix", "first_gain"):
        assert blocks[0][key] == pytest.approx(blocks[1][key])
    assert weights(y[1:] * 1e-18, t, prefix=True) is None


def test_no_free_association():
    t = np.arange(5)
    u = np.array([0, 0, 0, 1, 1])
    a = Aligned(t, 0 * u, 0 * u)
    b = Aligned(t, u, u)
    bad = Aligned(t, u, t.astype(float))
    assert not build([a, Aligned(t, u, u, "other")]).links
    op = build([a, bad])
    assert op.skipped[0]["reason"] == "prior_difference"
    assert op.describe(op.truth)["prefix"] is None
    assert build([a, Aligned(t, u, u * 0)]).skipped[0]["reason"] == "below_resolution"
    with pytest.raises(ValueError):
        build([b, Aligned(t, u, u[1:])])
    with pytest.raises(ValueError):
        ends([0, 1, 1])
