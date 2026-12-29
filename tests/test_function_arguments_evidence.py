"""Check event deletion against separate least-squares solutions on every fold."""

import numpy as np
import pytest

from scripts.function_arguments.evidence import Evidence


def _fit(n, r, groups):
    result = np.zeros_like(r)
    for event in np.unique(groups):
        fit = groups != event
        weights = np.linalg.lstsq(n[fit], r[fit], rcond=None)[0]
        result[~fit] = r[~fit] - n[~fit] @ weights
    return result


@pytest.mark.parametrize("projection", [True, False])
@pytest.mark.parametrize("adjust", [True, False])
@pytest.mark.parametrize("responses", [1, 3])
def test_delete_blocks_exactly(projection, adjust, responses):
    rng = np.random.default_rng(3461)
    g = rng.permutation(np.repeat([7, 3, 12, 17], [19, 8, 29, 31]))
    a = rng.normal(size=(len(g), 5))
    a[:, 0] = a[:, 1] * 5
    if not adjust:
        a = a[:, :0]
    r = rng.normal(size=(len(g), responses))
    p = rng.normal(size=(len(g), 11)) if projection else None
    m = 11 if projection else len(g)
    local = rng.normal(size=(23, m))
    design = local @ p.T if projection else local
    r += 0.1 * design[3, :, None]
    info = Evidence.make(m, r, a, g, p)
    result = info.scores(local)
    base = _fit(a, r, g)
    for j, v in enumerate(design):
        after = _fit(np.column_stack((a, v)), r, g)
        assert result.score[j] == pytest.approx(
            1 - np.sum(after**2) / np.sum(base**2), abs=1e-12
        )
        assert result.improved[j] == sum(
            np.sum(after[g == i] ** 2) < np.sum(base[g == i] ** 2) for i in np.unique(g)
        )
    assert not (result.redundant | result.unsupported).any()


def test_unknown_gain_and_nuisance_are_distinct_diagnostics():
    g = np.repeat(np.arange(3), 6)
    a = np.arange(len(g), dtype=float)
    r = np.sin(a)[:, None]
    n = a[:, None]
    info = Evidence.make(len(g), r, n, g)
    s = info.scores(np.stack([a, (g == 1) * a, np.sin(a)]))
    np.testing.assert_array_equal(s.redundant, [True, False, False])
    np.testing.assert_array_equal(s.unsupported, [False, True, False])
    assert s.score[-1] == pytest.approx(1)
    assert Evidence.make(len(g), r, np.c_[n, g == 1], g).status.startswith("nuisance")
    assert Evidence.make(len(g), a, n, g).status == "no_residual_after_refit"
    assert Evidence.make(len(g), r, n, 0 * g).status == "insufficient_events"
