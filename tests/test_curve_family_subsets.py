"""Audit the exhaustive calculation separately from the simulation protocol."""

from itertools import combinations

import numpy as np
import pytest

from scripts.curve_families import subsets as s


def test_every_permitted_support_matches_direct_fit_with_repeated_columns():
    rng = np.random.default_rng(17)
    a = rng.standard_normal((31, 9))
    a[:, 6] = a[:, 3] * 2
    a[:, 7] = a[:, 0]
    a[:, 8] = 0
    y = rng.standard_normal(len(a))
    menus = {"one": (0, 1, 2, 3), "two": (1, 3, 4, 5)}
    found = s.losses(a, y, 3, menus)
    expected = {
        t for ids in menus.values() for k in range(4) for t in combinations(ids, k)
    }
    assert set(found) == expected
    for terms, loss in found.items():
        block = a[:, [0, 1, 2] + [i + 3 for i in terms]]
        pred = block @ np.linalg.lstsq(block, y, rcond=None)[0]
        assert loss == pytest.approx(np.sum((y - pred) ** 2), abs=1e-12)
        assert len(s.coefficients(a, y, 3, terms, loss)) == block.shape[1]
    for ids in menus.values():
        choices = s.select(found, ids)
        for cap, (opt, greedy) in enumerate(
            zip(choices["exhaustive"], choices["greedy"], strict=True), start=1
        ):
            assert len(opt) <= cap and len(greedy) <= cap
            assert found[opt] <= found[greedy] + s.TIE
            other = min(
                v for t, v in found.items() if set(t) <= set(ids) and len(t) <= cap
            )
            assert found[opt] <= other + s.TIE


def test_greedy_choice_can_obstruct_a_later_pair():
    base, a, b, c = np.eye(4)
    y = a + b
    matrix = np.column_stack((base, y + 0.2 * c, a, b))
    ids = (0, 1, 2)
    scores = s.losses(matrix, y, 1, {"all": ids})
    result = s.select(scores, ids)
    assert result["greedy"][0] == result["exhaustive"][0] == (0,)
    assert result["exhaustive"][1:] == [(1, 2), (1, 2)]
    assert scores[result["greedy"][1]] > 1e-4
    assert scores[result["exhaustive"][1]] < 1e-24
    assert s.select(scores, ())["greedy"] == [(), (), ()]


def test_no_gain_and_broken_input():
    a = np.eye(3)
    b = np.array([4.0, 0.0, 0.0])
    scores = s.losses(a, b, 1, {"all": (0, 1)})
    assert s.select(scores, (0, 1))["exhaustive"] == [()] * 3
    with pytest.raises(ValueError, match="ordered"):
        s.losses(a, b, 1, {"broken": (1, 0)})
    with pytest.raises(ValueError, match="design"):
        s.losses(a, b[:-1], 1, {"broken": (0,)})
    with pytest.raises(ArithmeticError, match="direct"):
        s.coefficients(a, b, 1, (), 42)


@pytest.mark.parametrize("parts", [1, 3, 8])
def test_rk4_design_handles_irregular_grids_nonzero_starts_and_different_lengths(parts):
    pytest.importorskip("casadi")
    rate = 0.27
    rows = []
    beta = [1.8, -0.6, 0.3]
    for j, start in enumerate([0.8, -0.5]):
        t = np.array([0.0, 0.03, 0.57, 0.9, 1.22, 1.43][j:])
        x = np.sin(t + j)
        y = [start]
        for i, duration in enumerate(np.diff(t)):
            level = y[-1]
            dt = duration / parts

            def f(z, shift, start_signal=x[i], end_signal=x[i + 1]):
                signal = start_signal + shift * (end_signal - start_signal) / parts
                return beta[0] + beta[1] * signal + beta[2] * np.sin(signal) - rate * z

            for k in range(parts):
                p = f(level, k)
                q = f(level + dt * p / 2, k + 0.5)
                r = f(level + dt * q / 2, k + 0.5)
                w = f(level + dt * r, k + 1)
                level += dt * (p + 2 * q + 2 * r + w) / 6
            y.append(level)
        rows.append({"time": t, "inputs": {"q": x}, "targets": {"z": y}})
    a, b = s.design(rows, "z", ("q",), ("sin(q)",), rate, 2, parts)
    assert np.allclose(a @ beta, b, rtol=0, atol=1e-14)
    rows[0]["targets"]["z"][-1] += 1.0
    a, b = s.design(rows, "z", ("q",), ("sin(q)",), rate, 2, parts)
    assert np.sum((a @ beta - b) ** 2) == pytest.approx(1 / (4 * 2 * 5))
    with pytest.raises(ValueError, match="outside"):
        s.design(rows, "z", ("q",), ("z**2",), rate, 2)
    with pytest.raises(ValueError, match="Invalid"):
        s.design(rows, "z", ("q",), (), rate, 0)
    rows[0]["time"][1] = 0
    with pytest.raises(ValueError, match="increasing"):
        s.design(rows, "z", ("q",), (), rate, 2)
