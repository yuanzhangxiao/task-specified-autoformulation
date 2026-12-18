"""Independent checks for the post-hoc D2 cutoff sensitivity."""

import json

import numpy as np
import pytest

from scripts import deg_cutoffs as cut


def test_replay_more_columns_keeps_same_random_draws():
    names = cut.finite.NAMES
    original = cut.library.cohort(50, cut.shapes.SCHEME, 3)
    tails = cut.extended(50, original)
    assert cut.finite.NAMES is names
    assert tails.shape == (101, cut.LIMIT)
    assert not np.any(tails[:, -1])
    assert np.any(tails[:, 4])
    ratio = original[..., 1:] / original[..., :1]
    np.testing.assert_array_equal(tails[:, :4], ratio.mean(axis=0))
    original[0, 5, 0] += 1
    with pytest.raises(ValueError, match="replay"):
        cut.extended(50, original)
    assert cut.finite.NAMES is names


def test_exclusive_cutoff_and_limits():
    tails = np.array([0.85, 0.65, 0.4, 0.3, 0.1, 0])
    p = -np.diff(tails)
    for k in range(2, 7):
        assert cut.weights(k, len(p)) @ p == pytest.approx(tails[0] - tails[k - 1])
    assert cut.weights("soft", len(p), 0) @ p == pytest.approx(p[0])
    assert cut.weights("soft", len(p), 1) @ p == pytest.approx(tails[0])
    assert cut.weights("all", len(p)) @ p == pytest.approx(tails[0])
    for label in (1, 7, "soft", "bad"):
        with pytest.raises(ValueError):
            cut.weights(label, len(p))


@pytest.mark.parametrize("r", [0.1, 0.604, 0.99])
def test_soft_weights_equal_random_upper_limit(r):
    n = 18
    # Boundaries above n cover every cell with one to n drivers.
    total = sum(
        (1 - r) * r ** (k - 2) * cut.weights(k, n) for k in range(2, n + 1)
    ) + r ** (n - 1) * cut.weights("all", n)
    np.testing.assert_allclose(total, cut.weights("soft", n, r))


def test_training_separation_scale_and_prediction():
    groups = np.random.default_rng(97).uniform(0.001, 0.07, (19, 10, 13))
    exposure = np.full(12, 1e6)
    rates = 10000 * (cut.shapes.mix(45, 15) @ groups[:, :3].sum(axis=1))
    sample = np.rint(rates[:-1] * exposure / 1e5)
    first = cut.fit(groups, sample, exposure, 4, fixed=False)
    assert first["center"] == pytest.approx(45, abs=0.01)
    assert first["width"] == pytest.approx(15, abs=0.01)
    assert first["predicted"][-1] == pytest.approx(rates[-1], rel=0.001)
    assert first["predicted"][:12] @ exposure / 1e5 == pytest.approx(sample.sum())
    groups[:, :, 12] *= 2
    second = cut.fit(groups, sample, exposure, 4, fixed=False)
    assert second["predicted"][:-1] == first["predicted"][:-1]
    assert second["predicted"][-1] == 2 * first["predicted"][-1]
    with pytest.raises(ValueError, match="12 closed"):
        cut.fit(groups, np.append(sample, 123), exposure, 4, fixed=False)


def test_cached_fit_integrity(tmp_path, monkeypatch):
    groups = np.random.default_rng(34).uniform(0.001, 0.07, (19, 10, 13))
    monkeypatch.setattr(cut, "panel", lambda *args: groups)
    monkeypatch.setattr(cut, "LINKS", ("soft",))
    table = tmp_path / "counts.tsv"
    table.write_text(
        "age\tcases\tpy\n" + "".join(f"{i}\t{i * i}\t100000\n" for i in range(1, 19))
    )
    result = cut.run(tmp_path, tmp_path, table)
    assert result["fits"][1]["center"] == 50
    frozen = json.loads((tmp_path / "locked.json").read_text())
    assert "observed" not in frozen and "mape_all" not in frozen["fits"][0]
    monkeypatch.setattr(cut, "fit", lambda *args, **kwargs: pytest.fail("Refit"))
    assert result == cut.run(tmp_path, tmp_path, table)
    table.write_text(table.read_text().replace("100000", "200000"))
    with pytest.raises(ValueError, match="Conflicting run"):
        cut.run(tmp_path, tmp_path, table)
