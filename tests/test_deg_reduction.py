"""Tests of eLife 39950 event semantics and the deterministic ODE reduction."""

from dataclasses import replace

import numpy as np
import pytest

from scripts import deg_simulation as sim


def test_first_week_and_growth():
    assert sim.capacity_curve(sim.SHIFT, 4).tolist() == [300, 302, 304, 306]
    np.testing.assert_allclose(
        sim.division_probability(np.arange(1, 4), 3), [1, 0.00383038057, 0.5]
    )
    pool = np.array([[300, 0, 0]])
    model = replace(sim.SHIFT, mutation=1)
    next_pool = sim.week(pool, model, np.random.default_rng(0), 1000, np.zeros(2))
    np.testing.assert_equal(next_pool, [[0, 0], [0, 600]])


def test_daughters_refresh_fitness_and_others_keep_birth_fitness(monkeypatch):
    captured = []

    def spy(pool, fitness, capacity):
        captured.append(fitness.copy())
        return np.ones_like(fitness)

    monkeypatch.setattr(sim, "retention", spy)
    pool = np.zeros((3, 3), dtype=int)
    pool[2, 0] = 1
    pool[1, 1] = 299
    sim.week(
        pool,
        sim.SHIFT,
        np.random.default_rng(1),
        300,
        np.array([0.0, 0.02, 0.03, 0.04]),
    )
    assert captured[0][2, 0] == pytest.approx(1.04**2)
    assert captured[0][1, 1] == pytest.approx(1.03)


def test_capped_conditional_retention():
    weight = np.array([1.0, 2.0])
    np.testing.assert_allclose(
        sim.retention(np.array([100, 100]), weight, 180), [0.6, 1]
    )


def test_seeding_and_failing_cases():
    with pytest.raises(ValueError):
        sim.simulate(sim.SHIFT, 14, founder=True)
    with pytest.raises(ValueError):
        replace(sim.SHIFT, mutation=-1)
    model = replace(sim.SHIFT, mutation=0)
    assert not sim.simulate(model, 14, 2)[:, 1:].any()
    counts = sim.simulate(sim.FIXED, 14, 5)
    assert np.all(np.diff(counts, axis=1) <= 0)
    np.testing.assert_equal(counts, sim.simulate(sim.FIXED, 14, 5))


def test_split_resume_and_manifest(tmp_path, monkeypatch):
    settings = (sim.SHIFT,)
    first = sim.panel(tmp_path, "train", settings, 2, 2)
    sim.panel(tmp_path, "test", settings, 2, 2)
    train = (tmp_path / "train.csv").read_text()
    assert train != (tmp_path / "test.csv").read_text()
    monkeypatch.setattr(sim, "simulate", None)
    resumed = sim.panel(tmp_path, "train", settings, 2, 2)
    np.testing.assert_equal(first["shift50"], resumed["shift50"])
    assert (tmp_path / "train.csv").read_text() == train
    with pytest.raises(ValueError, match="Changed configuration"):
        sim.panel(tmp_path, "train", settings, 4, 2)


def test_ode_caps_agree_with_neutral_poisson_below_top():
    from scripts import deg_reduction as ode

    gains = np.array([[1.0, 1.0]])
    pooled = ode.predict((sim.NEUTRAL,), "poisson", False, gains)
    assert pooled[0, 0, -1, 0] == pytest.approx(1 - np.exp(-0.26))
    for depth in (1, 2, 3, 4, 6, 8):
        capped = ode.predict((sim.NEUTRAL,), depth, False, gains)
        np.testing.assert_allclose(pooled[..., :depth], capped[..., :depth], atol=1e-8)
        assert not capped[..., depth:].any()
    with pytest.raises(ValueError):
        ode.predict((sim.SHIFT,), "unknown", False, gains)
    with pytest.raises(ValueError):
        ode.predict((sim.SHIFT,), 2, True, -gains)


def test_reduction_against_full_compartment_ode():
    from scipy.integrate import solve_ivp

    from scripts import deg_reduction as ode

    m = sim.SHIFT
    k = np.arange(5)
    u = 2 * 52 * m.mutation / m.adult_cycle

    def derivative(age, p):
        v = 52 * np.log1p(m.selection(np.array([age]))[0])
        flux = u * p[:-1]
        return v * (k - k @ p) * p + np.r_[0, flux] - np.r_[flux, 0]

    raw = solve_ivp(
        derivative,
        (0, 100),
        [1.0, 0.0, 0.0, 0.0, 0.0],
        t_eval=np.arange(101),
        rtol=1e-11,
        atol=1e-14,
    )
    expected = np.cumsum(raw.y[:0:-1], axis=0)[::-1].T
    result = ode.predict((m,), 4, False, np.array([[1.0, 1.0]]), steps=16)
    np.testing.assert_allclose(result[0, 0], expected, atol=1e-5)


def test_extinction_and_censoring():
    from scripts import deg_reduction as ode

    with pytest.raises(ValueError):
        ode.branching(sim.SHIFT, 10)
    m = replace(sim.SHIFT, mutation=0.0)
    assert ode.branching(m, 0) == 0
    assert 0 < ode.branching(m, 1) < ode.branching(m, 100) <= 1
    assert ode.first_crossing(np.array([0.0, 0.1, 0.09])) == 1
    assert ode.first_crossing(np.array([0.0, 0.09])) is None


def test_test_requires_locked_selection(tmp_path):
    from scripts import deg_reduction as ode

    with pytest.raises(ValueError, match="selection"):
        ode.run(tmp_path, 2, 2, test=True)


def test_histogram_matches_literal_cell_update_in_distribution():
    """Compare one week of random division, hits and fitness-dependent thinning."""
    model = replace(sim.FIXED, mutation=0.25, fixed=0.05, capacity=1000)
    start = np.array([[4, 5, 7], [4, 4, 6]])
    m, clock = (
        np.repeat(np.arange(2), start.sum(axis=1)),
        np.concatenate([np.repeat([1, 2, 3], row) for row in start]),
    )
    samples = 2500
    rng = np.random.default_rng(7)
    divisions = (clock >= rng.normal(3, 3 / 8, size=(samples, len(m)))) | (clock == 1)
    candidates = np.tile(m, (samples, 2))
    daughters = np.concatenate([divisions, divisions], axis=1)
    active = np.concatenate([np.ones_like(divisions), divisions], axis=1)
    candidates += daughters & (rng.random(daughters.shape) < model.mutation)
    w = active * 1.05**candidates
    retained = rng.random(w.shape) < np.minimum(
        1, 30 * w / w.sum(axis=1, keepdims=True)
    )
    reference = np.stack(
        [(retained & (candidates == j)).sum(axis=1) for j in range(3)], axis=1
    )
    grouped = np.zeros_like(reference)
    for i in range(samples):
        updated = sim.week(start, model, rng, 30, np.full(5, 0.05))
        grouped[i, : len(updated)] = updated.sum(axis=1)
    np.testing.assert_allclose(grouped.mean(axis=0), reference.mean(axis=0), atol=0.25)
    np.testing.assert_allclose(grouped.std(axis=0), reference.std(axis=0), atol=0.2)


def test_reduction_uses_held_out_data_only_after_lock(tmp_path, monkeypatch):
    from scripts import deg_reduction as ode

    seen = []

    def fake_panel(root, split, settings, repeats, years=100, *, founder=False):
        if split in ("test", "founder"):
            assert (root / "locked.json").exists()
        seen.append(split)
        (root / f"{split}.csv").write_text(split)
        runs = np.zeros((repeats, years + 1, 5))
        runs[:, :, 0] = 1000
        return {s.name: runs for s in settings}

    monkeypatch.setattr(sim, "panel", fake_panel)
    chosen = ode.run(tmp_path, 2, 4)
    assert seen == ["train", "validation"]
    monkeypatch.setattr(ode, "search", None)
    assert ode.run(tmp_path, 2, 4, test=True) == chosen
    assert seen[-2:] == ["test", "founder"]
    with pytest.raises(ValueError, match="Changed fit"):
        ode.run(tmp_path, 4, 4, test=True)
