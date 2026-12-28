import numpy as np
import pytest

from scripts.physical_evidence import bayes, predictive, protocol
from scripts.physical_evidence.controls import geometry


def design(**changes):
    a, b = np.linspace(0, 1, 12), np.linspace(0, 2, 24)

    def row(label, v, x):
        return {
            "label": label,
            "pilot": v[:, None].tolist(),
            "positions": x[:, None].tolist(),
        }

    return protocol.Question(
        **(
            {
                "forecast_sha256": "0" * 64,
                "role": "delayed",
                "sensor": "instrument",
                "link": "unique_supported",
                "positions": [f"p{k}" for k in range(24)],
                "pilot_ids": [f"c{k}" for k in range(12)],
                "pilot_readings": (a + 1).tolist(),
                "proposed": row("storage", a, b),
                "rivals": [row("aux", a**2, b**2)],
                "tolerance": 0.06,
                "sd": 0.1,
                "repeats": 2,
                "posterior_threshold": 0.95,
                "target_power": 0.9,
                "alpha": 0.05,
                "alternatives": [4, 1, 1],
            }
            | changes
        )
    )


def test_draws_obey_joint_predicate_and_never_fabricate_rare_condition():
    x, r, _, panel, prior, rule = geometry()
    for v in (0, 1, 2):
        draws = predictive.given_claim(
            panel, prior, v, rule, 100, np.random.default_rng(v)
        )
        assert draws.shape == (100, len(x))
        assert np.all(panel.margins(panel.distances(draws), rule) > 0)
    alias = bayes.Mixture(r[None], np.array([1e-5]), np.ones((1, 1)))
    assert (
        predictive.given_claim(panel, alias, 0, rule, 32, np.random.default_rng(1))
        is None
    )


def test_unconditional_endorsement_chance_uses_both_bayes_and_error_control():
    *_, rule = geometry()
    # At small detection rates the posterior threshold gives a tighter limit.
    assert predictive.yield_interval((0.1, 0.2), (0, 0.002), rule) == pytest.approx(
        (0, 0.2 * 0.002 / 0.95)
    )
    assert predictive.yield_interval((0.3, 0.5), (0.7, 0.9), rule) == pytest.approx(
        (0.3 * 0.7, 0.5 * (0.9 + rule.alpha))
    )
    with pytest.raises(ValueError, match="probability"):
        predictive.yield_interval((1, 0.1), (0, 1), rule)


def test_planner_uses_only_pilot_and_prespecified_design(tmp_path):
    root = tmp_path / "example"
    q = design()
    answer = predictive.run(q, root, draws=96)
    assert answer["status"] == "planned"
    assert set(answer["adequate"]["nominal"]) <= {1, 2, 4}
    assert answer == predictive.run(q, root, draws=96)
    assert answer == predictive.run(q, root, draws=96, verify=True)
    with pytest.raises(ValueError):
        predictive.run(design(tolerance=0.05), root, draws=96)
    withheld = predictive.run(design(link="unlinked"), tmp_path / "bad", draws=96)
    assert withheld["status"] == "withheld"
    assert "vertices" not in withheld
    with pytest.raises(ValueError, match="Extra"):
        design(sensor_measurements=[[0.1] * 24])


def test_perfect_copy_does_not_increase_probabilities(tmp_path):
    import json

    predictive.run(design(rho=1.0), tmp_path, draws=100)
    for f in tmp_path.glob("vertex_*.json"):
        result = json.loads(f.read_bytes())
        assert result["budgets"]["1"] == result["budgets"]["4"]


def test_archived_planner_requires_only_the_pilot():
    from scripts.physical_evidence import predictive_study

    bare = {
        "proposed": "3" * 64,
        "claim": {"kind": "state"},
        "lengths": [25],
        "sampling": {
            "pilot": [1, 3, 5, 17],
            "assessment": {"2": {"indices": [2, 4, 6, 8, 10]}},
        },
    }
    x = np.arange(25)
    traces = {"proposed": x, "proxy": np.column_stack((x**2, x**3))}
    a = predictive_study.question(bare, "w", [2.0, 4.0, 5.0, 6.0], traces, 7)
    assert a.alpha == pytest.approx(0.05 / 7)
    assert len(a.pilot_readings) == 4
    assert len(a.rivals[0].positions[0]) == 2
    with pytest.raises(ValueError, match="pilot"):
        predictive_study.question(bare, "w", x.tolist(), traces, 7)
