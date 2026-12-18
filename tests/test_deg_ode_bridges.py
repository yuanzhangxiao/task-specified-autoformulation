"""Cross-check cumulative incidence identities and held-age information barriers."""

import numpy as np
import pytest

from scripts import deg_ode_bridges as links
from scripts import deg_ode_transfer as study


@pytest.fixture(scope="module")
def fixture():
    spec = links.family.Proposal(cap=4, closure="range")
    chosen = {
        "spec": spec.model_dump(),
        "params": links.family.construct(spec)[1]["parameters"],
    }
    return chosen, links.library(chosen)


def test_factored_rate_matches_integrated_autoformalism_graph(fixture):
    chosen, lib = fixture
    for key in links.RULES:
        direct = links.run(chosen, key, 0.18)
        cached = links.signal(lib, key, 0.18)
        assert direct.min() >= -1e-10
        np.testing.assert_allclose(direct, np.diff(cached, axis=1), atol=1e-10)
    with pytest.raises(ValueError, match="Unknown"):
        links.build(chosen, "malformed")


def test_equivalence_limits_and_delayed_flux(fixture):
    _, lib = fixture
    np.testing.assert_array_equal(
        links.signal(lib, "residual", 0), links.signal(lib, "window", 0)
    )
    for key in ("competition", "residual", "graded"):
        np.testing.assert_allclose(links.signal(lib, key, 1), lib["a1"])
    np.testing.assert_allclose(lib["waiting"] + lib["delay"], lib["hits"], atol=1e-14)
    s = 1 - links.signal(lib, "first", 0.04)
    assert s.min() > 0 and s.max() == 1
    np.testing.assert_allclose(-np.log(s), 0.04 * lib["a1"])


def test_profile_recovery_and_no_85_input(fixture):
    _, lib = fixture
    u = links.signal(lib, "first", 0.037)
    rate = links.ages.group(links.ages.mix(50, 13) @ np.diff(u, axis=1)) * 160000
    result = links.fit(lib, "first", "width", rate[:12], np.full(12, 1e5))
    np.testing.assert_allclose(rate, result["predicted"], rtol=1e-7)
    assert result["r"] == pytest.approx(0.037)
    assert result["width"] == pytest.approx(13)
    for n in (0, 11, 13):
        with pytest.raises(ValueError, match="25-84"):
            links.fit(lib, "first", "width", rate[:n], np.full(n, 1e5))
    with pytest.raises(ValueError):
        links.parameters("first", "unknown")


def test_block_resampling_prior_lock_and_direction(tmp_path):
    with pytest.raises(ValueError, match="Freeze"):
        study.evaluate(tmp_path)
    codes = list(study.panel.COUNTRIES)[:3]
    rows = {
        code: {
            "observed": 50.0,
            "predictions": {
                k: (60.0 if k == "carry" else 49.0)
                for k in (*study.RULES, *study.CONTROLS)
            },
        }
        for code in codes
    }
    report = study.summarize(rows)
    assert report == study.summarize(rows)
    assert report["scores"][links.PRIMARY]["wins"] == 3
    assert report["scores"]["carry"]["country_difference"] == pytest.approx(-18)
    rows[codes[0]]["observed"] = 0
    with pytest.raises(ValueError, match="nonzero"):
        study.summarize(rows)
