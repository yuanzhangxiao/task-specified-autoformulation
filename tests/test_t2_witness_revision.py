"""Check the edit family at the actual five-state ODE boundary."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import t2_witness_revision as study
from tests.test_t2_saturating_meal_fit import parent


def candidate(kind, source, modifier=None, *, gain=1.0, strength=0.25):
    e = study.rules.Edit(kind, source, modifier)
    return {
        "id": e.key,
        "kind": kind,
        "source": source,
        "modifier": modifier,
        "start_gain": gain,
        "start_strength": strength,
    }


def two_events():
    row, ep = parent()
    rows = [deepcopy(row) for _ in range(2)]
    ids = ["train_900", "train_901"]
    for i, r in enumerate(rows):
        r["trajectory_id"] = ids[i]
        r["inputs"][study.shape.ode.MEAL] *= 1 + i
        r["targets"] = study.predict(ep, r)
    ep = ep | {"reference": ep["reference"] | {"fit_ids": ids}, "fit_ids": ids}
    return ep, rows


@pytest.mark.parametrize("signal", ["simulated", "measured"])
def test_nested_zero_preserves_all_targets_and_sources(signal):
    row, ep = parent()
    ref = study.base.predict(ep, row, signal)
    for ed in study.rules.edits(study.GAINS, [{"passed": False}]):
        spec = candidate(ed.kind, ed.source, ed.modifier)
        for k, y in study.predict(
            ep | {"revision": spec, "strength": 0.0}, row, signal
        ).items():
            np.testing.assert_allclose(y, ref[k], atol=1e-10, rtol=2e-14)


@pytest.mark.parametrize("source,modifier", [("meal", "glucose"), ("glucose", "meal")])
def test_gate_targets_direct_or_delayed_path_and_preserves_causality(source, modifier):
    row, ep = parent()
    ep = ep | {"parameters": ep["parameters"] | {"i_glucose": 1.5, "i_meal": 1.0}}
    t = np.asarray(row["time"])
    row = row | {
        "targets": row["targets"]
        | {"Gp": row["targets"]["Gp"] + 140 * np.exp(-(((t - 50) / 9) ** 2))}
    }
    spec = candidate("gate", source, modifier)
    f, gp = study.base._glucose(ep, [row], "measured", ep["reference"]["substeps"])
    drv = study.shape.Drives.prepare(ep, f, gp)
    x, y = (drv.meal, drv.excess) if source == "meal" else (drv.excess, drv.meal)
    p = ep["parameters"]
    scale = ep["reference"]["normalizers"]["I"][1]

    def lag(values, tag):
        return study.shape.ode._lag(values, np.zeros_like(f.i0), np.exp(p[tag]), f.dt)

    shift = p[study.GAINS[source]] * x * (-y / (1 + y))
    if source == "glucose":
        shift = lag(shift, "log_tau_delay")
    obj = ep | {"revision": spec, "strength": -1.0}
    old = study.predict(ep, row, "measured")["I"]
    forecast = study.predict(obj, row, "measured")["I"]
    np.testing.assert_allclose(
        forecast,
        old + scale * lag(shift, "log_tau_insulin")[0, :: f.substeps],
        atol=1e-10,
    )
    assert np.all(forecast >= 0) and np.max(old - forecast) > 0.01
    blind = row | {"targets": {k: [v[0]] for k, v in row["targets"].items()}}
    for k, v in study.predict(obj, blind).items():
        np.testing.assert_array_equal(v, study.predict(obj, row)[k])


def test_no_peak_evidence_abstains_and_recovery_uses_a_matched_budget():
    ep, rows = two_events()
    nom = study.propose(ep, rows)
    assert (
        nom["levels"]
        == nom["generated"]
        == nom["initial_selected"]
        == nom["selected"]
        == []
    )
    assert nom["screen_evaluations"] == 0 and nom["fit_ids"] == ep["fit_ids"]
    assert all(w["passed"] for w in nom["triggers"].values())
    for spec in (study.LINEAR, candidate("gate", "glucose", "meal")):
        f = study.fit(ep, rows, spec, budget=4)
        assert f["rank"] <= f["archived_rank"] and 2 <= f["nfev"] <= 4
        assert f["parameters"]["d_action"] == ep["parameters"]["d_action"]


def test_persistent_peaks_expand_and_invalid_inputs_fail_closed():
    ep, rows = two_events()
    for r in rows:
        t = np.array(r["time"])
        r["targets"]["I"] += 90 * np.exp(-(((t - 75) / 8) ** 2))
    nom = study.propose(ep, rows)
    assert [v["level"] for v in nom["levels"]] == [0, 1]
    assert len(nom["generated"]) == 4 and set(nom["selected"]) <= set(nom["supported"])
    for k in nom["generated"]:
        p = nom["candidates"][k]
        assert set(p["event_comparisons"]) == set(ep["fit_ids"])
        assert p["screen_evaluations"] > 1
    with pytest.raises(ValueError, match="fitting events"):
        study.propose(ep, [rows[0], rows[0]])
    with pytest.raises(ValueError, match="training event"):
        study.predict(ep, rows[0] | {"trajectory_id": "hidden_000"}, "measured")
    with pytest.raises(ValueError, match="zero shape"):
        study.predict(ep | {"revision": study.LINEAR, "strength": 1}, rows[0])
