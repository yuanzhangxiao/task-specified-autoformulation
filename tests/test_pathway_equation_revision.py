"""Check nonlinear rollout, training-event ranking, and public composition."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.research import freeze_candidates as fc
from autoformalism.research import pathway_equation_revision as revision
from scripts import run_public_freeze_rehearsal as runner


def term(kind, names, gain):
    return {"kind": kind, "channels": names, "coefficient": gain}


@pytest.mark.parametrize(
    "time", [np.linspace(0, 2.5, 18), np.array([0, 0.15, 0.8, 1.7, 2.5])]
)
def test_product_with_feedback_and_readout_shift_matches_original_ode(time):
    a = np.sin(time)
    b = np.cos(1.2 * time)
    c = {
        "fitted": True,
        "targets": ["y"],
        "supplied": ["a", "b"],
        "memory": None,
        "terms": {
            "y": [
                term("product", ["a", "b"], 1.6),
                term("square", ["b"], -0.4),
                term("level", ["y"], -0.8),
                term("increment", ["a"], 0.25),
            ]
        },
    }
    pred = fc.forecast(c, time, {"y": 0.73}, {"a": a, "b": b})
    reference = [0.73]
    for j in range(len(time) - 1):
        lo, hi = time[j : j + 2]
        slope = (a[j + 1] - a[j]) / (hi - lo)

        def rhs(t, y, slope=slope):
            alpha = np.interp(t, time, a)
            beta = np.interp(t, time, b)
            return 1.6 * alpha * beta - 0.4 * beta**2 - 0.8 * y + 0.25 * slope

        result = solve_ivp(rhs, (lo, hi), [reference[-1]], rtol=1e-12, atol=1e-14)
        reference.append(result.y[0, -1])
    np.testing.assert_allclose(pred["y"], reference, atol=1e-10, rtol=1e-10)
    assert set(fc.describe(c)["rhs_sources"]["y"]) == {"y", "a", "b"}


def test_fitting_events_nominate_and_recover_missing_product():
    t = np.arange(21) / 10
    c = {
        "fitted": False,
        "targets": ["y"],
        "supplied": ["a", "b"],
        "memory": None,
        "terms": {"y": [{"kind": "level", "channels": ["a"]}]},
        "pathway_routes": [{"requirement_id": "forced", "path": ["a", "y"]}],
    }
    rows = []
    for i in range(8):
        a = 2 + np.sin((1 + i) * t)
        b = 0.9 + np.cos((2 + i) * t)
        dy = np.diff(t) * (
            0.1 * (a[:-1] + a[1:]) / 2
            + (a[:-1] * b[:-1] + a[1:] * b[1:]) / 2
            - np.diff(a) * np.diff(b) / 6
        )
        rows.append(
            {
                "id": f"train_{i:03}",
                "time": t,
                "supplied": {"a": a, "b": b},
                "targets": {"y": np.r_[i, i + np.cumsum(dy)]},
            }
        )
    (child,) = revision.nominate(c, rows, "y", finalists=1)
    assert child["revision"]["added_term"] == {
        "kind": "product",
        "channels": ["a", "b"],
    }
    assert child["pathway_routes"] == c["pathway_routes"]
    m = fc.fit_candidate(child, rows, max_nfev=2)
    for row in rows:
        np.testing.assert_allclose(
            fc.forecast(m, t, {"y": row["targets"]["y"][0]}, row["supplied"])["y"],
            row["targets"]["y"],
            atol=1e-10,
        )
    with pytest.raises(ValueError, match="training events"):
        revision.nominate(c, [rows[0] | {"id": "val_000"}, rows[1]], "y", finalists=1)


def test_public_legacy_composition_and_profile_binding():
    packet = runner.PUBLIC / "phase_c_dalla_man_t2_canonical_named_easy_rates_v1"
    profile = "phase_b_dalla_man_t2_canonical_named_easy"
    contract = runner.load_pathway_contract(packet, profile)
    assert [(a["source"], a["target"]) for a in contract["required_paths"]] == [
        ("meal_rate_g_per_min", "Gp"),
        ("I", "U"),
        ("Uii", "U"),
    ]
    with pytest.raises(ValueError, match="profile"):
        runner.load_pathway_contract(packet, profile.replace("easy", "hard"))


def test_refit_keeps_a_previously_zero_source_free():
    rows = []
    for i in range(4):
        u = np.arange(5) * i
        y = np.arange(5) ** 2 * i / 2
        rows.append(
            {
                "time": np.arange(5),
                "id": f"train_{i}",
                "targets": {"y": y},
                "supplied": {"u": u},
            }
        )
    c = {
        "targets": ["y"],
        "supplied": ["u"],
        "terms": {"y": [term("level", ["u"], 0.0)]},
        "memory": None,
        "fitted": True,
        "pathway_routes": [{"requirement_id": "driver", "path": ["u", "y"]}],
    }
    contract = {
        "targets": ["y"],
        "external_inputs": ["u"],
        "auxiliaries": [],
        "requirements": [{"id": "driver", "text": "A public driver of y."}],
        "required_paths": [
            {"requirement_id": "driver", "source": "u", "target": "y", "kind": "path"}
        ],
        "initialization_mode": "shared_causal_initialization",
    }
    assert not runner.pathway_structure(c, contract)["valid"]
    record = runner.screened_fit(
        c,
        rows,
        contract,
        {"y": 1},
        {"data_witness_tolerance_in_fitting_sd": 0.01},
        lambda: {"fit_marker": "ran"},
    )
    assert record["fit_marker"] == "ran" and record["fit_requested"]


def test_incomplete_parent_cannot_protect_shape():
    assert not runner.protected_comparison({"mean": None}, {"mean": 0.01}, ["y"], {})[
        "eligible"
    ]
