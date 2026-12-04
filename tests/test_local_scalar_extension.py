"""Local edits keep inherited affine support and integrate only the added source."""

import json

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.research import local_scalar_extension as family
from autoformalism.research import public_signal_equations as scalar


def _parent(feedback=-1.2, shift=0.35):
    return {
        "target": "y",
        "terms": [
            {"kind": "level", "channels": ["y"], "coefficient": feedback},
            {"kind": "increment", "channels": ["v"], "coefficient": shift},
        ],
    }


def _exact(t, u, v, y0, kind, feedback, centers):
    """Integrate the full ODE on successive intervals with linear inputs."""
    result = [[y0, 0.43]]
    for i, h in enumerate(np.diff(t)):
        du, dv = (u[i + 1] - u[i]) / h, (v[i + 1] - v[i]) / h

        def rhs(s, states, i=i, du=du, dv=dv):
            y, z = states
            ui, vi = u[i] + s * du - centers[0], v[i] + s * dv
            if kind == "product":
                return [feedback * y + 0.35 * dv + 0.8 * ui * (vi - centers[1]), 0]
            return [feedback * y + 0.35 * dv + z, -1.2 * z + 0.8 * ui]

        result.append(
            solve_ivp(rhs, (0, h), result[-1], rtol=1e-11, atol=1e-12).y[:, -1]
        )
    return np.array(result)[:, 0]


@pytest.mark.parametrize("feedback", [-1.2, 0.0, 0.26])
@pytest.mark.parametrize("kind", ["lag", "product"])
def test_interval_forecast_and_causality(kind, feedback):
    t = np.array([2, 2.2, 2.5, 3.3, 3.8, 4.3])
    u, v = np.sin(t), np.cos(1.6 * t)
    centers = [0.38, -0.23] if kind == "product" else [0.38]
    model = {
        **_parent(feedback),
        "names": ["u", "v"],
        "kind": kind,
        "drivers": ["u", "v"] if kind == "product" else ["u"],
        "input_centers": centers,
        "gain": 0.8,
        "latent_initial": 0.43,
        "decay": 1.2,
    }
    y = family.forecast(model, t, 0.9, {"u": u, "v": v})
    np.testing.assert_allclose(
        y, _exact(t, u, v, 0.9, kind, feedback, centers), atol=2e-10
    )
    u[4:] += 4.0
    np.testing.assert_array_equal(
        y[:4], family.forecast(model, t, 0.9, {"u": u, "v": v})[:4]
    )


@pytest.mark.parametrize("kind,drivers", [("product", ("v", "u")), ("lag", ("u",))])
def test_fit_local_parent_support_and_held_training_trajectory(kind, drivers):
    t = np.linspace(0, 6, 26)
    rows = []
    for i in range(5):
        sign = (-1) ** i
        u = sign * np.sin(t * (0.56 + 0.21 * (i // 2)))
        v = sign * np.cos(t * (0.71 + 0.29 * (i // 2)))
        initial = 0.54 * (i - 0.5)
        centers = [0, 0] if kind == "product" else [0]
        y = _exact(t, u, v, initial, kind, -1.2, centers)
        rows.append(
            {
                "id": f"train_{i}",
                "time": t,
                "targets": {"y": y},
                "supplied": {"u": u, "v": v},
            }
        )
    parent = _parent(-0.8, 0.17)
    model = json.loads(
        json.dumps(family.fit(parent, rows[:4], kind=kind, drivers=drivers))
    )
    assert model["train_nmse"] < 1e-13 < model["parent_train_nmse"]
    assert model["optimizer_nfev"] <= 30
    assert model["n_parameters"] == len(parent["terms"]) + (3 if kind == "lag" else 1)
    assert model["drivers"] == sorted(drivers)
    assert [t["kind"] for t in model["terms"]] == ["level", "increment"]
    np.testing.assert_allclose(
        [v["coefficient"] for v in model["terms"]], [-1.2, 0.35], atol=1e-6
    )
    if kind == "lag":
        assert model["decay"] == pytest.approx(1.2, abs=1e-5)
        assert model["latent_initial"] == pytest.approx(0.43, abs=1e-6)
    row = rows[-1]
    np.testing.assert_allclose(
        family.forecast(model, t, row["targets"]["y"][0], row["supplied"]),
        row["targets"]["y"],
        atol=1e-6,
    )
    warm = family.fit(parent, rows[:4], kind=kind, drivers=drivers, max_nfev=0)
    assert (
        warm["parent_train_nmse"] == warm["train_nmse"] and warm["optimizer_nfev"] == 0
    )
    np.testing.assert_array_equal(
        family.forecast(warm, t, 0.4, row["supplied"]),
        scalar.forecast(parent, t, 0.4, row["supplied"]),
    )
    with pytest.raises(ValueError, match="train_"):
        family.fit(parent, [rows[0] | {"id": "val_000"}], kind=kind, drivers=drivers)
    with pytest.raises(ValueError, match="drivers"):
        family.fit(parent, rows, kind=kind, drivers=("missing",))
    with pytest.raises(ValueError, match="inventory"):
        family.forecast(model, t, 0.2, {"u": u})


@pytest.mark.parametrize("kind,drivers", [("product", ("u", "u")), ("lag", ("u",))])
@pytest.mark.parametrize("empty", [True, False])
def test_empty_or_increment_only_carrier(kind, drivers, empty):
    t = np.linspace(0, 3, 20)
    rows = [
        {
            "id": f"train_{i}",
            "time": t,
            "targets": {"y": np.sin(t) + i},
            "supplied": {"u": np.cos(t) + i / 4, "v": t + i},
        }
        for i in range(2)
    ]
    parent = _parent()
    parent["terms"] = [] if empty else parent["terms"][1:]
    model = family.fit(parent, rows, kind=kind, drivers=drivers, max_nfev=4)
    assert model["train_nmse"] <= model["parent_train_nmse"]
    assert len(model["terms"]) == len(parent["terms"])
    assert model["n_parameters"] == len(parent["terms"]) + (3 if kind == "lag" else 1)
    warm = family.fit(parent, rows, kind=kind, drivers=drivers, max_nfev=0)
    np.testing.assert_array_equal(
        family.forecast(warm, t, 0.4, rows[0]["supplied"]),
        scalar.forecast(parent, t, 0.4, rows[0]["supplied"]),
    )


@pytest.mark.parametrize("kind,drivers", [("scalar", ()), ("lag", ("u",))])
def test_optimizer_numerical_failure_preserves_warm_start(monkeypatch, kind, drivers):
    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("synthetic singularity")

    monkeypatch.setattr(family, "least_squares", fail)
    row = {
        "id": "train_0",
        "time": [0, 1, 2],
        "targets": {"y": [1, 2, 0]},
        "supplied": {"u": [0, 2, 0], "v": [1, 1, 2]},
    }
    model = family.fit(_parent(), [row], kind=kind, drivers=drivers)
    assert model["train_nmse"] == model["parent_train_nmse"]
    assert model["optimizer_nfev"] is None
    assert model["optimizer_status"].startswith("numerical_failure")


@pytest.mark.parametrize("empty", [True, False])
def test_matched_scalar_refit_matches_independent_equal_event_loss(empty):
    """Events of very different lengths and variations must receive equal weight."""
    rows = []
    for i, n in enumerate([23, 131]):
        t = np.linspace(0, 1 + i, n)
        v = (1 + i) * t
        y = 0.5 + (1 + i) * 0.75 * v
        rows.append(
            {"id": f"train_{i}", "time": t, "targets": {"y": y}, "supplied": {"v": v}}
        )
    parent = _parent()
    parent["terms"] = [] if empty else parent["terms"][1:]
    fitted = family.fit(parent, rows, kind="scalar", drivers=())
    assert fitted["n_parameters"] == len(parent["terms"])
    assert "gain" not in fitted and fitted["input_centers"] == []
    if empty:
        assert fitted["optimizer_nfev"] == 0
        assert fitted["optimizer_status"] == "no_parameters"
    else:
        w = [np.mean(r["supplied"]["v"] ** 2) for r in rows]
        optimum = np.average([0.75, 1.5], weights=w)
        assert fitted["terms"][0]["coefficient"] == pytest.approx(optimum, rel=1e-7)
        assert fitted["train_nmse"] < fitted["parent_train_nmse"]
    v = np.var(np.concatenate([r["targets"]["y"] for r in rows]))
    losses = []
    for r in rows:
        initial = r["targets"]["y"][0]
        args = (r["time"], initial, r["supplied"])
        forecast = family.forecast(fitted, *args)
        np.testing.assert_array_equal(scalar.forecast(fitted, *args), forecast)
        losses.append(np.mean((r["targets"]["y"] - forecast) ** 2) / v)
    assert fitted["train_nmse"] == pytest.approx(np.mean(losses))
