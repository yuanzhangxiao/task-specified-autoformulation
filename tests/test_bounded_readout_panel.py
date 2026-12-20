"""Paired controls must be executable and cannot disappear from a comparison."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.bounded_readout import panel, refit, score


def fake():
    out = {}
    for arm in ("initial", *refit.ARMS):
        for k, v in zip(refit.FAMILIES, (0.45, 0.26), strict=True):
            out[f"{arm}-{k}"] = {
                "evidence": {"max_error_bound": 2 - v},
                "model": {
                    "optimizer": {
                        "selection": {
                            "nmse": v,
                            "command_change": 0.05,
                            "plateau_penalty": 0.0,
                            "risk": v + 0.05,
                        }
                    }
                },
            }
    return out


def test_choose_and_failure_counts():
    records = fake()
    choice = panel.choose(records)
    assert choice["initial"] == "initial-cycle"
    assert choice["smallest_bound"] == "initial-cubic"
    records["both-cycle"] = {"failure": "unstable"}
    assert "both" not in panel.choose(records)
    del records["both-cycle"]
    with pytest.raises(ValueError, match="Incomplete"):
        panel.choose(records)
    result = score.summarize(
        [{"scores": {"box": 0.1, "both": 0.15}}, {"scores": {"box": 1}}]
    )
    assert result["both"]["paired"] == 1 and result["both"]["requested"] == 2
    assert result["both"]["delta"] == pytest.approx(0.05)


def test_different_sets(tmp_path):
    with pytest.raises(ValueError):
        panel.fit(tmp_path, [], {}, workers=0)
    with pytest.raises(ValueError):
        panel.fit(tmp_path, [], {})


def test_profiled_endpoint_and_replay(tmp_path, monkeypatch):
    pytest.importorskip("casadi")
    f = refit.cycle
    t = np.linspace(0, 14, 91)
    rows = []
    for j, amp in enumerate((0.0, 0.4, -0.6, 1.0)):
        u = amp * np.sin(1.2 * t)
        y = np.sin(0.6 * t + 0.05 * u)
        rows.append(
            {
                "time": t.tolist(),
                "targets": {"reading": y.tolist()},
                "inputs": {"tap": u.tolist()},
                "trajectory_id": f"record{j}",
                "covariates": {},
                "auxiliaries": {},
            }
        )
    src, out, scales, raw = f.prepare(rows)
    _, signs = f.phase._oriented(raw)
    par = f.search.initial(1.5, 1.0, 0.5)
    model = f._seal(
        {
            "equations": f.equations(),
            "protocol": f.VERSION,
            "parameters": dict(zip(f.NAMES, par.tolist(), strict=True)),
            "work": {},
            "input": src,
            "target": out,
            "scales": scales,
            "orientation": list(signs),
        }
    )
    monkeypatch.setattr(refit, "SCHEDULE", ((1, 4), (2, 2)))
    monkeypatch.setattr(refit, "ARMS", {"box": (False, False)})

    def solve():
        return panel.fit_family(tmp_path, "cycle", model, rows, "pin")

    records = solve()
    assert records == solve()
    new = records["box-cycle"]["model"]
    assert new["parameters"]["output_rate"] == model["parameters"]["output_rate"]
    assert new["work"]["additional_evaluations"] <= 6
    req = panel.inputs(rows[-1])
    z = panel.predict({"records": records, "chosen": {}}, req)
    assert len(z["attempts"]["box-cycle"]["values"]) == len(t)
    spoiled = deepcopy(req)
    spoiled["targets"] = {"future": 123}
    assert (
        "failure"
        in panel.predict({"records": records, "chosen": {}}, spoiled)["attempts"][
            "box-cycle"
        ]
    )
    model["parameters"]["bias"] += 0.1
    with pytest.raises(ValueError, match="Changed model"):
        solve()
