"""Verify synthetic panel generation independently of fitting and model choice."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import expm

from autoformalism.research import common_input_revision, transfer_panel
from autoformalism.research import trajectory_function_fitting as solver


@pytest.mark.parametrize("case", transfer_panel.cases())
def test_pairing_and_split_isolation(case):
    contract, train = transfer_panel.train_case(case)
    audit = transfer_panel.audit_case(case)
    assert contract["targets"] == ["source", "receiver"]
    assert contract["required_inputs"] == ["drive"]
    assert [p["kind"] for p in contract["required_paths"]] == ["path", "delayed_path"]
    assert len(train) == 7 and len(audit) == 4
    assert len(common_input_revision.schedule_pairs(train, "drive")) == 3
    with pytest.raises(ValueError, match="train"):
        common_input_revision.schedule_pairs([*train, *audit], "drive")

    relaxation = train[-1]
    assert not any(relaxation["inputs"]["drive"])
    x = relaxation["targets"]["source"]
    assert x[0] > 3 and x[-1] == pytest.approx(1, abs=1e-6)
    pulses, preparations = set(), set()
    for split, raw in (("train", train[:-1]), ("audit", audit)):
        rows = solver._rows(raw, split)
        for off, on in zip(rows[::2], rows[1::2], strict=True):
            assert on.time == off.time == tuple(range(45))
            assert set(on.targets) == set(off.targets) == set(contract["targets"])
            assert not any(off.inputs["drive"])
            pulse = on.inputs["drive"]
            assert max(pulse) > 0 and pulse[0] == pulse[-1] == 0
            pulses.add(pulse)
            preparations.add(on.targets["receiver"][0])
            peaks = []
            for name in contract["targets"]:
                a, b = off.targets[name], on.targets[name]
                assert a[0] == b[0] and min(*a, *b) >= 0
                difference = np.subtract(b, a)
                assert np.min(difference) > -1e-9
                peaks.append(int(np.argmax(difference)))
            assert 0 < peaks[0] < peaks[1] < 44
    assert len(pulses) == len(preparations) == 5


def test_linear_control_matches_exact_piecewise_linear_solution():
    # Deviation from the zero-drive equilibrium. The fourth state is the
    # instantaneous drive, the fifth its slope on a single unit interval.
    matrix = [
        [-1 / 2.5, 0, 0, 1 / 2.5, 0],
        [1 / 4, -1 / 4, 0, 0, 0],
        [0, 1.15 / 3.5, -1 / 3.5, 0, 0],
        [0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0],
    ]
    step = expm(matrix)
    _, train = transfer_panel.train_case("linear")
    for row in [*train, *transfer_panel.audit_case("linear")]:
        source, receiver = (row["targets"][key] for key in ("source", "receiver"))
        state = [source[0] - 1, source[0] - 1, receiver[0] - 1.85]
        predicted = []
        u = row["inputs"]["drive"]
        for drive, slope in zip(u[:-1], np.diff(u), strict=True):
            state = (step @ [*state, drive, slope])[:3]
            predicted.append([state[0] + 1, state[2] + 1.85])
        actual = np.column_stack([source[1:], receiver[1:]])
        np.testing.assert_allclose(predicted, actual, rtol=0, atol=2e-10)


def test_common_contract_and_upstream_isolation():
    data = {case: transfer_panel.train_case(case) for case in transfer_panel.cases()}
    contract, reference = data["linear"]
    assert all(c == contract for c, _ in data.values())
    for i, row in enumerate(reference):
        assert all(rows[i]["inputs"] == row["inputs"] for _, rows in data.values())
        outputs = [
            data[key][1][i]["targets"]
            for key in ("cascade", "cooperative", "saturating")
        ]
        for other in outputs[1:]:
            np.testing.assert_allclose(other["source"], outputs[0]["source"], atol=1e-9)
        if any(row["inputs"]["drive"]):
            assert max(outputs[0]["source"]) < max(row["targets"]["source"])
            # A high receiver preparation can hide a pulse's peak in the
            # absolute curve. Compare changes from matched controls instead.
            responses = [
                np.subtract(
                    rows[i]["targets"]["receiver"], rows[i - 1]["targets"]["receiver"]
                )
                for case, (_, rows) in data.items()
                if case != "linear"
            ]
            assert len({round(max(d), 6) for d in responses}) == 3


def test_training_never_simulates_audit(monkeypatch):
    monkeypatch.setattr(transfer_panel, "_AUDIT", None)
    first = transfer_panel.train_case("linear")
    assert transfer_panel.train_case("linear") == first


def test_unsupported_and_failed_solves_are_rejected(monkeypatch):
    for generate in (transfer_panel.train_case, transfer_panel.audit_case):
        with pytest.raises(ValueError, match="Unknown"):
            generate("unknown")
    monkeypatch.setattr(
        transfer_panel, "solve_ivp", lambda *a, **k: SimpleNamespace(success=False)
    )
    with pytest.raises(ArithmeticError, match="Incomplete"):
        transfer_panel.train_case("linear")
