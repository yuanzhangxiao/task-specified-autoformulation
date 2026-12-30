"""Public labels and unavailable contrasts must not determine a structural repair."""

from dataclasses import asdict, replace
from itertools import product

import pytest

from scripts.flow_verifier import engine
from scripts.independent_verifier.training import Training
from scripts.model_discovery.inputs import Problem
from scripts.protected_functions import arms, diagnosis, opportunity, routes
from tests.test_feedback_paths_fit import oscillator
from tests.test_flow_verifier_engine import reading
from tests.test_independent_verifier_measurement import law
from tests.test_process_evidence_interpret import B
from tests.test_protected_functions_routes import matched_problem
from tests.test_rivals_grammar import problem


def _brief(aliases):
    """The dynamic roles are preserved. Spelling and lexical order are arbitrary."""
    u, y, *aux = aliases
    requirement = {"source": u, "target": y, "kind": "delayed_path"}
    return replace(B, task=problem([u], [y], [requirement], aux))


def test_same_fit_and_opportunities_after_public_rename():
    original, where, parent = matched_problem()
    brief = _brief(("stream_z", "port_a", "stream_a"))
    rows = [
        {
            "trajectory_id": f"train_{90 - i}",
            "time": row["time"],
            "inputs": {"stream_z": row["inputs"]["drive"]},
            "targets": {"port_a": row["targets"]["position"]},
            "auxiliaries": {"stream_a": row["auxiliaries"]["load"]},
            "covariates": {},
        }
        for i, row in enumerate(original.data.rows)
    ]
    t = Training.prepare(brief, rows)
    errors = law() | {"post_start_errors": "none", "target_sd": {"port_a": 0.0}}
    context = engine.context(t, reading("path"), errors)
    record = {
        "original": parent,
        "slots": [],
        "incumbent": "original",
        "gate": {"ask": False, "reason": "unresolved_optimization"},
    }
    after = opportunity.review(
        Problem(t, context, (), {}), record | {"selected": parent}, record
    )
    assert after.details == where.details
    assert arms.groups(after.details)["routed"] == "graph"
    edits = routes.shortlist(t, after)
    assert edits and edits == routes.shortlist(original.data, where)
    assert all(edit["source"] == "u2" for edit in edits)


@pytest.mark.parametrize("position", [0, 1])
def test_attribute_only_a_driver_varied_separately(position):
    """A lower bound can prove some route is missing without identifying a driver."""
    _, model = oscillator()
    extra = ["gate_q", "gate_d"]
    brief = _brief(("dial", "angle", *extra))
    for tied in (False, True):
        rows = []
        for i, (a, b) in enumerate(product((-1, 1), repeat=2)):
            levels = (a, a if tied else b)
            value = levels[position]
            rows.append(
                {
                    "trajectory_id": f"train_{30 - i}",
                    "time": [0, 1, 2],
                    "targets": {"angle": [0, value, 2 * value]},
                    "inputs": {"dial": [0, 1, 1]},
                    "auxiliaries": {
                        k: [0, x, x] for k, x in zip(extra, levels, strict=True)
                    },
                    "covariates": {},
                }
            )
        t = Training.prepare(brief, rows)
        result = diagnosis.audit(t, asdict(model), 1.5)
        assert result["bound"] == pytest.approx(1.5)
        sources = [x["source"] for x in result["witnesses"]]
        assert sources == ([] if tied else [f"u{position + 2}"])
