"""Exercise unrelated symbols, graph implications, linked claims and scope."""

from graphlib import CycleError

import pytest

from autoformalism.research.formal_task import Task
from scripts.competing_hypotheses.generation import comparisons
from scripts.competing_hypotheses.grammar import compile_program
from tests.test_formal_task import COMMON, case


def problem(inputs, outputs, requirements, aux=(), fixed=(), exclude=()):
    return Task.model_validate(
        COMMON
        | {
            "channels": [
                {
                    "name": s,
                    "role": r,
                    "unit": "",
                    **(
                        {"use": "excluded" if s in exclude else "required"}
                        if r == "external_inputs"
                        else {}
                    ),
                    **({"domain": "nonnegative"} if fixed and r == "targets" else {}),
                }
                for r, items in (
                    ("targets", outputs),
                    ("external_inputs", inputs),
                    ("auxiliaries", aux),
                    ("fixed_covariates", fixed),
                )
                for s in items
            ],
            "initialization": "observed_initial"
            if fixed
            else "common_hidden_preparation",
            "mechanisms": requirements,
        }
    )


def examples():
    yield Task.model_validate(case("memory"))
    yield problem(
        ["move"],
        ["north", "south"],
        [
            {"kind": "delayed_path", "source": "move", "target": "north"},
            {"kind": "path", "source": "north", "target": "south"},
        ],
        ["wind"],
    )
    yield problem(
        ["pulse"],
        ["angle"],
        [
            {
                "kind": "persistent_nonlinear_feedback",
                "source": "pulse",
                "target": "angle",
            }
        ],
    )
    for visible in (True, False):
        yield problem(
            ["a", "b"],
            ["state", "force"] + (["out"] if visible else []),
            [
                {"kind": "path", "source": "a", "target": "state"},
                {
                    "kind": "delayed_removal",
                    "source": "force",
                    "stock": "state",
                    "measured_rate": "out" if visible else None,
                    "baseline": "neutral",
                },
            ],
            ["neutral", "other"],
        )
    for bindings in (True, False):
        yield problem(
            ["in1", "in2", "in3"],
            ["field"],
            [
                {
                    "kind": "transport_source_exchange",
                    "target": "field",
                    "roles": {
                        "transport": "in1",
                        "source_driver": "in2",
                        "exchange_driver": "in3",
                        "source_auxiliary": "a",
                        "exchange_auxiliary": "b",
                    }
                    if bindings
                    else None,
                }
            ],
            ["a", "b"],
        )
    for connected in (True, False):
        yield problem(
            ["tap", "hose"],
            ["level"],
            [
                {
                    "kind": "threshold_storage",
                    "target": "level",
                    "local": {"inflow": "tap", "threshold": "cut", "area": "size"},
                    "upstream": {
                        "inflow": "hose",
                        "threshold": "e",
                        "area": "s",
                        "initial": "z",
                    }
                    if connected
                    else None,
                }
            ],
            fixed=["cut", "size", "s", "e", "z"],
            exclude=[] if connected else ["hose"],
        )


@pytest.mark.parametrize("task", examples())
def test_complete_graph_checks(task):
    gram = compile_program(task)
    evidence = comparisons(gram.bank, gram.requirements)
    assert all(q["compliant"] and q["rivals"] for q in evidence.values())
    assert any(h.base for h in gram.bank if not h.fails)
    for key, entry in evidence.items():
        if key != "entire":
            assert all(key in gram.bank[i].fails for i in entry["rivals"])


def test_bypass_preserves_every_input_and_the_stock_lag():
    gram = compile_program(list(examples())[4])
    rules = gram.requirements
    removal = next(f for f in rules if f.key.endswith("delayed_removal"))
    pair = next(
        h
        for h in gram.bank
        if h.choice["slow"] == "supply" and h.fails == {removal.key}
    )
    assert removal.facts <= pair.facts
    assert "force" not in pair.choice["slow"]
    rival = next(
        h
        for h in gram.bank
        if h.choice["slow"] == "parallel" and h.fails == {removal.key}
    )
    assert not rival.facts & removal.facts


def test_scope_is_explicit():
    with pytest.raises(ValueError, match="capacity"):
        compile_program(list(examples())[4], limit=1)
    task = problem(
        ["u"],
        ["s", "t"],
        [
            {"source": "s", "target": "t", "kind": "path"},
            {"source": "t", "target": "s", "kind": "path"},
        ],
    )
    with pytest.raises(CycleError):
        compile_program(task)


@pytest.mark.parametrize("task", examples())
def test_coverage_invariant_to_renaming_all_channel_roles(task):
    """Give every process a fresh vocabulary, including all input and output IDs."""
    name_map = {
        name: f"signal_{i}"
        for i, name in enumerate(sorted(c.name for c in task.channels))
    }

    def renamed(value):
        if isinstance(value, dict):
            return {k: renamed(v) for k, v in value.items()}
        if isinstance(value, list):
            return [renamed(v) for v in value]
        return name_map.get(value, value)

    new = Task.model_validate(renamed(task.model_dump(mode="json")))
    a, b = map(compile_program, (task, new))
    assert len(a.bank) == len(b.bank)

    def pattern(g):
        return [tuple(r.key in h.fails for r in g.requirements) for h in g.bank]

    assert pattern(a) == pattern(b)
