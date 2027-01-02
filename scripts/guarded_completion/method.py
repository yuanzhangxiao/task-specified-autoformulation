"""Estimator, training protocol, transport, and inherited implementation identity."""

from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.graph_completion import method as base

PLAN = ids.PROJECT / "docs/PHASE_C_GUARDED_COMPLETION_PLAN.md"
FILES = (
    "__init__",
    "certificate",
    "gram",
    "policy",
    "method",
    "panel",
    "release",
    "single",
)


def version():
    return {
        "name": "guarded-completion-1",
        "inherited": p.digest(base.version()),
        "protocol": {"PLAN": ids.sha(PLAN)},
        "source": {s: p.sha(Path(__file__).with_name(s + ".py")) for s in FILES},
    }
