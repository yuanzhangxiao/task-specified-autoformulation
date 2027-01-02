"""Code and protocol bindings for an independent proof-only postprocessor."""

from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.guarded_completion import diagnostic
from scripts.joint_admission import method, offset

FILES = (
    "__init__",
    "method",
    "derive",
    "approve",
    "choose",
    "forecast",
    "panel",
    "release",
    "single",
)


def version():
    return {
        "name": "boundary-portfolio-1",
        "inherited": p.digest(method.version()),
        "diagnostic": p.sha(Path(diagnostic.__file__)),
        "quadratic": p.sha(Path(offset.__file__)),
        "protocol": {
            v: ids.sha(ids.PROJECT / "docs" / f"PHASE_C_BOUNDARY_PORTFOLIO_{v}.md")
            for v in ("PLAN", "METHOD")
        },
        "source": {k: p.sha(Path(__file__).with_name(k + ".py")) for k in FILES},
    }
