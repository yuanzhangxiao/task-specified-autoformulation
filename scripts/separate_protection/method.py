"""Identity of the upstream constructor, one refit, decisions and transport."""

from pathlib import Path

from scripts.boundary_portfolio import continue_panel
from scripts.boundary_portfolio import method as earlier
from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids

FILES = (
    "__init__",
    "method",
    "projections",
    "landmarks",
    "metrics",
    "search",
    "safety",
    "admission",
    "policy",
    "origin",
    "single",
    "panel",
    "release",
)


def version() -> dict:
    return {
        "name": "separate-protection-1",
        "inherited": p.digest(earlier.version()),
        "continuation": p.digest(continue_panel.version()),
        "source": {k: ids.sha(Path(__file__).with_name(k + ".py")) for k in FILES},
        "protocol": {
            s: ids.sha(ids.PROJECT / "docs" / f"PHASE_C_SEPARATE_PROTECTION_{s}.md")
            for s in ("PLAN", "METHOD")
        },
    }
