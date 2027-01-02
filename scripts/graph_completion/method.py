"""Pin every new optimization and deployment path independently of reporting."""

from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.information_revision import masked, method

FILES = (
    "__init__",
    "blocks",
    "trace",
    "project",
    "offers",
    "relays",
    "parallel",
    "numeric",
    "review",
    "search",
    "selector",
    "method",
    "study",
    "single",
    "issuance",
)
# Prior archive, then the same estimator after disambiguating its import path.
ARCHIVE = "1fc1bcc4a840de3206b9a4059cbdf3a2b740670640af36027e88499afed8f36b"
REPLAY = "4949c6f411311e910b75b055f20b06a518edec6b27f2389ffb4e7f0d3ac853ea"


def version():
    return {
        "name": "graph-completion-1",
        "inherited": p.digest(method.version()),
        "diagnostic": ids.sha(Path(masked.__file__)),
        "source": {s: ids.sha(Path(__file__).with_name(s + ".py")) for s in FILES},
        "protocol": {
            s: ids.sha(ids.PROJECT / "docs" / ("PHASE_C_GRAPH_COMPLETION_" + s + ".md"))
            for s in ("PLAN", "METHOD")
        },
    }


def compatible(earlier: str, current: str) -> bool:
    """A different historical release requires independent replay evidence."""
    return earlier == current or (earlier, current) == (ARCHIVE, REPLAY)
