"""Identity of the training algorithm, custody transport and commitments."""

from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.guarded_completion import method as prior

FILES = (
    "__init__",
    "method",
    "admit",
    "proof",
    "features",
    "fit",
    "edits",
    "measured",
    "menu",
    "local",
    "policy",
    "history",
    "single",
    "panel",
    "release",
)


def version():
    inherited = prior.version()
    return {
        "name": "joint-admission-1",
        "inherited": p.digest(inherited),
        "completion": inherited["inherited"],
        "protocol": {
            v: ids.sha(ids.PROJECT / "docs" / f"PHASE_C_JOINT_ADMISSION_{v}.md")
            for v in ("PLAN", "METHOD")
        },
        "source": {k: p.sha(Path(__file__).with_name(k + ".py")) for k in FILES},
    }
