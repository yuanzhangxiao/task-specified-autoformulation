"""Pin the estimator, public controls, language settings and issuance paths."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _runtime, _source_identity
from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.protected_functions import single as predecessor
from scripts.scratch_transfer import issue, registry, training

from . import trial

EXTRA = (
    "method",
    "initial",
    "stages",
    "regenerate",
    "catalogue",
    "experiment",
    "recheck",
    "upstream",
    "single",
    "serve",
    "issuance",
)
METHOD = "information-revision-1"


def version():
    """Adding reports or analysis does not change the registered estimator."""
    return {
        "name": METHOD,
        "runtime": _runtime(),
        "settings": p.SETTINGS_SHA,
        "original": _source_identity(),
        "local": trial.sources(),
        "inherited": p.digest(predecessor.sources()),
        "intake": {
            q.__name__: ids.sha(Path(q.__file__))
            for q in (registry, training, issue, ids)
        },
        "additional": {k: ids.sha(Path(__file__).with_name(k + ".py")) for k in EXTRA},
        "protocol": {
            k: ids.sha(
                ids.PROJECT / "docs" / ("PHASE_C_INTEGRATED_REVISION_" + k + ".md")
            )
            for k in ("PLAN", "EARLY", "METHOD", "RECHECK")
        },
    }
