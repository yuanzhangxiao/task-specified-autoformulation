"""Run the predeclared mathematical controls, with immutable panel checkpoints."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation.identity import sha
from scripts.graph_release import locks
from scripts.ordered_assessment.storage import export

from . import simulation


def run(root: Path, *, smoke: bool = False) -> dict:
    here = Path(__file__).resolve().parent
    local = (
        "__init__",
        "inference",
        "geometry",
        "questions",
        "control",
        "witness",
        "simulation",
        "study",
    )
    cfg = {
        "name": "controlled_pathway_v1",
        "repetitions": 16 if smoke else 1024,
        "prior_draws": 48 if smoke else 8192,
        "alpha": simulation.ALPHA,
        "seed": simulation.SEED,
        "smoke": smoke,
    }
    with _lock(root):
        seal = locks.pin(
            root,
            cfg,
            {
                "local": {k: sha(here / (k + ".py")) for k in local},
                "graph": locks.revision("bayes", "topology"),
                "storage": sha(here.parent / "ordered_assessment/storage.py"),
                "identity": sha(here.parent / "formal_evaluation/identity.py"),
            },
        )
        records = {}
        for controlled in (False, True):
            for measured in (False, True):
                name = ("controlled" if controlled else "ordinary") + (
                    "_measured" if measured else "_hidden"
                )
                records[name] = locks.stage(
                    root,
                    name,
                    seal,
                    partial(
                        simulation.simulate,
                        controlled=controlled,
                        measured=measured,
                        repetitions=cfg["repetitions"],
                        prior_draws=cfg["prior_draws"],
                    ),
                )
        digest = export(
            root / "results.json", {"plan": seal, "config": cfg, "panels": records}
        )
        return {
            "digest": digest,
            "plan": seal,
            "panels": len(records),
            "path": str(root / "results.json"),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.output, smoke=args.smoke), indent=2))


if __name__ == "__main__":
    main()
