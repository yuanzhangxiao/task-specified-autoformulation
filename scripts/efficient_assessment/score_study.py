"""Fresh Gaussian measurement experiments using fixed public training designs."""

import json
from pathlib import Path

from autoformalism.llm.staged_topology import atomic_json
from autoformalism.staged_topology import content_hash
from scripts.competing_hypotheses import grammar, numerics, proximity
from scripts.competing_hypotheses.evaluation import ALPHA

from . import protocol, scoring


def evaluate(task, rows, i: int, j: int, timing: Path) -> dict:
    t = protocol.clock()
    pr = grammar.compile_program(task)
    frozen = proximity.roster(pr, numerics.split(task, rows, j))
    build = protocol.elapsed(t)
    data, times = scoring.study(frozen, i, j)
    atomic_json(
        timing,
        {"result_sha256": content_hash(data), "timing": {**times, "fit_menu": build}},
    )
    return data


def specification() -> dict:
    return {
        "samples": scoring.DRAWS,
        "scales": scoring.SCALES,
        "seed": scoring.SEED,
        "alpha": ALPHA,
        "epsilon": scoring.EPSILON,
    }


def code(*files: str) -> dict:
    return protocol.identity(
        ("refinement", "scoring", "score_study", *files),
        (
            "graph_release/bayes",
            *(
                "pathway_assessment/" + k
                for k in ("inference", "questions", "geometry")
            ),
            *(
                "competing_hypotheses/" + k
                for k in ("proximity", "prospective", "evaluation")
            ),
        ),
    )


def run(**kwargs) -> dict:
    return protocol.public_study(
        **kwargs,
        config={"name": "predictive_scoring_1", **specification()},
        code=code(),
        evaluate=evaluate,
    )


if __name__ == "__main__":
    print(json.dumps(run(**protocol.cli(__doc__))))
