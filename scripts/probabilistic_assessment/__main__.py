"""Issue probability forecasts and assess one public intervention question."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.constructed_assessment import apply, task
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.ordered_assessment import storage

from . import evidence, posterior

HERE = Path(__file__).resolve().parent


def bind(root: Path, cfg: dict, settings: dict, *, extra: tuple[str, ...] = ()) -> str:
    """Bind entire source of the primary estimator and graph search."""

    def files(base, names):
        return {n: ids.sha(base / (n + ".py")) for n in names}

    return locks.pin(
        root,
        {"construction": cfg, "analysis": settings},
        {
            "local": files(
                HERE,
                ("__init__", "__main__", "posterior", "magnitudes", "evidence", *extra),
            ),
            "construction": files(
                HERE.parent / "constructed_assessment",
                [
                    "__init__",
                    "apply",
                    "task",
                    "models",
                    "construction",
                    "contrasts",
                    "review",
                    "trial",
                ],
            ),
            "ordered": files(
                storage.HERE,
                [
                    "__init__",
                    "assessment",
                    "bank",
                    "exchange",
                    "geometry",
                    "ordered",
                    "predictive",
                    "storage",
                    "transfer",
                ],
            ),
            "graph": locks.revision(
                "basis",
                "bayes",
                "construct",
                "contrasts",
                "evidence",
                "language",
                "portable",
                "rank",
                "release",
                "search",
                "topology",
            ),
            "identity": ids.sha(Path(ids.__file__)),
        },
    )


def run(
    stage: str,
    public: Path,
    root: Path,
    issued: str | None = None,
    outcomes: Path | None = None,
) -> dict:
    """No B responses allowed at issue. An assessment cannot replace B on resume."""
    if stage not in ("issue", "assess") or (
        issued is not None,
        outcomes is not None,
    ) != ((stage == "assess",) * 2):
        raise ValueError("Provide --issued and --outcomes together at assessment only")
    cfg = task.settings()
    raw = ids.sha(public)
    payload = storage.read(public, raw)
    ids.exact(
        payload, {"assumptions", "experiment", "background", "statement", "prior"}
    )
    prior = posterior.Prior.read(payload.pop("prior"))
    case = apply.prepare(payload, cfg)
    with _lock(root):
        plan = bind(root, cfg, {"public": raw})
        forecasts = root / "forecasts.json"
        if issued is not None:
            storage.read(forecasts, issued)
        forecast = evidence.issue(case, prior, cfg)
        ids.write(forecasts, {"plan": plan, "value": forecast.record()})
        if stage == "issue":
            return {
                "issued": ids.sha(forecasts),
                "dimensions": list(forecast.law.geometry.dimensions),
                "graphs": len(forecast.law.menus[cfg["primary"]]),
            }
        outcome_sha = ids.sha(outcomes)
        obs = case.outcome(storage.read(outcomes, outcome_sha))
        token = ids.write(
            root / "outcomes.json", {"issued": issued, "response": outcome_sha}
        )[ids.DIGEST]

        def measure():
            rec = evidence.evaluate(case, forecast, obs, cfg)
            rec.pop("comparison_only")
            rec["statement"] = payload["statement"]
            rec["assessment"] = rec.pop("statements")[payload["statement"]]
            return rec

        rec = locks.stage(root, "assessment", token, measure)
        return {
            "result": ids.sha(root / "assessment.json"),
            "survive": rec["survive"],
            "judgement": rec["assessment"]["judgement"],
            "action": rec["assessment"]["action"],
            "model_conditional": rec["probability"]["central"],
            "on_supplied_comparisons": rec["sizes"]["largest_observed_block"],
            "flags": rec["flags"],
            "used_for_exclusion": False,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["issue", "assess"])
    p.add_argument("--public", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--issued")
    p.add_argument("--outcomes", type=Path)
    print(json.dumps(run(**vars(p.parse_args())), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
