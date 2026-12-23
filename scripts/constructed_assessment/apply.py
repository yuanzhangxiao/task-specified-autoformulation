"""Assess one declared input on a new held-input problem, without a study roster."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.ordered_assessment import storage

from . import task, trial

STATEMENTS = (
    "unspecified",
    "influence_required",
    "influence_forbidden",
    "current_only",
    "current_or_history",
)


def prepare(public: dict, cfg: dict):
    """Require explicit experimental assumptions. These cannot be proved from arrays."""
    ids.exact(public, {"statement", "background", "assumptions", "experiment"})
    if public["statement"] not in STATEMENTS or not isinstance(
        public["background"], str
    ):
        raise ValueError("Unsupported influence statement or background")
    if public["assumptions"] != {
        "inputs": "exact_held",
        "preparation": "common_exact",
        "noise": "independent_gaussian",
        "assessment": "independent_events",
    }:
        raise ValueError("Unsupported assumptions. Leave the claim unresolved.")
    return task.prepare(public["experiment"], cfg, background=public["background"])


def _pin(root: Path, case_sha: str, cfg: dict) -> str:
    """Bind the same ranking and background search without any study metadata."""
    here = Path(__file__).resolve().parent
    return locks.pin(
        root,
        {"settings": cfg, "public": case_sha},
        {
            "local": {
                f: ids.sha(here / (f + ".py"))
                for f in [
                    "__init__",
                    "apply",
                    "task",
                    "models",
                    "construction",
                    "contrasts",
                    "review",
                    "trial",
                ]
            },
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
            "ordered": {
                n: ids.sha(storage.HERE / (n + ".py"))
                for n in [
                    "__init__",
                    "assessment",
                    "bank",
                    "exchange",
                    "geometry",
                    "ordered",
                    "predictive",
                    "storage",
                    "transfer",
                ]
            },
            "identity": ids.sha(Path(ids.__file__)),
        },
    )


def _deploy(case: task.Task, cfg: dict, issued: trial.Issued) -> dict:
    """Only the registered primary graph bank can inform a user-visible decision."""
    main = cfg["primary"]
    row = issued.record
    graphs = []
    for model in issued.menus[main]:
        v = model.record()
        # Post-start mean in measurement units. The covariance factors stay
        # reconstructible by replay, and are integrated before a decision.
        pred = model.law.mu.reshape(len(case.d.b), case.d.steps)
        v["forecast"] = (case.start + case.d.sd * pred).tolist()
        graphs.append(v)
    return {
        k: row[k]
        for k in (
            "design",
            "start",
            "source",
            "target",
            "sd",
            "clock",
            "settings",
            "dimensions",
            "geometry",
            "reference_stream",
            "diagnostics",
            "background",
        )
    } | {"search": row["work"][main], "graphs": graphs}


def _conclusion(issued: trial.Issued, statement: str, results: dict, cfg: dict) -> dict:
    name = cfg["primary"]
    outcome = results["submission"][name]
    selected = results["specification"]["questions"][statement].copy()
    working = results["probabilities"][name]
    evidence = selected.pop("reading_evidence")
    prob = outcome["prob"]
    # Presentation rounding only. Keep this out of the decision and of the
    # immutable blind-study submission, where the original bytes are audited.
    if prob is not None:
        prob = [v / sum(prob) for v in prob]
        for row in evidence:
            for k in ("mass_a", "mass_ab"):
                row[k] = min(1.0, max(0.0, row[k]))
    return {
        "source": issued.record["source"],
        "target": issued.record["target"],
        "statement": statement,
        "survive": outcome["keep"],
        "basis": outcome["reason"],
        "assessment": selected,
        "one_query_exclusion_level": cfg["alpha"],
        "current_history_dimensions": issued.record["dimensions"],
        "ranks": results["ranks"][name],
        "illustration": results["illustration"],
        "possible_graphs": [
            m.law.name for m in issued.menus[name] if m.label in outcome["keep"]
        ],
        "compatibility": working.get("span"),
        "exploratory_only": {
            "conditional_mass_N_C_H": prob,
            "withheld": working["withhold"],
            "reading_evidence": evidence if prob else None,
            "used_for_exclusion": False,
        },
    }


def run(
    stage: str,
    public: Path,
    root: Path,
    issued: str | None = None,
    outcomes: Path | None = None,
):
    """Issue without access to outcomes. Bind a single independent B on assessment."""
    if stage not in ("issue", "assess") or (
        issued is not None,
        outcomes is not None,
    ) != ((stage == "assess",) * 2):
        raise ValueError("Supply --issued and --outcomes together only for assessment")
    cfg = task.settings()
    raw = ids.sha(public)
    payload = storage.read(public, raw)
    problem = prepare(payload, cfg)
    with _lock(root):
        pin = _pin(root, raw, cfg)
        path = root / "forecasts.json"
        if stage == "assess":
            storage.read(path, issued)
        law = trial.issue(problem, cfg)
        frozen = {"plan": pin, "value": _deploy(problem, cfg, law)}
        if stage == "issue":
            ids.write(path, frozen)
            return {
                "issued": ids.sha(path),
                "graphs": len(frozen["value"]["graphs"]),
                "dimensions": law.record["dimensions"],
            }
        ids.read(path, content_hash(frozen))
        b_sha = ids.sha(outcomes)
        outcome = problem.outcome(storage.read(outcomes, b_sha))
        link = ids.write(root / "assessment-plan.json", {"bank": issued, "b": b_sha})[
            ids.DIGEST
        ]
        row = locks.stage(
            root,
            "assessment",
            link,
            lambda: _conclusion(
                law,
                payload["statement"],
                trial.evaluate(problem, law, outcome, cfg),
                cfg,
            ),
        )
        return {
            "result": ids.sha(root / "assessment.json"),
            "survive": row["survive"],
            "judgement": row["assessment"]["judgement"],
            "action": row["assessment"]["action"],
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["issue", "assess"])
    p.add_argument("--public", required=True, type=Path)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--issued", help="Raw SHA-256 printed by the issue stage")
    p.add_argument(
        "--outcomes", type=Path, help="Independent B file with observed y only"
    )
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
