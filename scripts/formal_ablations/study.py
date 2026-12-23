"""Compare complete, immutable training and validation cohorts. No model selection."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import audit, design, evaluate, paired, reconstruction, workload

KEY = ids.DIGEST
ROOT = design.OUTPUT / "analysis"


def _summarize(rows: dict, models: dict, method: dict, score: dict, arm: str) -> dict:
    variants = {}
    for name, result in rows.items():
        x = models[arm][name]
        if (
            method["tasks"][name]["routes"][0]["model"] != x["model"]
            or result["fallbacks"]
            or result["summary"]["failed"]
            or any(event["model"] != x["model"] for event in result["events"])
        ):
            raise ValueError("A different numerical recommendation was issued")
        metrics = paired.milestones(result)
        variants[name] = {
            "panel": result["panel"],
            "paths": result["paths"],
            "specification": result["scientific_conclusion"],
            "summary": result["summary"],
            "per_target": result["per_target"],
            "scales": result["scales"],
            "matches": {k: [sum(v.values()), len(v)] for k, v in metrics.items()},
            "events": [
                {
                    "id": event["event"],
                    "nmse": event["nmse"],
                    "rmse": event["rmse"],
                    "loss": event["per_target"],
                }
                for event in result["events"]
            ],
        }
    totals = {
        name: [sum(v["matches"][name][i] for v in variants.values()) for i in range(2)]
        for name in next(iter(variants.values()))["matches"]
    }
    for own, key in (
        ("feature", "complete"),
        ("individual", "individual"),
        ("contrast", "contrasts"),
        ("order", "reversals"),
        ("rare", "rare"),
    ):
        if totals[own] != score["diagnostics"][key]:
            raise ValueError("Feature tally does not match the official scorer")
    return {
        "tasks": variants,
        "matches": totals,
        "overall": {
            k: score[k]
            for k in (
                "mean",
                "panel_mean",
                "panel_means",
                "event_summary",
                "variants",
                "panels",
                "fallbacks",
                "paths",
                "specifications",
                "diagnostics",
            )
        },
    }


def _compare(split: str, certs: tuple, models: dict, ledger: dict) -> dict:
    scores = {}
    arms = {}
    for arm in evaluate.policies():
        method, _, _, summary, reports, _ = audit.load(arm, split, certs)
        arms[arm] = _summarize(reports, models, method, summary, arm)
        scores[arm] = reports
    pairs = {}
    for left, right, scope in paired.CONTRASTS:
        tag = f"{left}__{right}"
        check = paired.contrast(
            scores[left],
            scores[right],
            paired.opportunities(scope, ledger),
            proposal=scope in design.controls()["source_controls"],
        )
        for name, task in check["tasks"].items():
            task["different_fit"] = (
                models[left][name]["formula"] != models[right][name]["formula"]
            )
            task["different_forecast"] = any(
                a["predicted"] != b["predicted"]
                for a, b in zip(
                    scores[left][name]["events"],
                    scores[right][name]["events"],
                    strict=True,
                )
            )
            if task["different_forecast"] and not task["different_fit"]:
                raise ValueError("Same fit supplied different forecasts")
        pairs[tag] = {"left": left, "right": right, "scope": scope, **check}
    return {"arms": arms, "pairs": pairs}


def _grouped(samples: list[dict]) -> dict:
    """Proposal opportunities, including calls that never yield mathematical text."""
    result = {
        "sites": len(samples),
        "valid": sum(r["status"] == "valid" for r in samples),
        "active": sum(r["active"] > 0 for r in samples),
        "novel": sum(r["novel"] > 0 for r in samples),
        "suggestions": dict(
            Counter(q["status"] for r in samples for q in r["diagnostics"])
        ),
    }
    for arm in ("bank", "20b", "combined"):
        attempts = [list(x["choices"][arm]["fits"].values()) for x in samples]
        novel = [
            [q for q in trial if q["term"] and q["term"]["source"] == "20b"]
            for trial in attempts
        ]
        own = [x for trial in novel for x in trial]
        result[arm] = {
            "offers": sum(q["term"] is not None for trial in attempts for q in trial),
            "new_offers": len(own),
            "sites_with_new": sum(bool(n) for n in novel),
            "new_fitted": sum(q["calls"] > 0 for q in own),
            "new_admitted": sum(bool(q["admitted"]) for q in own),
            "new_selected": sum(q["retained"] for q in own),
            "new_selected_sites": sum(any(q["retained"] for q in n) for n in novel),
            "selected_sites": sum(any(q["retained"] for q in t) for t in attempts),
            "calls": sum(q["calls"] for trial in attempts for q in trial),
        }
    return result


def sources(source: dict) -> dict:
    records = list(source["physical"].values())
    sites = list(source["sites"].values())
    receipt = {
        "requests": len(records),
        "valid": sum(r["status"] == "valid" for r in records),
        "finish": dict(Counter(r["finish"] or "unknown" for r in records)),
        "usage_unknown": sum(r["tokens"] is None for r in records),
        **{
            k: sum(r[k] or 0 for r in records)
            for k in ("tokens", "generated", "prompt", "seconds")
        },
    }
    rounds = {}
    for label, runs in (
        ("all", sites),
        ("first", [r for r in sites if r["round"] == 1]),
        ("last", [r for r in sites if r["round"] == 2]),
    ):
        rounds[label] = {
            "all": _grouped(runs),
            "requested": _grouped([r for r in runs if r["requested"]]),
        }
    return {"usage": receipt, "rounds": rounds, **source}


def _check_shared(ledgers: dict, models: dict, primary: str, reference: str) -> None:
    for arm, tasks in ledgers.items():
        for name, task in tasks.items():
            key = models[arm][name]["formula"]
            for column, base in (
                ("changed_vs_primary", primary),
                ("changed_vs_parent", reference),
            ):
                if (key != models[base][name]["formula"]) != task[column]:
                    raise ValueError(
                        f"Different definition of an edited equation in {arm}"
                    )
            if (
                arm == "extra"
                and not task["eligible"]
                and key != models[primary][name]["formula"]
            ):
                raise ValueError("Attempt to change an ineligible extra-pass model")


def build(scored: str, arithmetic: str, equations: str) -> dict:
    """Only runs after the twelve predictions and all independent checks are sealed."""
    certs = audit.certificates(scored)
    training, issued, _ = certs
    folder = design.OUTPUT / "qa/arithmetic"
    proof = ids.read(folder / "verified.json", arithmetic)
    if (
        proof["scored"] != scored
        or proof["implementation"] != design.sources("audit")
        or proof["arms"].keys() != training["arms"].keys()
        or set(paired.ARMS) != training["arms"].keys()
    ):
        raise ValueError("Incomplete or obsolete verification")
    checks = {}
    for arm, digest in proof["arms"].items():
        x = ids.read(folder / arm / "verified.json", digest)
        if x["condition"] != arm or x["scored"] != scored:
            raise ValueError("Different audited condition")
        checks[arm] = x["splits"]
    verification, _ = reconstruction.read(equations, training[KEY], issued[KEY])
    models = verification["assignments"]
    ledgers = workload.ledgers(training)
    _check_shared(ledgers, models, "frozen", "parent")
    totals, per_model = workload.effort(ledgers)
    primary = design.method()
    cuts = workload.savings(training["controls"]["prefit"], primary["manifest"])
    calls = sources(
        workload.operations(
            training["controls"]["operation_sources"], ledgers, primary["manifest"]
        )
    )
    overview = {
        "training": training[KEY],
        "issued": issued[KEY],
        "scored": scored,
        "equations": equations,
        "arithmetic": arithmetic,
        "checks": checks,
        "conditions": paired.ARMS,
        "threshold": paired.RULE,
        "models": models,
        "max_alternate_gap": verification["max_gap"],
        "effort": totals,
        "work": per_model,
        "construction": cuts,
        "expansions": calls,
        "sources": design.sources(
            "audit", "reconstruction", "workload", "paired", "study"
        ),
    }
    cases = {
        split: _compare(split, certs, models, ledgers) for split in ("train", "val")
    }
    return overview | cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("scored", "arithmetic", "equations"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    outcome = build(args.scored, args.arithmetic, args.equations)
    result = ids.write(args.out / "verified.json", outcome)
    print(result[KEY])


if __name__ == "__main__":
    main()
