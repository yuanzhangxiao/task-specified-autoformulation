"""Independent readout of sealed training decisions on whole omitted events."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import forecast_decision
from scripts.graph_release import locks, release, replay, score_panel

from . import design, policy, retrospective, study

ARMS = ("original", *design.ARMS, "selected")


def summarize(ledger: dict, fits: dict) -> dict:
    """A useful partial score cannot pass the complete-panel criterion."""
    counts = Counter(r["status"] for r in ledger.values())
    stats = forecast_decision.summarize(
        [ledger[k] for k in sorted(ledger)], fits["full"]["route"] != "abstain"
    )
    return {
        "events": ledger,
        "fits": fits,
        "stats": stats | {"failed": counts["failed"], "abstained": counts["abstained"]},
    }


def _score(row, ex, decision, arm):
    if ex["route"] == "abstain":
        return {
            "event": row["trajectory_id"],
            "route": "abstain",
            "status": "abstained",
            "reason": ex["reason"],
        }
    scales = ex["payload"]["choice"]["model"]["fit"]["scales"]
    return replay.score(row, ex["route"], scales, policy.deploy(ex, decision, arm))


def _load(path: Path, root: Path, base: Path | None, key: str, stamp: dict):
    folder = root / path.name / key
    decision = sealed_read(folder / "decision.json")
    ex = sealed_read(
        ((base / path.name / key) if base else (folder / "parent")) / "export.json"
    )
    if (
        decision["artifact_sha256"] != stamp["decisions"][path.name][key]
        or decision["parent"] != ex["artifact_sha256"]
        or decision["route"] != ex["route"]
    ):
        raise ValueError("Wrong decision or parent for this subset")
    return ex, decision


def score_case(path: Path, root: Path, base: Path | None, stamp: dict) -> dict:
    """Never form a contrast from two models or a training/forecast pair."""
    _, rows = release.packet(path)
    lookup = {r["trajectory_id"]: r for r in rows}
    ledgers = {k: {} for k in ARMS}
    fits = {k: {} for k in ARMS}
    checks = {k: {} for k in ARMS}
    for key, fold in sorted(stamp["cases"][path.name].items()):
        ex, decision = _load(path, root, base, key, stamp)
        cache = {}
        for arm in ARMS:
            chosen = policy.candidate(decision["experiment"], arm)
            label = chosen["id"] if chosen else "original"
            fits[arm][key] = {
                "route": ex["route"],
                "chosen": label,
                "decision": decision["artifact_sha256"],
            }
            if not fold["omit"]:
                continue
            if label not in cache:
                forecasts = {
                    event: _score(lookup[event], ex, decision, arm) | {"fold": key}
                    for event in fold["omit"]
                }
                issued = {
                    i: v for i, v in forecasts.items() if v["status"] == "forecast"
                }
                contrasts = {}
                if issued:
                    model = ex["payload"]["choice"]["model"]
                    contrasts = retrospective.check_omitted(
                        rows, issued, model["contract"], model["fit"]["scales"]
                    )
                cache[label] = (forecasts, contrasts)
            scored, check = cache[label]
            if set(scored) & set(ledgers[arm]):
                raise ValueError("Event scored twice")
            ledgers[arm].update(scored)
            if check:
                checks[arm][key] = check
    if any(ledger.keys() != lookup.keys() for ledger in ledgers.values()):
        raise ValueError("Incomplete set of omitted events")
    return {
        arm: summarize(ledgers[arm], fits[arm]) | {"checks": checks[arm]}
        for arm in ARMS
    }


def changed(original: dict, other: dict) -> dict:
    """Report losses for all edited folds, including any rollout failures."""
    pairs = []
    for n, case in other.items():
        for event, item in case["events"].items():
            if case["fits"][item["fold"]]["chosen"] == "original":
                continue
            old = original[n]["events"][event]
            pairs.append(
                {
                    "name": n,
                    "event": event,
                    "fold": item["fold"],
                    "before": old["nmse"],
                    "after": item.get("nmse"),
                }
            )
    completed = [r for r in pairs if r["before"] is not None and r["after"] is not None]
    return {
        "count": len(pairs),
        "failed": len(pairs) - len(completed),
        "before": fmean(r["before"] for r in completed) if completed else None,
        "after": fmean(r["after"] for r in completed) if completed else None,
        "improved": sum(r["after"] < r["before"] for r in completed),
        "pairs": pairs,
    }


def run(
    out: Path,
    root: Path,
    paths: list[Path],
    base: Path | None = None,
    prior: Path | None = None,
):
    """Open new omitted scores only after all training decisions have been sealed."""
    stamp = study.verified(root, paths)
    folder = Path(__file__).parent
    code = {
        "fit": policy.implementation(),
        "score": score_panel._code(),
        "entry": {
            k: content_hash((folder / (k + ".py")).read_text())
            for k in ("study", "score", "retrospective")
        },
    }
    with _lock(out):
        pin = locks.pin(out, {"study": stamp["artifact_sha256"]}, code)
        reports = {a: {} for a in ARMS}
        for i, path in enumerate(sorted(paths), 1):
            row = locks.stage(
                out,
                "scores-" + path.name,
                pin,
                lambda path=path: score_case(path, root, base, stamp),
            )
            for arm in ARMS:
                reports[arm][path.name] = row[arm]
            print(f"{i}/{len(paths)} {path.name}", flush=True)
        if study.verified(root, paths) != stamp:
            raise ValueError("Training manifest changed")
        if prior:
            old = sealed_read(prior / "summary.json")
            for name, item in reports["original"].items():
                if (
                    old["cases"][name]["events"] != item["events"]
                    or old["cases"][name]["stats"] != item["stats"]
                ):
                    raise ValueError(f"Baseline scores changed on {name}")
        scores = {}
        for arm, records in reports.items():
            scores[arm] = {
                "total": score_panel.total(records),
                "features": retrospective.counts(
                    [r for case in records.values() for r in case["checks"].values()]
                ),
                "changed": changed(reports["original"], records),
            }
        return sealed_write(
            out / "summary.json",
            {
                "plan": pin,
                "decisions": stamp["artifact_sha256"],
                "results": scores,
                "training_only": True,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--parents", type=Path)
    parser.add_argument(
        "--compare",
        type=Path,
        help="Optionally verify exact equality of all original omission scores.",
    )
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    value = run(args.out, args.root, args.paths, args.parents, args.compare)
    print(value["artifact_sha256"], value["results"]["selected"]["total"])
