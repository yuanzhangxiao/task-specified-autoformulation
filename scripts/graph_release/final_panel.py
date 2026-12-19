"""Replay locked training complements through the final guard. No new selection."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from shutil import copytree

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import forecast_decision

from . import frozen, locks, panel, release, replay, score_panel


def _code():
    return {
        "workflow": frozen.implementation(),
        "audit": score_panel._code(),
        "driver": locks.revision("final_panel"),
    }


def _fit(job):
    root, source, path, fold, spec, expected = job
    text, rows = panel.data(path)
    train = [r for r in rows if r["trajectory_id"] not in spec["omit"]]
    engine = release.route(text, train)
    if engine != expected["engine"] or content_hash([text, train]) != spec["public"]:
        raise ValueError("Mismatch of training complement or reviewed engine")
    # Copy only the exact numerical fit checkpoints, never a prior forecast,
    # case-level summary, scoring event or model-selection decision.
    cache = root / "base" / "first" / engine / "fit"
    if not cache.exists():
        copytree(source / "fit", cache)
    if sealed_read(cache / "choice.json")["artifact_sha256"] != expected["fit_receipt"]:
        raise ValueError("Wrong fitting checkpoint")
    exp = frozen.fit(root, text, train)
    replayed = sealed_read(cache.parent / "export.json")
    if replayed["fit_receipt"] != expected["fit_receipt"] or any(
        replayed[k] != expected[k] for k in ("model", "route", "engine", "public")
    ):
        raise ArithmeticError("Changed baseline on replay")
    return (path.name, fold, exp["artifact_sha256"])


def _score(rows, case, folds):
    ledger = {}
    fits = {}
    for fold, spec in case["folds"].items():
        decision = folds[fold]
        fits[fold] = {
            k: decision[k]
            for k in ("engine", "route", "reason", "action", "base", "artifact_sha256")
        }
        if not spec["omit"]:
            continue
        for row in rows:
            name = row["trajectory_id"]
            if name not in spec["omit"]:
                continue
            if name in ledger:
                raise ValueError("Event scored twice")
            if decision["route"] == "abstain":
                item = {
                    "event": name,
                    "route": "abstain",
                    "status": "abstained",
                    "reason": decision["reason"],
                }
            else:
                scales = decision["payload"]["choice"]["model"]["fit"]["scales"]
                item = replay.score(
                    row, decision["route"], scales, partial(frozen.predict, decision)
                )
            ledger[name] = item | {"fold": fold}
    if set(ledger) != {r["trajectory_id"] for r in rows}:
        raise ValueError("Incomplete event roster")
    counters = Counter(e["status"] for e in ledger.values())
    stats = forecast_decision.summarize(
        [ledger[k] for k in sorted(ledger)], folds["full"]["route"] != "abstain"
    )
    return {
        "events": ledger,
        "fits": fits,
        "stats": stats
        | {"failed": counters["failed"], "abstained": counters["abstained"]},
    }


def run(root: Path, source: Path, signed: Path, paths: list[Path], workers: int = 1):
    code = _code()
    with _lock(root):
        plan, initial = score_panel._verify_protected(source, paths)
        previous, choices = score_panel._signed(signed, plan)
        pin = locks.pin(
            root,
            {
                "source": initial["artifact_sha256"],
                "signed": previous["artifact_sha256"],
            },
            code,
        )
        jobs = []
        cases = plan["config"]
        for path in paths:
            case = cases[path.name]
            records = score_panel.decisions(path, case, source, choices)
            for fold, expected in records.items():
                rel = Path(path.name) / fold
                prefix = signed if expected["engine"] == "signed" else source
                metadata = {
                    k: expected[k]
                    for k in ("engine", "fit_receipt", "public", "route", "model")
                }
                jobs.append(
                    (
                        root / rel,
                        prefix / rel,
                        path,
                        fold,
                        case["folds"][fold],
                        metadata,
                    )
                )
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records = {}
            for name, fold, digest in pool.map(_fit, jobs):
                records[f"{name}/{fold}"] = digest
                if len(records) % 10 == 0:
                    print("Checked", len(records), "fits", flush=True)
        if code != _code() or panel.manifest(paths) != cases:
            raise ValueError("Modified study inputs")
        done = sealed_write(root / "locked.json", {"plan": pin, "decisions": records})
        scores = {}
        for path in paths:
            c = cases[path.name]
            folds = {
                k: sealed_read(root / path.name / k / "export.json") for k in c["folds"]
            }
            if any(
                e["artifact_sha256"] != records[f"{path.name}/{k}"]
                for k, e in folds.items()
            ):
                raise ValueError("Changed decisions before scoring")
            _, rows = panel.data(path)
            scores[path.name] = _score(rows, c, folds)
        if code != _code() or panel.manifest(paths) != cases:
            raise ValueError("Modified scorer")
        return sealed_write(
            root / "summary.json",
            {
                "lock": done["artifact_sha256"],
                "training_only": True,
                "cases": scores,
                "total": score_panel.total(scores),
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ("root", "protected", "signed"):
        cli.add_argument("--" + opt, type=Path, required=True)
    cli.add_argument("paths", type=Path, nargs="+")
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(
        run(args.root, args.protected, args.signed, args.paths, args.workers)["total"]
    )
