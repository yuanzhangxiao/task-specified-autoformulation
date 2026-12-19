"""After the full breadth lock, score retained parents on omitted training events.

No rescues, second choices or score-driven substitutions. The original protected
procedure has a separate ledger and is never included in the width budget.
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import integrated_forecast as forecast
from autoformalism.staged_topology import content_hash
from scripts import breadth_panel as experiment
from scripts import score_matched_revisions as audit

search = experiment.search
WIDTHS = tuple(map(str, search.SIZES))
ARMS = ("protected", *WIDTHS)


def _account(arm: dict, width: str, pool: list) -> None:
    """Check staged membership, complete billing and independent control cost."""
    budget = experiment.POLICY["budget"]
    rows = pool[: int(width)]
    stages = arm["stages"]
    entries = search._entries(
        {"pool": rows, "previous": [r["exact"] for r in rows[:2]]}
    )
    active = set(entries)
    spent = reserved = repairs = 0
    if (
        arm["roster"] != [r["exact"] for r in rows]
        or arm["evaluated"]
        != {
            k: {f: v for f, v in item.items() if f != "spec"}
            for k, item in entries.items()
        }
        or int(width) != arm["width"]
        or arm["ceiling"] != budget
        or [r["stage"] for r in stages] != ["first", "second", "deep"]
    ):
        raise ValueError("Wrong width or ledger")
    middle, final = (min(len(active), n) for n in search.SIZES[int(width)])
    caps = search._caps(budget, len(active), middle, final)
    for i, (step, cap) in enumerate(zip(stages, caps, strict=True)):
        scores = step["records"]
        if (
            scores.keys() != active
            or cap != step["cap_each"]
            or any(not 0 <= s["calls"] <= cap for s in scores.values())
            or not set(step["survivors"]) <= active
        ):
            raise ValueError("Inconsistent stage receipts")
        if i < 2 and (
            step["survivors"]
            != search._survivors(entries, scores, (middle, final)[i], keep_old=i == 0)
            or any(r["start"] != i or r["cap"] != cap for r in scores.values())
        ):
            raise ValueError("Wrong stage survivors or probe conditions")
        reserved += cap * len(scores)
        spent += sum(s["calls"] for s in scores.values())
        repairs += sum(s["calls"] for k, s in scores.items() if entries[k]["repair"])
        active = set(step["survivors"])
    records = stages[-1]["records"]
    if (
        not spent == arm["calls"] <= reserved == arm["reserved"] <= budget
        or repairs != arm["repair_calls_included"]
        or search._best(records) != arm["winner"]
        or active != {k for k, s in records.items() if s["eligible"]}
        or sum(s["retry_calls"] for s in records.values())
        != arm["retry_calls_included"]
        or sum(s["sensitivity_calls"] for s in records.values())
        != arm["sensitivity_calls_separate"]
    ):
        raise ValueError("Unverified winner or budget")
    if "exhaustive" in arm:
        control = arm["exhaustive"]
        extra = control["extra"]
        if (
            records.keys() & extra.keys()
            or (records | extra).keys() != stages[0]["records"].keys()
            or sum(v["calls"] for v in extra.values()) != control["extra_calls"]
            or search._best(records | extra) != control["winner"]
            or control["winner_retained"]
            != (control["winner"] in records if control["winner"] else None)
        ):
            raise ValueError("Control overlaps or misreports screened fits")


def terminal(here: Path, arm: dict, winner: str) -> tuple[dict, dict]:
    """Authenticate an individual finalist, including a declined recovery."""
    stage = arm["stages"][-1]
    row = stage["records"][winner]
    directory = here / "receipts" / f"{winner}-deep-{stage['cap_each']}"
    first = sealed_read(directory / "fits/model.json")["result"]
    retry = sealed_read(directory / "recovery/model.json")["result"]
    fit = retry["result"] if retry["status"] == "recovered" else first
    if (
        retry["parent_sha256"] != content_hash(first)
        or row["fit_sha256"] != content_hash(fit)
        or not fit.get("guarded")
        or row["calls"] != first["search_calls"] + retry["search_calls"]
        or row["retry_calls"] != retry["search_calls"]
    ):
        raise ValueError("Changed or unverified winning parent or finalist")
    return first, fit


def _export(here: Path, packet: dict, arm: dict) -> dict | None:
    """Verify the old terminal, including recovery, before opening any omitted rows."""
    if not (winner := arm["winner"]):
        return None
    first, fit = terminal(here, arm, winner)
    entry = search._entries(packet)[winner]
    row = arm["stages"][-1]["records"][winner]
    spec, c, train = entry["spec"], packet["contract"], packet["train"]
    if (
        fit["nmse"] != arm["training_nmse"]
        or fit["per_target"] != arm["per_target"]
        or forecast.admit(c, train, spec, fit)
        or search.engine.joint_construction.check(packet["responses"], spec, train, fit)
        or row["checks"]["violations"]
        or row["checks"] != search.gates._checks(packet, spec, fit, first)
    ):
        raise ValueError("Changed or unverified winning parent")
    model = {
        "id": winner,
        "status": "selected",
        "guarded": True,
        "spec": spec,
        "contract": c,
        "fit": fit["fit"],
        "layout": {
            k: sorted(v) for k, v in forecast.inputs(train[0]).items() if k != "time"
        },
    }
    return model | {"artifact_sha256": content_hash(model)}


def _verify(source: Path, root: Path) -> tuple[dict, dict]:
    """Authenticate all original choices and finalists before observing outcomes."""
    lock = sealed_read(root / "locked.json")
    plan = sealed_read(root / "plan.json")
    prior = experiment.cohort(source)
    if (
        lock["plan"] != plan["artifact_sha256"]
        or plan["source"] != prior
        or plan["code"] != experiment.identity()
        or plan["policy"] != experiment.POLICY
        or lock["choices"].keys() != prior["choices"].keys()
    ):
        raise ValueError("Unverified or incomplete panel")
    records = {}
    for label, digest in lock["choices"].items():
        here = root / label
        result = sealed_read(here / "summary.json")
        _, _, data = experiment.subset(source, label, prior)
        key = content_hash([lock["plan"], label, data])
        saved = sealed_read(here / "pool.json")
        p = saved["result"]
        if (
            result["artifact_sha256"] != digest
            or result["plan"] != lock["plan"]
            or result["label"] != label
            or saved["upstream"] != key
            or result["packet"] != content_hash([key, p])
            or set(result["arms"]) != set(WIDTHS)
        ):
            raise ValueError("Changed comparison record")
        experiment.check_pool(p, data, result["archived"])
        old = sealed_read(source / label / "choice.json")
        if old["artifact_sha256"] != prior["choices"][label]:
            raise ValueError("Changed comparator")
        models = {"protected": old["model"]}
        for width, arm in result["arms"].items():
            _account(arm, width, p["pool"])
            models[width] = _export(here, p, arm)
        records[label] = (models, old["route"], data)
    return lock, records


def _task(
    out: Path, pin: str, name: str, case: dict, records: dict, limit: float
) -> tuple[dict, dict]:
    """Keep all events in the denominator even when the training procedure abstains."""
    _, events, full = search.engine._input(name, [])
    if full != case["data"]:
        raise ValueError("Changed training release")
    public = search.engine.intake.public.PUBLIC / full["release"]
    folds = {k: {} for k in ARMS}
    ledgers = {k: {} for k in ARMS}
    for fold, omit in case["splits"].items():
        label = f"{name}/{fold}"
        models, old_route, data = records[label]
        train = [e for e in events if e["trajectory_id"] not in omit]
        hold = [e for e in events if e["trajectory_id"] in omit]
        if content_hash(train) != data["fold_sha256"] or omit != data["omitted"]:
            raise ValueError("Wrong complement")
        for k, model in models.items():
            route = (
                old_route if k == "protected" else ("original" if model else "abstain")
            )
            d = {"route": route, "omitted": omit, "arms": {k: {"model": model}}}
            result = search.storage.checkpoint(
                out / label,
                k,
                content_hash([pin, label, d]),
                partial(audit._evaluate, public, train, hold, d, k),
            )
            if sorted(r["event"] for r in result["rows"]) != omit:
                raise ValueError("Missing or duplicate outcome")
            ledgers[k].update({r["event"]: r for r in result["rows"]})
            folds[k][fold] = {
                "id": (model or {}).get("id"),
                "route": route,
                "review": (result["review"] or {}).get("status"),
                "evaluation": content_hash(result),
            }
    summaries = {}
    for k, ledger in ledgers.items():
        rows = list(ledger.values())
        decision = audit.forecast_decision.summarize(
            rows, folds[k]["full"]["route"] != "abstain", limit=limit
        )
        summaries[k] = {
            "decision": decision,
            "folds": folds[k],
            "passed_with_review": decision["passed"]
            and all(f["review"] == "verified" for f in folds[k].values()),
            "abstained": sum(r["status"] == "abstained" for r in rows),
            "failed": sum(r["status"] == "failed" for r in rows),
            "excursion_misses": sum(bool(r.get("misses")) for r in rows),
            "issued_landmarks": audit._landmarks(rows),
        }
    return {"arms": summaries, "paired": _pairs(ledgers)}, ledgers


def _pairs(ledgers: dict) -> dict:
    """A comparison requires common events. Targets never pool across tasks."""
    paired = {}
    for ref in ("protected", "2"):
        for k in WIDTHS:
            if k == ref:
                continue
            a, b = ledgers[ref], ledgers[k]
            record = audit._paired(a, b)
            ids = list(record["by_event"])
            if ids:
                record["per_target_delta_nmse"] = {
                    y: fmean(b[i]["per_target"][y] - a[i]["per_target"][y] for i in ids)
                    for y in a[ids[0]]["per_target"]
                }
            paired[f"{k}_minus_{ref}"] = record
    return paired


def _totals(cases: dict, events: dict) -> dict:
    totals = {}
    for k, rows in events.items():
        scores = [r["nmse"] for r in rows.values() if r["status"] == "forecast"]
        panels = [c["arms"][k] for c in cases.values()]
        totals[k] = {
            "expected": len(rows),
            "issued": len(scores),
            "conditional_nmse": fmean(scores) if scores else None,
            "review": dict(
                Counter(
                    f["review"]
                    for p in panels
                    for f in p["folds"].values()
                    if f["review"]
                )
            ),
            "abstained": sum(p["abstained"] for p in panels),
            "failed": sum(p["failed"] for p in panels),
            "panels_passed": sum(p["passed_with_review"] for p in panels),
            "misses": sum(p["excursion_misses"] for p in panels),
        }
    return totals


def run(source: Path, root: Path, out: Path) -> dict:
    """Resume immutable forecasts by fold. Do not score a partial roster."""
    if any(
        out.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(out.resolve())
        for p in [source, root]
    ):
        raise ValueError("Keep evaluation separate")
    lock, records = _verify(source, root)
    plan = sealed_read(source / "plan.json")
    code = {
        p.name: content_hash(p.read_text())
        for p in map(
            Path,
            (
                __file__,
                audit.__file__,
                audit.forecast_decision.__file__,
                audit.joint_forecast_score.__file__,
                audit.review.__file__,
                audit.review.prior.__file__,
            ),
        )
    }
    with _lock(out):
        binding = sealed_write(
            out / "plan.json",
            {"lock": lock["artifact_sha256"], "code": code, "training_only": True},
        )
        cases = {}
        rows = {k: {} for k in ARMS}
        for task, case in plan["construction"]["cases"].items():
            cases[task], ledger = _task(
                out,
                binding["artifact_sha256"],
                task,
                case,
                records,
                plan["policy"]["limit"],
            )
            for k in ARMS:
                rows[k].update({f"{task}/{event}": r for event, r in ledger[k].items()})
        return sealed_write(
            out / "summary.json",
            {
                "evaluation": binding["artifact_sha256"],
                "cases": cases,
                "totals": _totals(cases, rows),
                "promotion": False,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "root", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    print(run(args.source, args.root, args.out)["totals"])
