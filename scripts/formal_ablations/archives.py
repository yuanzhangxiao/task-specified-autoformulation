"""Bundle a counterfactual decision without changing its construction or fallbacks."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from shutil import copyfile

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.formal_evaluation import identity as ids
from scripts.phase_c_run import portable
from scripts.protected_rehearsal import deliver, policy, predict, run

COUNT = ("slots", "attempts", "calls", "audits", "integrations", "derivative_replays")


def totals(rows: dict) -> dict:
    return {key: sum(x[key] for x in rows.values()) for key in COUNT}


def mathematical(rule: dict | None) -> dict | None:
    """Changes of solver identifiers alone do not change the fitted model."""
    if rule is None:
        return None
    terms = [
        {k: v for k, v in t.items() if k != "source"} for t in rule["model"]["terms"]
    ]
    model = rule["model"] | {"terms": terms}
    return {k: rule[k] for k in ("parts", "route", "target")} | {"model": model}


def effort(
    source: dict, rule: dict | None, slots: list, eligible: bool, reason: str
) -> dict:
    features = run.budget(slots)
    earlier = predict.rule(source["prefix"], "parent") if source["result"] else None
    original = source["result"]["rule"] if source["result"] else None
    return {
        **totals(features),
        "by_stage": features,
        "eligible": eligible,
        "reason": reason,
        "changed_vs_primary": mathematical(rule) != mathematical(original),
        "changed_vs_parent": mathematical(rule) != mathematical(earlier),
        "cost": list(policy.cost(rule)) if rule else [0] * 4,
        "primary_decision": source[ids.DIGEST],
        "slots_by_status": dict(
            Counter(s.get("status") or s.get("stop") or "unknown" for s in slots)
        ),
    }


def store(
    root: Path,
    dest: Path,
    pin: str,
    spec: dict,
    original: dict,
    rule: dict | None,
    graph: dict,
    report: dict | None,
    cost: dict,
    detail: dict,
) -> tuple[dict, dict]:
    """Keep the exact construction files and change only the selected numerical rule."""
    tag = spec["public"]
    out = dest / tag
    if (
        original["base"] != spec["original"]
        or original[ids.DIGEST] != spec["selection"]
    ):
        raise ValueError("Missing match to the registered parent")
    base = root / "run/connected" / tag / "base"
    with _lock(out):
        for path in portable._names(spec):
            target = out / "base" / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                copyfile(base / path, target)
            if ids.sha(target) != ids.sha(base / path):
                raise ValueError("Changed construction or fallback file")
        receipt = ids.write(
            out / "decision.json",
            {
                "plan": pin,
                "public": tag,
                "rule": rule,
                "graph": graph,
                "expected_training": None if report is None else report["events"],
                "account": cost,
                "details": detail,
            },
        )
        choice = {k: v for k, v in original.items() if k != ids.DIGEST}
        choice.update(revision=receipt[ids.DIGEST], primary=rule, graph=graph)
        sealed = ids.write(out / "selection.json", choice)
        return spec | {"selection": sealed[ids.DIGEST]}, cost | {
            "decision": receipt[ids.DIGEST],
            "details": detail,
        }


def finish(folder: Path, pin: str, arm: str, tasks: dict) -> dict:
    """Check archive digest and a complete per-presentation computation account."""
    roster = ids.write(
        folder / "manifest.json",
        {"plan": pin, "tasks": {k: v[0] for k, v in tasks.items()}},
    )
    archive = folder / "MODELS.zip"
    if not archive.exists():
        deliver.archive(folder, roster)
    costs = {k: v[1] for k, v in tasks.items()}
    return ids.write(
        folder / "effort.json",
        {
            "arm": arm,
            "plan": pin,
            "manifest": roster[ids.DIGEST],
            "archive": ids.sha(archive),
            "tasks": costs,
            "incremental_to": "parent",
            "totals": totals(costs),
        },
    )


def verify_account(folder: Path, arm: str) -> tuple[dict, dict]:
    """Require one decision and the solver ledger per selection."""
    effort_doc = sealed_read(folder / "effort.json")
    manifest = ids.read(folder / "manifest.json", effort_doc["manifest"])
    expected = effort_doc["totals"]
    if (
        effort_doc["arm"] != arm
        or manifest["plan"] != effort_doc["plan"]
        or effort_doc["archive"] != ids.sha(folder / "MODELS.zip")
        or effort_doc["tasks"].keys() != manifest["tasks"].keys()
        or any(expected[k] != v for k, v in totals(effort_doc["tasks"]).items())
    ):
        raise ValueError("Incomplete arm archive or solver account")
    for k, task in manifest["tasks"].items():
        stats = effort_doc["tasks"][k]
        if not (
            0 <= stats["attempts"] <= stats["slots"]
            and 0 <= stats["calls"] <= stats["attempts"] * 36
            and 0 <= stats["audits"] <= stats["slots"] * 3
        ):
            raise ValueError("Work exceeds declared budget")
        if arm != "extra" and stats["slots"] > 20:
            raise ValueError("Ordinary arm exhausted")
        if any(v != stats[n] for n, v in totals(stats["by_stage"]).items()):
            raise ValueError("Cost does not match stage totals")
        selection = ids.read(
            folder / task["public"] / "selection.json", task["selection"]
        )
        if (
            selection["revision"] != stats["decision"]
            or selection["base"] != task["original"]
        ):
            raise ValueError("Selection does not belong to the audited decision")
    return manifest, effort_doc
