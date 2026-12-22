"""Reconcile sealed receipts from the public constructor through the paired controls."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.coupled_revision import records

from . import (
    ablation,
    alignment,
    audit,
    blind,
    comparison,
    continuation,
    detached,
    effects,
    frontier,
    interaction,
    joint,
    joint_names,
    outcomes,
    referrals,
    run,
    tally,
)


def names_review(rows):
    some = [r for r in rows.values() if r["applicable"]]
    keys = ("grid", "focus", "outcome", "chosen", "slots")
    return {
        "variants": len(rows),
        "assessed": len(some),
        "matches": {key: sum(r[key] for r in some) for key in keys},
        "joint": sum(all(r[k] for k in keys) for r in some),
        "slots": sum(r["slots_tested"] for r in some),
        "different": {
            k: r
            for k, r in rows.items()
            if not r["applicable"] or not all(r[t] for t in keys)
        },
    }


def _earlier(root, refs):
    folder = root / "construction"
    saved = sealed_read(folder / "portable/manifest.json")
    earlier = sealed_read(folder / "delivery/results.json")
    source = sealed_read(root / "source/plan.json")
    if (
        saved["artifact_sha256"] != source["config"]["archive"]
        or earlier["artifact_sha256"] != saved["results"]
        or not earlier["training_only"]
        or not saved["training_only"]
        or earlier["tasks"].keys() != refs.keys()
        or saved["tasks"].keys() != refs.keys()
    ):
        raise ValueError("Earlier public forecast does not match revision inputs")
    checks, decisions = {}, {}
    for name, ref in refs.items():
        item = saved["tasks"][name]
        if ref["public"] != item["public"] or ref["count"] != item["forecasts"]:
            raise ValueError("Incorrect public input or event count")
        delivery = folder / "delivery" / ref["public"]
        before = sealed_read(delivery / "recommendation.json")
        snapshot = sealed_read(root / "source" / ref["public"] / "snapshot.json")
        if (
            before["artifact_sha256"] != item["decision"]
            or before["public"] != item["public"]
            or snapshot["artifact_sha256"] != ref["snapshot"]
        ):
            raise ValueError("Incorrect upstream decision or snapshot")
        parent = snapshot["value"]["parent"]
        decisions[name] = {
            "engine": before["choices"]["initial"]["engine"],
            "method": parent["method"],
            "domains": parent.get("domains", {}),
        }
        folder_ = delivery / "expansion"
        if not (folder_ / "decision.json").is_file():
            continue
        value = sealed_read(folder_ / "decision.json")
        for arm, v in value["alternatives"].items():
            if "budget" not in v:
                continue
            tag = folder_ / "search/full" / arm / "choice.json"
            if not tag.is_file():
                continue
            result = sealed_read(tag)
            records.same(
                v["budget"], result["choice"]["counts"], "Prior solver costs changed"
            )
            checks.setdefault(name, {})[arm] = v["budget"]
    return {
        "tasks": earlier["summary"],
        "results": earlier["artifact_sha256"],
        "public_parent_models": saved["artifact_sha256"],
        "family_search": checks,
        "origins": decisions,
    }


def timing(folder: Path, refs: dict):
    """Account for interrupted duplicate work separately from cached calls."""
    import json
    from collections import defaultdict

    times = defaultdict(float)
    seen = set()
    duplicates = 0
    for ref in refs.values():
        tag = ref["public"]
        p = folder / "runs" / tag / "timing.jsonl"
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            rec = json.loads(line)
            uid = (tag, rec["key"], rec["part"])
            if uid in seen:
                duplicates += 1
            seen.add(uid)
            times[tag] += rec["cpu"]
    return {
        "cpu_seconds": sum(times.values()),
        "records": len(seen),
        "repeated": duplicates,
        "timed": len(times),
    }


def _bind(root: Path, table: dict, refs: dict, decisions: dict):
    """Recover training-grid effort from decisions rather than extrapolating cost."""
    alternatives = {}
    for name, c in table.items():
        v = run.load(root, refs[name], decisions, name)
        if c["status"] != v["status"] or c["effort"] != v["effort"]:
            raise ValueError("Study and verification refer to different searches")
        c["probe_count"] = len(v.get("grid", {}).get("probes", []))
        folder = root / "revision/runs" / refs[name]["public"]
        alternatives[name] = (
            frontier.inspect(frontier.recover(folder, v))
            if v["status"] == "assessed"
            else None
        )
    return frontier.summarize(alternatives)


def collect(root: Path):
    refs, decisions = run.roster(root)
    verified, table = audit.read(root)
    if verified["public"] != {k: q["public"] for k, q in refs.items()}:
        raise ValueError("Audit and decisions have different input identities")
    tradeoff = _bind(root, table, refs, decisions)
    summary = tally.summarize(table)
    rename = blind.read(root)
    isolated = detached.read(root)
    contrast = effects.read(root, verified)
    controls = ablation.read(root, refs, decisions)
    if (
        isolated["events"] != summary["events"]
        or isolated["models"] != summary["variants"]
    ):
        raise ValueError("Missing detached prediction")
    extra = {
        "simplification": tradeoff,
        "response_changes": outcomes.transitions(table),
        "referrals": referrals.summarize(table),
        "controls": comparison.paired(table, controls),
        "earlier": _earlier(root, refs),
        "renamed": names_review(rename["tasks"]),
        "detached": isolated,
        "sources": {
            "decisions": decisions["artifact_sha256"],
            "verification": verified["artifact_sha256"],
            "rename": rename["artifact_sha256"],
            **{
                k: sealed_read(root / k / "manifest.json")["artifact_sha256"]
                for k in ("models", "issued", "effects", "comparison")
            },
        },
        "timing": {
            k: timing(root / k, refs) for k in ("revision", "comparison", "blinded")
        },
        "reading": dict(Counter(r["final_graph"]["reading"] for r in table.values())),
        "scientific": dict(
            Counter(r["final_graph"]["scientific_conclusion"] for r in table.values())
        ),
    }
    extra["equivalent_inputs"] = outcomes.presentations(
        table, extra["earlier"]["origins"]
    )
    aligned = {}
    if (root / "alignment").exists():
        aligned = alignment.read(root, refs, decisions)
        extra["alignment"] = outcomes.paired(table, aligned)
        extra["timing"]["alignment"] = timing(root / "alignment", refs)
        extra["sources"]["alignment"] = sealed_read(root / "alignment/manifest.json")[
            "artifact_sha256"
        ]
    alternatives = None
    if (root / continuation.FOLDER).exists():
        alternatives = continuation.read(root, refs, decisions, tradeoff)
        extra["continuation"] = outcomes.continued(table, alternatives)
        extra["timing"]["continuation"] = timing(root / continuation.FOLDER, refs)
        extra["sources"]["continuation"] = sealed_read(
            root / continuation.FOLDER / "manifest.json"
        )["artifact_sha256"]
    combined = None
    if (root / joint.FOLDER).exists():
        if alternatives is None or not aligned:
            raise ValueError("The joint comparison requires both individual controls")
        arms = joint.read(root, refs, decisions)
        extra["joint"] = interaction.compare(table, alternatives, aligned, arms)
        extra["timing"]["joint"] = timing(root / joint.FOLDER, refs)
        extra["sources"]["joint"] = sealed_read(root / joint.FOLDER / "manifest.json")[
            "artifact_sha256"
        ]
        combined = {k: v for k, v in arms.items() if v}
        if (root / joint_names.FOLDER).exists():
            repeated = joint_names.read(root, refs, extra["sources"])
            extra["joint_names"] = names_review(repeated["tasks"])
            extra["sources"]["joint_names"] = repeated["artifact_sha256"]
    return table, summary | extra, contrast, controls, aligned, alternatives, combined
