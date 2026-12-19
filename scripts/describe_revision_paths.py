"""Explain sealed revisions using the fitted equation graph and archived metrics.

Only for interpretation after all policies and scores are final. Reachability
permits an effect but neither establishes nor quantifies an individual cause.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import equation_scopes
from autoformalism.staged_topology import content_hash
from scripts import load_feedback_fit, score_matched_revisions


def graph(model: dict) -> dict:
    """Index every fitted coefficient, independent of which coordinates were free."""
    fit = model["fit"]
    scopes = equation_scopes.describe(model["spec"], fit, sorted(fit["parameters"]))
    if scopes["status"] != "ready":
        raise ValueError("Cannot trace an inconsistent export")
    sources = fit["effective_sources"]
    nodes = {s for names in sources.values() for s in names}
    paths = equation_scopes._paths({node: [] for node in nodes} | sources)
    for target, row in scopes["equations"].items():
        row["upstream"] = {
            source: routes[target]
            for source, routes in paths.items()
            if source != target and target in routes
        }
    return {
        "equations": scopes["equations"],
        "shared": scopes["shared"],
        "initializer_keys": scopes["initial"],
    }


def changes(before: dict, after: dict) -> dict:
    """Describe structural and numerical changes separately for each output."""
    old, new = [model["spec"]["formula"] for model in (before, after)]
    a, b = [model["fit"]["parameters"] for model in (before, after)]
    # A new memory may introduce its own initializer.
    if (
        set(a) - b.keys()
        or any(new["initializers"].get(k) != v for k, v in old["initializers"].items())
        or any(
            k in old["equations"]
            for k in new["initializers"].keys() - old["initializers"].keys()
        )
    ):
        raise ValueError("Cannot interpret removed parameters or changed initials")
    if old["equations"].keys() - new["equations"].keys():
        raise ValueError("Cannot interpret removed equations")
    if before["fit"]["scales"] != after["fit"]["scales"]:
        raise ValueError("Inconsistent forecast scales")
    edited = sorted(
        k for k, v in new["equations"].items() if old["equations"].get(k) != v
    )
    changed = sorted(k for k in a if a[k] != b[k])
    added = sorted(b.keys() - a.keys())
    scope = graph(after)
    equations = scope["equations"]
    if set(changed) & set(scope["initializer_keys"]):
        raise ValueError("Changes to initializers lack downstream witnesses")
    blocks = [
        *[row | {"owners": [k]} for k, row in equations.items()],
        *scope["shared"],
    ]
    outputs = {}
    for y in sorted(after["fit"]["scales"]):
        outputs[y] = {
            "from_edited_equations": [
                equations[k]["paths"][y] for k in edited if y in equations[k]["paths"]
            ],
            "from_existing_parameters": [
                {"owners": block["owners"], "changed": keys, "path": block["paths"][y]}
                for block in blocks
                if y in block["paths"]
                and (keys := sorted(set(changed) & set(block["keys"])))
            ],
        }
    return {
        "edited_equations": edited,
        "changed_parameters": changed,
        "new_parameters": added,
        "outputs": outputs,
    }


def _parents(source: Path, plan: dict, label: str, decision: dict) -> dict:
    """Describe the actual branch behind the current export, before the study."""
    choice = sealed_read(source / label / "choice.json")
    coverage = sealed_read(source / label / "coverage.json")
    if (
        choice["artifact_sha256"] != decision["source"]
        or choice["coverage"] != coverage["artifact_sha256"]
    ):
        raise ValueError("Original training choice changed")
    if not choice["joint"]:
        return {"reason": choice["reason"], "branches": []}
    _, joint, _ = load_feedback_fit._source(source, None, label, plan, choice, coverage)
    model = choice["model"]
    audit = choice.get("confirmation") or {}
    rows = []
    for branch in joint["branches"]:
        parent = branch["parent"]
        ids = [parent["id"], *(t["id"] for t in branch["trials"])]
        rows.append(
            {
                "parent": parent["id"],
                "action": parent["action"],
                "evidence": parent["reasons"],
                "revision": branch["revision"],
                "trial_ids": ids[1:],
                "reason": branch["reason"],
                "ancestor_of_current": bool(
                    model and (audit.get("parent") or model["id"]) in ids
                ),
            }
        )
    repair = (model and model["spec"].get("revision")) or {}
    return {
        "branches": rows,
        "original_selection": model and model["id"],
        "protected_recovery": audit.get("status"),
        "confirmed_form": audit.get("form"),
        "last_edit": {
            k: repair[k]
            for k in ("target", "driver", "form", "state", "equation", "free")
            if k in repair
        },
        "feature_warnings": [
            {k: w[k] for k in ("trajectory_id", "target", "kind", "error")}
            for w in choice.get("warnings", [])
        ],
    }


def _training(d: dict) -> dict:
    """Preserve only archived guard evidence. Omitted scores have no role here."""
    details = d.get("details", {})
    paired = details.get("comparison")
    if paired:
        guards = {
            "kind": "level_and_paired_response",
            "margin_by_metric": paired["against_lock"]["margins"],
            "violations": paired["against_lock"]["violations"],
        }
    elif "control_gate" in details:
        guards = {
            "kind": "level_late_extrema",
            "violations": {
                arm: [s["violations"] for s in details[arm]]
                for arm in ("control", "revision")
                if arm in details
            },
            "margin_by_metric": None,
        }
    else:
        guards = None
    return {
        "status": d.get("status"),
        "focus": details.get("focus"),
        "events": details.get("events"),
        "nominated": (details.get("pick") or details.get("nomination") or {}).get(
            "edit"
        ),
        "accepted": d["arms"]["revision"]["changed"],
        "guards": guards,
        "reasons": details.get("reasons", []),
    }


def _metrics(row: dict, y: str) -> dict:
    """Join an observed event and output to a fixed set of measurement operators."""
    v = row["landmarks"][y]
    return {
        "nmse": row["per_target"][y],
        "rmse": v["rmse"],
        "late_rmse": v["late_rmse"],
        "terminal_absolute_error": abs(v["final_error"]),
        **{
            tag + "_absolute_lag": None if v[tag]["lag"] is None else abs(v[tag]["lag"])
            for tag in ("peak", "dip")
        },
    }


def _measure(rows: dict) -> dict:
    """A delta compares two complete fits. Missing measurements stay missing."""
    if not all(r["status"] == "forecast" for r in rows.values()):
        return {"status": {a: r["status"] for a, r in rows.items()}, "by_output": {}}
    control = rows["control"]
    if any(
        r["time"] != control["time"]
        or r["observed"] != control["observed"]
        or r["per_target"].keys() != control["per_target"].keys()
        for r in rows.values()
    ):
        raise ValueError("Different observations in score comparison")
    result = {}
    for y in sorted(control["per_target"]):
        stats = {a: _metrics(r, y) for a, r in rows.items()}
        result[y] = stats | {
            "revision_minus_control": {
                k: None
                if val is None or stats["control"][k] is None
                else val - stats["control"][k]
                for k, val in stats["revision"].items()
            }
        }
    return {"status": "forecast", "by_output": result}


def _scores(root: Path, summary: dict, d: dict) -> dict:
    """Authenticate all three archived evaluations without simulating the model."""
    task, fold = d["label"].split("/")
    arms = summary["cases"][task]["arms"]
    events = {event: {} for event in d["omitted"]}
    reviews = {}
    for arm in score_matched_revisions.ARMS:
        saved = sealed_read(root / task / fold / (arm + ".json"))
        packet = saved["result"]
        entry = arms[arm]["folds"][fold]
        if (
            saved["upstream"]
            != content_hash([summary["evaluation"], d["artifact_sha256"], arm])
            or content_hash(packet) != entry["evaluation"]
            or entry["omitted"] != d["omitted"]
            or entry["route"] != d["route"]
            or entry["changed"] != d["arms"][arm]["changed"]
            or sorted(r["event"] for r in packet["rows"]) != sorted(events)
        ):
            raise ValueError("Unbound forecast or omitted event")
        reviews[arm] = packet["review"]
        for row in packet["rows"]:
            events[row["event"]][arm] = row
    return {
        "reviews": reviews,
        "events": {event: _measure(rows) for event, rows in events.items()},
    }


def audit(source: Path, matched: Path, out: Path) -> dict:
    """Check both locks before reading forecast receipts. Write a separate ledger."""
    for base in (source, matched, source.parent / "joint"):
        if out.resolve().is_relative_to(base.resolve()):
            raise ValueError("Keep analysis separate from input files")
    plan, lock, records = score_matched_revisions._verify(source, matched / "fit")
    root = matched / "scores"
    score_plan = sealed_read(root / "plan.json")
    summary = sealed_read(root / "summary.json")
    if (
        score_plan["lock"] != lock["artifact_sha256"]
        or score_plan["protocol"] != "matched-revision-scoring-1"
        or score_plan["training_only"] is not True
        or summary["evaluation"] != score_plan["artifact_sha256"]
        or summary["training_only"] is not True
    ):
        raise ValueError("Expected locked training-only scores")
    labels = {}
    for label, (d, _, reason) in sorted(records.items()):
        baseline, control, revision = (
            d["arms"][a]["model"] for a in score_matched_revisions.ARMS
        )
        stages = {
            "reason": reason,
            "current_history": _parents(source, plan, label, d),
            "current_graph": baseline and graph(baseline),
            "optional_study": _training(d),
            "control_vs_current": control and changes(baseline, control),
            "revision_vs_control": revision and changes(control, revision),
            "revision_graph": revision and graph(revision),
            "omitted_training": _scores(root, summary, d),
        }
        labels[label] = sealed_write(
            out / label / "paths.json",
            {
                "decision": d["artifact_sha256"],
                "summary": summary["artifact_sha256"],
                **stages,
            },
        )["artifact_sha256"]
    return sealed_write(
        out / "index.json",
        {
            "protocol": "describe-revision-paths-1",
            "post_selection_only": True,
            "causal_attribution": False,
            "lock": lock["artifact_sha256"],
            "summary": summary["artifact_sha256"],
            "labels": labels,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "matched", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    report = audit(**vars(cli.parse_args()))
    print(report["artifact_sha256"], len(report["labels"]))
