"""Regenerate full-training shortlists without fitting or selecting any model.

Positions refer to the unedited parent. Historical training ranks refer to
the selected representative after any historical edits. Missing inputs or
paths identify repair work, not an estimate of the new model's performance.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import (
    fitting_input_support,
    joint_construction,
    transfer_recovery,
)
from autoformalism.staged_topology import content_hash
from scripts import audit_training_actions as training
from scripts import run_common_construction as previous

WIDTHS = (2, 6, 12, 24)
KEYS = ("exact", "structure", "equations", "graph")


def _identify(spec: dict) -> dict:
    """Structure ignores parameter starts. No algebraic equivalence is assumed."""
    model = {k: spec[k] for k in ("graph", "formula")}
    return {
        "exact": content_hash(spec),
        "structure": transfer_recovery.structure(model),
        "equations": content_hash(spec["formula"]["equations"]),
        "graph": content_hash(spec["graph"]),
    }


def _unique(rows: list[dict]) -> dict:
    return {k: len({r[k] for r in rows}) for k in KEYS}


def _history(path: Path, data: dict) -> tuple[list[dict], dict]:
    """Use a linked training archive, reading only this task's fit receipts."""
    root, task = path.parent.parent, path.stem
    proposal = sealed_read(path)
    plan = sealed_read(root / "plan.json")
    settings = plan["settings"]
    bound = settings["inputs"][task]
    if (
        proposal["upstream"] != content_hash([settings, task])
        or bound["training"] != data["fold_sha256"]
        or bound["prompt"] != data["prompt_sha256"]
    ):
        raise ValueError("Historical proposal does not match the training task")
    specs = proposal["result"]["shortlist"]
    rows = []
    info = {"proposal": proposal["artifact_sha256"], "count": len(specs)}
    frozen = None
    if (root / "frozen.json").exists():
        frozen = sealed_read(root / "frozen.json")
        if frozen["plan"] != plan["artifact_sha256"]:
            raise ValueError("Wrong historical plan")
        info.update(frozen=frozen["artifact_sha256"], parent_calls=0, edit_calls=0)
    successes = []
    for i, entry in enumerate(specs, 1):
        key = f"{task}-{i:02d}"
        job = plan["jobs"][key]
        if job != entry | {"task": task, "index": i}:
            raise ValueError("Historical shortlist differs from plan")
        row = _identify(entry["spec"]) | {"index": i}
        rows.append(row)
        if not frozen:
            continue
        receipt = sealed_read(root / "fits" / f"{key}.json")
        if (
            receipt["upstream"] != content_hash([plan["artifact_sha256"], key])
            or receipt["artifact_sha256"] != frozen["receipts"][key]
        ):
            raise ValueError("Changed historical fit")
        result = receipt["result"]
        info["parent_calls"] += result["fit"]["evaluations"]
        info["edit_calls"] += sum(
            trial.get("fit", {}).get("evaluations", 0)
            for trial in result.get("attempts", {}).values()
        )
        selected = previous.selected(job, result)
        if selected:
            row.update(choice=result["choice"], training_nmse=selected["audit"]["nmse"])
            successes.append(
                (row["training_nmse"], len(selected["fit"]["parameters"]), key, i)
            )
    if frozen:
        order = sorted(successes)
        if [r[2] for r in order] != frozen["ordered"][str(max(settings["limits"]))][
            task
        ]:
            raise ValueError("Historical training rank changed")
        info["ranked_survivors"] = [r[3] for r in order]
    return rows, info | {"unique": _unique(rows)}


def _generate(requests: dict, train: list[dict], width: int) -> dict:
    """Run construction and inspect missing paths. No optimizer work."""
    roster = joint_construction.generate(requests, train, width)
    rows = []
    for spec, meta in zip(roster["candidates"], roster["provenance"], strict=True):
        support = fitting_input_support.analyze_support(
            requests["original"], spec, train
        )
        rows.append(
            _identify(spec)
            | {
                "origin": meta["origin"],
                "missing_inputs": support["missing_inputs"],
                "missing_paths": support["missing"],
            }
        )
    return {"count": len(rows), "unique": _unique(rows), "rows": rows}


def _compare(panels: dict[int, dict], old: list[dict]) -> dict:
    """Track changing positions rather than assuming nested prefixes."""
    result, covered = {}, {}
    for width, panel in panels.items():
        rows = panel["rows"]
        result[str(width)] = {
            "generated": len(rows),
            "unique": panel["unique"],
            "missing_required_input_or_path": sum(
                bool(r["missing_inputs"] or r["missing_paths"]) for r in rows
            ),
            "archived_overlap": {
                k: len({s[k] for s in rows} & {s[k] for s in old}) for k in KEYS
            }
            if old
            else None,
            "registered_positions": [
                next(
                    (i for i, s in enumerate(rows, 1) if s["exact"] == b["exact"]), None
                )
                for b in panels[WIDTHS[0]]["rows"]
            ],
        }
        for i, s in enumerate(rows, 1):
            for b in old:
                if b["structure"] != s["structure"]:
                    continue
                first = covered.setdefault(
                    str(b["index"]),
                    {
                        "first_tested_width": width,
                        "positions": {},
                        "exact_positions": {},
                        "missing_inputs": s["missing_inputs"],
                        "missing_paths": s["missing_paths"],
                        "historical_choice": b.get("choice"),
                        "historical_nmse": b.get("training_nmse"),
                    },
                )
                first["positions"].setdefault(str(width), []).append(i)
                if b["exact"] == s["exact"]:
                    first["exact_positions"].setdefault(str(width), []).append(i)
    return {"widths": result, "historical_parent_matches": covered}


def run(root: Path, source: Path, archive: Path | None = None) -> dict:
    """Hold the registered task fixed and store one checkpoint per budget."""
    if root.resolve().is_relative_to(source.resolve()) or (
        archive and root.resolve().is_relative_to(archive.resolve().parent.parent)
    ):
        raise ValueError("Use a separate output directory")
    plan = sealed_read(source / "plan.json")
    if (
        plan["input"]["omitted"]
        or not plan["policy"]["training_only"]
        or not plan["policy"].get("joint")
    ):
        raise ValueError("Expected a full training joint decision")
    decision, contract, rows, data = training._verify(
        source, sealed_read(source / "decision.json")["artifact_sha256"], plan["code"]
    )
    saved = sealed_read(source / "roster.json")
    if (
        saved["upstream"] != decision["intake"]
        or plan["policy"]["max_parents"] != WIDTHS[0]
    ):
        raise ValueError("Wrong registered shortlist")
    screen = sealed_read(source / "intake.json")["screen"]
    requests = joint_construction.requests(contract, rows, screen)
    old, history = _history(archive, data) if archive else ([], None)
    with _lock(root):
        config = sealed_write(
            root / "plan.json",
            {
                "protocol": "training-parent-breadth-1",
                "training_only": True,
                "widths": list(WIDTHS),
                "decision": decision["artifact_sha256"],
                "roster": saved["artifact_sha256"],
                "history": history,
                "code": training.engine._identity(),
                "script": content_hash(Path(__file__).read_text()),
            },
        )
        pin = config["artifact_sha256"]
        panels = {}
        for n in WIDTHS:
            panels[n] = training.engine.storage.checkpoint(
                root,
                f"width-{n}",
                content_hash([pin, n]),
                partial(_generate, requests, rows, n),
            )
            if n == WIDTHS[0] and [x["exact"] for x in panels[n]["rows"]] != [
                content_hash(s) for s in saved["result"]["candidates"]
            ]:
                raise ValueError("Could not reproduce the registered parents")
        return sealed_write(
            root / "summary.json",
            {
                "plan": pin,
                "history": history,
                "registered_search_including_children": decision["work"],
                "additional_fits": 0,
                "training_only": True,
                **_compare(panels, old),
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Full training joint decision directory",
    )
    cli.add_argument(
        "--archive",
        type=Path,
        help="Historical proposals/<task>.json alongside its plan",
    )
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    print(run(args.root, args.source, args.archive)["artifact_sha256"])
