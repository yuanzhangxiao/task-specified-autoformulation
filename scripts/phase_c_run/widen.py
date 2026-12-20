"""Conditional, training-only expansion of a signed dynamic feedback graph.

Fit the same no-change, wide and progressively expanded comparisons. A measured
state may feed back into its ancestors when the initial-order test requires it.
Fitting errors are a selection criterion here, never a measure of generalization.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_family import (
    feedback,
    optimize,
    predict,
    return_study,
    search,
    train,
)
from scripts.graph_gains import driver
from scripts.graph_release import locks
from scripts.orion_grouped import cold

REQUIRE_RETURN = "return_path_required_for_tolerance"


def identity() -> dict:
    return {
        "training": return_study.identity(),
        "binding": driver.identity(),
        "gate": content_hash(Path(__file__).read_text()),
    }


def scope(choice: dict, text: str, rows: list[dict]) -> str:
    if choice["name"] != "cycle" or not choice["review"]["accept"]:
        return "other_selected_structure"
    semantics, _ = cold.scope(text, rows)
    if semantics.get("mode") != "whole":
        return "requires_consistent_starts_and_sustained_response"
    grids = [r["time"] for r in rows]
    if any(t != grids[0] for t in grids[1:]):
        return "unaligned_grid"
    return "eligible"


def rank(records: dict) -> str | None:
    """A strict training improvement wins. Keep the preceding graph on ties."""
    values = [
        k for k, item in records.items() if item["result"].get("mean") is not None
    ]
    return return_study.best(records, values) if values else None


def _rollout(
    root: Path, stamp: str, key: str, model: dict, rows: list[dict], witness: dict
) -> dict:
    review = locks.stage(
        root,
        "check-" + key,
        content_hash([stamp, key, model, witness]),
        partial(return_study.validation, model, rows, witness),
    )
    return {
        "model": model,
        "result": {k: v for k, v in review.items() if k != "curves"},
    }


def _return(
    root: Path, stamp: str, rows: list[dict], parent: dict, model: dict, witness: dict
) -> dict:
    terms, p = predict.unpack(model)
    samples, locked, _ = optimize.basis(rows, parent)
    panel = optimize.Panel(samples)
    records = {}
    for dest in feedback.candidates():
        key = "return-" + dest
        trial = locks.stage(
            root,
            key,
            content_hash([stamp, model, dest]),
            partial(return_study.extra, panel, terms, p, locked, dest),
        )
        audit = trial["audit"]
        if "failure" in audit:
            records[key] = {"result": {"failure": audit["failure"]}}
        else:
            records[key] = _rollout(
                root, stamp, key, feedback.export(model, trial, dest), rows, witness
            )
        records[key]["calls"] = trial["calls"]
    return records


def _expand(
    root: Path,
    initial: Path,
    choice: dict,
    text: str,
    rows: list[dict],
    stamp: str,
    workers: int,
) -> dict:
    path = root / "search"
    packet = initial / "panel/base/public"
    receipt = train.fit(
        path, packet, "all", workers, {"full": initial / "selection/cycle"}
    )
    locked, config, fits = train.locked(path, text, rows)
    base = sealed_read(path / "full/parent.json")
    if (
        config["assign"] != {"full": []}
        or locked != receipt
        or base["parent"]["model"] != choice["model"]
    ):
        raise ValueError(
            "Expansion must use exactly the selected parent and every fitting event"
        )
    obs = locks.stage(root, "order", stamp, partial(return_study.observe, rows))
    records = {}
    for name in ("parent", *search.ARMS):
        graph = {"baseline": fits["full"][name], "feedback": None}
        records[name] = _rollout(root, stamp, name, graph, rows, obs)
        if name != "parent":
            detail = sealed_read(path / "full" / name / "choice.json")["choice"]
            records[name]["budget"] = detail["counts"]
    winner = rank(records)
    if winner and obs["status"] == REQUIRE_RETURN:
        records.update(
            _return(root, stamp, rows, choice["model"], fits["full"][winner], obs)
        )
    return {
        "reason": "all_events",
        "search": receipt["artifact_sha256"],
        "order": obs,
        "alternatives": records,
        "before_return": winner,
        "selected": rank(records),
    }


def review(
    root: Path,
    initial: Path,
    bundle: tuple,
    text: str,
    rows: list[dict],
    workers: int = 1,
) -> dict:
    """No outcome from outside the fitting set can nominate or score a change."""
    choice = bundle[-1]
    if choice["public"] != content_hash([text, rows]):
        raise ValueError("Mismatched training subset")
    status = scope(choice, text, rows)
    with _lock(root):
        code = identity()
        cfg = {
            "public": choice["public"],
            "choice": choice["artifact_sha256"],
            "status": status,
        }
        pin = locks.pin(root, cfg, code)
        if status == "eligible":
            out = _expand(root, initial, choice, text, rows, pin, workers)
        else:
            out = {"reason": status, "alternatives": {}, "selected": None}
        if identity() != code:
            raise ValueError("Changed expansion rules")
        return sealed_write(
            root / "decision.json",
            locks.plain({"plan": pin, "training_only": True, **out}),
        )
