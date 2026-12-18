"""Check equation rankings on the full roster using level metrics alone.

A nonlinear replay here only tests the predicted level changes. Response,
scientific and numerical admission still require the separate protected study.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import equation_sensitivity as sensitivity
from autoformalism.research import fit_protection
from autoformalism.staged_topology import content_hash
from scripts import locked_sensitivities as reader
from scripts import run_equation_sensitivity as paired
from scripts.run_public_cstr_discovery import checkpoint


def replay(packet: dict, study: dict) -> dict:
    """Predict once at the nominated step. Do not tune step length on the result."""
    choice = study["chosen"]
    params = packet["fit"]["parameters"].copy()
    for k, z in zip(choice["keys"], choice["step"], strict=True):
        params[k] += max(0.1, abs(params[k])) * z
    e = reader.refit_feedback.engine_for(packet)
    point = {"parameters": params}
    result = e.replay(point)
    if not result:
        return {"status": "withheld", "reasons": point["replay_reasons"]}
    losses = {}
    for row in result[1]["curves"]:
        for name, sd in e.scales.items():
            r = np.subtract(row["predicted"][name][1:], row["observed"][name][1:]) / sd
            losses[f"level/{row['trajectory_id']}/{name}"] = float(np.mean(r * r))
    if (
        losses.keys() != {m["name"] for m in study["metrics"]}
        or not np.isfinite(list(losses.values())).all()
    ):
        raise ValueError("Replay measurements changed")
    bad = [
        m["name"]
        for m in study["metrics"]
        if losses[m["name"]] > m["loss"] + fit_protection.ROUND_OFF
    ]
    after = float(np.mean([losses[m["name"]] for m in study["metrics"] if m["target"]]))
    return {
        "status": "level_regression" if bad else "levels_preserved",
        "loss": after,
        "violations": bad,
        "losses": losses,
        "reduction": study["loss"] - after,
    }


def screen(packet: dict) -> dict:
    """Probe existing equations while keeping initial values fixed."""
    if packet["status"] != "ready":
        return {
            "status": "withheld",
            "reason": packet.get("reason") or packet["status"],
        }
    audit = {}
    try:
        free, errors, names, events, lo, hi = reader.extract(packet, audit=audit)
    except (ArithmeticError, ValueError, RuntimeError):
        return {"status": "withheld", "reason": "Unverified tangents", "audit": audit}
    focus, ids, metrics = sensitivity.levels(errors, names, events)
    study = sensitivity.rank(packet["spec"], packet["fit"], free, metrics, lo, hi)
    if study.get("chosen"):
        study["replay"] = replay(packet, study)
    return study | {"focus": focus, "events": ids, "audit": audit}


def run(root: Path, out: Path) -> dict:
    """Bind each screen and its replay to one full-training choice."""
    plan, lock = reader.receipts._index(root)
    pin = content_hash(
        [
            Path(__file__).read_text(),
            Path(reader.__file__).read_text(),
            paired.implementation(),
            lock["artifact_sha256"],
        ]
    )
    results = {}
    with _lock(out):
        for task in sorted(plan["construction"]["cases"]):
            packet = reader.load(root, task)
            key = content_hash([pin, task, packet])
            record = checkpoint(out, task, key, lambda p=packet: screen(p))
            results[task] = {
                k: record.get(k)
                for k in ("status", "reason", "focus", "events", "loss")
            }
            results[task].update(
                screen=content_hash(record),
                proposed=(record.get("chosen") or {}).get("add"),
                replay=record.get("replay", {}).get("status"),
            )
            print(task, results[task], flush=True)
        return sealed_write(
            out / "summary.json",
            {
                "training_only": True,
                "changes_decisions": False,
                "scope": "levels_only",
                "pin": pin,
                "results": results,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.source, args.out)["artifact_sha256"])
