"""Compute within-training family bounds and independent command support diagnostics."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import orion_complements
from scripts.automatic_graphs import contract
from scripts.graph_extrapolation import groups
from scripts.graph_release import locks, release
from scripts.orion_feedback import data

from . import history, support


def identity() -> dict:
    files = [
        Path(m.__file__)
        for m in (
            history,
            support,
            contract,
            groups,
            release,
            locks,
            orion_complements,
            data,
        )
    ]
    return {p.name: content_hash(p.read_text()) for p in [Path(__file__), *files]}


def design(
    rows: list[dict], *, singles: bool = False, include_groups: bool = True
) -> dict:
    """Design checks use only initial identifiers, clocks and command schedules."""
    ids = [e["trajectory_id"] for e in rows]
    if any(not isinstance(k, str) or not k for k in ids) or len(set(ids)) != len(ids):
        raise ValueError("Need unique event identifiers")
    if len(rows) < 4:
        return {"full": []}
    plan = orion_complements.complements(ids)
    if include_groups:
        chart = groups.group(
            [{k: e[k] for k in ("time", "inputs", "trajectory_id")} for e in rows]
        )
        plan.update({f"group-{i}": v for i, v in enumerate(chart["folds"])})
    if singles:
        plan.update({f"single-{i}": [k] for i, k in enumerate(sorted(ids))})
    return plan


def fitting(text: str, rows: list[dict]) -> dict:
    parsed = contract.read(text, rows)
    if parsed["family"] != "feedback":
        raise ValueError("Expected a signed feedback problem")
    uk, yk = parsed["drivers"][0], parsed["target"]
    events = [data.event(r, uk, yk, training=True) for r in rows]
    active = bool(np.ptp(np.concatenate([e.u for e in events])))
    varied = bool(np.ptp(np.concatenate([e.y for e in events])))
    decay = rate = None
    if len(events) >= 2 and varied and active:
        _, _, scales, normalized = data.prepare(rows)
        decay = data.start_evidence(normalized)
        if decay["decay"] is not None:
            rate = decay["decay"] / scales["time"]
    status = "no_common_grid_or_too_large"
    if 2 <= len(events) <= history.MAX_EVENTS and all(
        np.array_equal(e.t, events[0].t) for e in events
    ):
        bound = history.history_bound(events, depth=4)
        status = "computed"
    else:
        bound = None
    return {
        "public": content_hash([text, rows]),
        "contract": parsed,
        "limits": bound,
        "history_status": status,
        "initial_contrast": decay,
        "output_decay_per_time": rate,
        "support": support.fit(events) if active else None,
    }


def check(answer: dict, request: dict) -> dict:
    contract = answer["contract"]
    e = data.event(request, contract["drivers"][0], contract["target"], training=False)
    if answer["support"] is None:
        return {"unassessed": "constant_fitting_input"}
    return support.evaluate(answer["support"], e.t, e.u)


def assess(
    root: Path,
    packet: Path,
    *,
    singles: bool = False,
    include_groups: bool = True,
    omissions: bool = False,
) -> dict:
    if packet.resolve().is_relative_to(root.resolve()) or root.resolve().is_relative_to(
        packet.resolve()
    ):
        raise ValueError("Separate the input and result roots")
    code = identity()
    text, rows = release.packet(packet)
    plan = (
        design(rows, singles=singles, include_groups=include_groups)
        if singles or omissions
        else {"full": []}
    )
    with _lock(root):
        key = locks.pin(
            root, {"public": content_hash([text, rows]), "parts": plan}, code
        )
        records = {}
        for split, omit in plan.items():
            train = [e for e in rows if e["trajectory_id"] not in omit]
            answer = locks.stage(root, split, key, partial(fitting, text, train))
            if answer["public"] != content_hash([text, train]):
                raise ValueError("Changed training assignments")
            records[split] = {"basis": answer, "queries": {}}
        for split, omit in plan.items():
            for row in rows:
                if row["trajectory_id"] in omit:
                    request = {
                        k: row[k]
                        for k in ["time", "inputs", "auxiliaries", "covariates"]
                    }
                    request["initial"] = {k: v[0] for k, v in row["targets"].items()}
                    records[split]["queries"][row["trajectory_id"]] = check(
                        records[split]["basis"], request
                    )
        if identity() != code:
            raise ValueError("Changed analysis")
        return sealed_write(
            root / "diagnostic.json",
            {
                "plan": key,
                "records": records,
                "training_only": True,
                "scientific_assessment": "unresolved",
            },
        )


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("packet", type=Path)
    cmd.add_argument("--root", type=Path, required=True)
    cmd.add_argument(
        "--omissions",
        action="store_true",
        help="Also diagnose grouped and ordinary omissions",
    )
    cmd.add_argument(
        "--singles",
        action="store_true",
        help="Include the omissions plus leave-one-out checks",
    )
    cmd.add_argument("--no-groups", action="store_true")
    args = cmd.parse_args()
    out = assess(
        args.root,
        args.packet,
        singles=args.singles,
        include_groups=not args.no_groups,
        omissions=args.omissions,
    )
    print(out["artifact_sha256"])


if __name__ == "__main__":
    main()
