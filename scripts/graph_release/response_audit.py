"""Explain a signed training contrast without changing the frozen decision.

This is a diagnostic of the fitted equations. Combining supplied signals from
different events need not correspond to a physically attainable intervention.
The observed gap selects a descriptive example only. There is no hypothesis
test or causal effect estimate here.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash

from . import frozen, locks, release


def select(rows: list[dict]) -> list[dict]:
    """Largest absolute response per input and target. Break ties by input order."""
    table = {}
    counts = {}
    for a, b in combinations(rows, 2):
        if (
            a["time"] != b["time"]
            or a["covariates"] != b["covariates"]
            or inputs(a)["initial"] != inputs(b)["initial"]
        ):
            continue
        changed = [k for k, v in a["inputs"].items() if v != b["inputs"][k]]
        if len(changed) != 1:
            continue
        u = changed[0]
        for y in sorted(a["targets"]):
            key = (u, y)
            counts[key] = counts.get(key, 0) + 1
            shift = np.array(a["targets"][y], float) - b["targets"][y]
            i = int(np.argmax(abs(shift[1:]))) + 1
            gap = float(abs(shift[i]))
            if not np.isfinite(gap):
                raise ArithmeticError("Nonfinite observation gap")
            if key in table and gap <= table[key]["gap"]:
                continue
            lo, hi = (a, b) if shift[i] < 0 else (b, a)
            table[key] = {
                "input": u,
                "output": y,
                "index": i,
                "time": a["time"][i],
                "gap": gap,
                "lower": lo["trajectory_id"],
                "higher": hi["trajectory_id"],
                "changed_auxiliaries": sorted(
                    k for k, v in a["auxiliaries"].items() if v != b["auxiliaries"][k]
                ),
            }
    return [table[key] | {"pairs": counts[key]} for key in sorted(table)]


def decompose(row: dict, events: dict, predict) -> dict:
    """Average the two possible orders of changing driver and auxiliary histories."""
    a, b = events[row["lower"]], events[row["higher"]]
    u, y = row["input"], row["output"]
    low, high = inputs(a), inputs(b)
    primary = deepcopy(low)
    primary["inputs"][u] = high["inputs"][u]
    other = deepcopy(high)
    other["inputs"][u] = low["inputs"][u]

    def response(event):
        v = np.asarray(predict(event)[y], float)
        if v.shape != (len(a["time"]),) or not np.isfinite(v).all():
            raise ValueError("Unusable model output")
        return v

    observed = np.array(b["targets"][y], float) - a["targets"][y]
    basic = row | {"grid": a["time"], "observed": observed.tolist()}
    try:
        left, right = response(low), response(high)
    except (ValueError, ArithmeticError):
        return basic | {"status": "unavailable_training_replay"}
    basic["forecast"] = (right - left).tolist()
    try:
        x = response(primary) if row["changed_auxiliaries"] else right
        z = response(other) if row["changed_auxiliaries"] else left
    except (ValueError, ArithmeticError):
        return basic | {"status": "hybrid_outside_forecast_domain"}
    direct = (x - left + (right - z)) * 0.5
    rest = (z - left + (right - x)) * 0.5
    if not np.allclose(direct + rest, right - left, rtol=1e-10, atol=1e-10):
        raise ArithmeticError("Unresolved numerical cancellation")
    return basic | {
        "status": "decomposed",
        "input_contribution": direct.tolist(),
        "auxiliaries_contribution": rest.tolist(),
        "input_change_first": (x - left).tolist(),
        "input_change_last": (right - z).tolist(),
    }


def run(root: Path, public: Path, export: Path):
    prompt, rows = release.packet(public)
    record = sealed_read(export)
    if (
        record["public"] != content_hash([prompt, rows])
        or record["semantics"] != content_hash(frozen.implementation())
        or not record["training_only"]
        or record["route"] == "abstain"
    ):
        raise ValueError("Need the issued model and exactly its training packet")

    def code():
        return {
            "audit": locks.revision("response_audit"),
            "method": frozen.implementation(),
        }

    version = code()
    with _lock(root):
        plan = locks.pin(root, {"model": record["artifact_sha256"]}, version)
        lookup = {r["trajectory_id"]: r for r in rows}

        def response(event):
            return frozen.predict(record, [event])[0]

        items = []
        for j, example in enumerate(select(rows)):
            value = locks.stage(
                root,
                f"pair-{j:04}",
                content_hash([plan, example]),
                lambda r=example: decompose(r, lookup, response),
            )
            items.append(value)
        if version != code():
            raise ValueError("Changed audit")
        return sealed_write(
            root / "summary.json",
            {
                "plan": plan,
                "examples": items,
                "training_only": True,
                "export": record["artifact_sha256"],
                "scope": "Averaged model contrasts on supplied histories. "
                "Mixed schedules can be physically impossible. "
                "No calibration or causal interpretation.",
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "public", "export"):
        cli.add_argument("--" + field, required=True, type=Path)
    args = cli.parse_args()
    data = run(args.root, args.public, args.export)
    print(data["artifact_sha256"], len(data["examples"]))
