"""Compare measured insulin directions with the current T2-easy signals."""

from __future__ import annotations

import argparse
from functools import partial
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import phase_separation as phase
from autoformalism.research import response_memory_diagnostics as drive
from autoformalism.research import trajectory_function_fitting as tf
from autoformalism.research.recovery_peak_timing import INFUSION, timing
from autoformalism.staged_topology import content_hash
from scripts import run_response_memory as fit
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/orion-phase-separation-20261214")


def panels(records: dict, values: dict) -> dict:
    """Give each dose one vote, substituting onset shifts one at a time."""
    if not values or values.keys() != records.keys():
        raise ValueError("Missing meal records")
    groups = {}
    for key in sorted(records):
        groups.setdefault(records[key]["dose"], []).append(key)
    size = min(len(a) for a in values.values())
    if not all(
        np.allclose(values[k][:size, :3], values[g[0]][:size, :3], rtol=0, atol=1e-6)
        for g in groups.values()
        for k in g
    ):
        raise ValueError("Onset shifts are not duplicate measured responses")
    results = []
    for keys in product(*groups.values()):
        traces = np.stack([values[k][:size] for k in keys])
        results.append(
            {
                "members": list(keys),
                "checks": [
                    phase.compare(list(keys), traces, separation=space, floor=floor)
                    for space, floor in phase.SETTINGS
                ],
            }
        )
    requests = {}
    for dose, members in groups.items():
        comparisons = [
            {k: v["dip_vs_renewed_rise"][key] for k, v in check["views"].items()}
            for panel in results
            for key in panel["members"]
            if key in members
            for check in panel["checks"]
        ]
        requests[dose] = phase.feedback(
            comparisons,
            missed=all(
                records[k]["changes"]["dip"]["predicted_change"] > 0 for k in members
            ),
        )
    return {
        "events": records,
        "horizon_after_onset": size - 1,
        "panels": results,
        "feedback": requests,
    }


def assess(case: tuple) -> dict:
    """Use the fitted graph exactly as supplied to replay all fitting events."""
    (contract, item, raw), prior = case
    spec = item["spec"]
    graph, formula = spec["graph"], spec["formula"]
    fitted = prior["fit"]
    params = fitted["parameters"]
    rows = tf._rows(raw, "train")
    if (
        prior["fit_ids"] != [r.trajectory_id for r in rows]
        or content_hash(graph) != fitted["graph_sha256"]
        or content_hash(formula) != fitted["formula_sha256"]
        or set(graph["sources"]["I"]) - {INFUSION}
        != {"I", "Gp", "Gt", "autoM0", "revisionZ"}
    ):
        raise ValueError("Changed T2 parent or training rows")
    flow = tf._Rollout(
        graph, formula, contract["targets"], tf.replay_grid(fitted["rk4_substeps"])[1]
    )
    trajectories = flow.run(
        [flow.record(r) for r in rows], [params[k] for k in flow.parameters]
    )
    observed = timing(
        raw,
        [
            {
                "trajectory_id": row.trajectory_id,
                "time": row.time,
                "observed": row.targets,
                "predicted": dict(zip(flow.targets, y, strict=True)),
            }
            for row, (y, _) in zip(rows, trajectories, strict=True)
        ],
    )
    if observed != prior["branches"][0]["timing"]:
        raise ValueError("Changed insulin replay")
    records, values = {}, {}
    for row, (_, x) in zip(rows, trajectories, strict=True):
        key = row.trajectory_id
        event = observed["events"][key]
        if not event["group_id"]:
            continue
        state = dict(zip(flow.states, x, strict=True))
        if (
            not np.all(np.diff(row.time) == 1)
            or any(row.inputs[INFUSION])
            or any(state["revisionZ"])
        ):
            raise ValueError("Expected one-minute sampling with no insulin forcing")
        measured = np.asarray(row.targets["I"])
        memory = phase.reconstruct(
            formula["equations"]["autoM0"], params, measured, state["autoM0"][0]
        )
        start = row.time.index(event["meal_onset_min"])
        values[key] = np.column_stack(
            (
                measured,
                row.targets["Gp"],
                row.auxiliaries["Gt"],
                memory,
                state["I"],
                state["Gp"],
                state["autoM0"],
            )
        )[start:]
        first, trough, second = phase.reversals(measured[start:])
        spans = {}
        for label, a, b in (
            ("rise", 0, first),
            ("dip", first, trough),
            ("renewed", trough, second),
        ):
            i, j = start + a, start + b
            channels = row.auxiliaries | row.inputs | state
            points = {n: (v[i], v[j]) for n, v in channels.items()}
            spans[label] = {
                "observed_change": float(measured[j] - measured[i]),
                "absolute_minutes": [row.time[i], row.time[j]],
                **drive.components(formula["equations"]["I"], params, points),
            }
        records[key] = {
            "dose": event["group_id"],
            "onset": event["meal_onset_min"],
            "turns_after_onset": [first, trough, second],
            "changes": spans,
        }
    return panels(records, values)


def run(root: Path) -> dict:
    """Bind each diagnostic to the unchanged graph and its fitted parameters."""
    cases = {
        name: case
        for (name, driver), (case, _) in fit.intake().items()
        if driver == fit.CONTROL
    }
    with _lock(root):
        plan = sealed_write(
            root / "plan.json",
            {
                "source": fit.SOURCE,
                "code": fit.identity()
                | {
                    p.name: sha256(p.read_bytes()).hexdigest()
                    for p in (
                        Path(__file__),
                        Path(phase.__file__),
                        Path(drive.__file__),
                    )
                },
                "cases": {k: content_hash(c) for k, c in cases.items()},
                "views": {k: list(names) for k, names in phase.VIEWS.items()},
                "protocol": "opposing-insulin-slopes-v1",
                "exploratory_sd_thresholds": {
                    "near": phase.NEAR_SD,
                    "separated": phase.SEPARATED_SD,
                },
            },
        )
        results = {
            k: checkpoint(
                root / "reports",
                k,
                content_hash([plan["artifact_sha256"], k]),
                partial(assess, c),
            )
            for k, c in cases.items()
        }
        return sealed_write(
            root / "summary.json",
            {
                "plan": plan["artifact_sha256"],
                "models": results,
                "scope": "Descriptive training-only comparisons. No model selected.",
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    summary = run(parser.parse_args().root)
    for name, data in summary["models"].items():
        views = data["panels"][0]["checks"][0]["views"]
        print(
            name,
            {k: v["dip_vs_any_rise"].get("minimum_max_sd") for k, v in views.items()},
        )
    print(summary["artifact_sha256"])
