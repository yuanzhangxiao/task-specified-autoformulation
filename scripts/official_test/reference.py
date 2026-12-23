"""Custodian-side projection and checks. No candidate is run in this code."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.benchmarks import detention
from autoformalism.benchmarks.phase_b_public import _private_array
from autoformalism.benchmarks.reference_audit import audit_one
from autoformalism.staged_topology import content_hash
from scripts.graph_family.train import execute
from scripts.graph_release import locks

from . import design

ROLES = {"inputs": "external_input", "targets": "target", "auxiliaries": "auxiliary"}


def project(spec, trajectories: list) -> list[dict]:
    """Expose the original measured quantities in the registered public names."""
    rows = []
    for i, trace in enumerate(trajectories):
        fields = {
            name: {
                c.public_name: _private_array(trace, c.private_source).tolist()
                for c in spec.channels
                if c.role == role
            }
            for name, role in ROLES.items()
        }
        rows.append(
            {
                "trajectory_id": design.neutral(i),
                "time": trace.time.tolist(),
                **fields,
                "covariates": {},
            }
        )
    return rows


def _check_starts(label: str, traces: list) -> None:
    if label in ("T1", "T2"):
        names = traces[0].state_names
        idx = [names.index(s) for s in ("Qsto1", "Qsto2", "Qgut")]
        if any(np.any(t.states[0, idx] != 0) for t in traces):
            raise ValueError("Nonempty gut at start")
    else:
        idx = [0, 2] if label == "cstr" else list(range(traces[0].states.shape[1] - 1))
        if np.any(np.ptp([t.states[0, idx] for t in traces], axis=0)):
            raise ValueError("Changed hidden preparation")


def reserved(
    spec: dict, source: Path, root: Path, key: str, workers: int
) -> tuple[dict, dict]:
    """Generate each physical condition once, with the same numerical audits."""
    protocols = design.protocols(spec)
    jobs = {
        (label, condition, i): (root / label / condition, p, condition, source, key)
        for (label, condition), items in protocols.items()
        for i, p in enumerate(items)
    }
    completed = execute(audit_one, jobs, workers)
    panels, checks = {}, {}
    for (label, condition), rows in protocols.items():
        traces = []
        results = []
        for i, protocol in enumerate(rows):
            record, trace = completed[label, condition, i]
            if not record["passed"] or trace.protocol_id != protocol.protocol_id:
                raise ValueError(f"Failed reference audit for {protocol.protocol_id}")
            results.append(
                {
                    "id": protocol.protocol_id,
                    "reference": record["record_sha256"],
                    "solver": record["independent_solver"]["maximum_scaled_difference"],
                    "grid": record["output_grid_refinement"][
                        "maximum_scaled_difference"
                    ],
                    "identity": max(
                        record["identities"]["maximum_identity_residuals"].values(),
                        default=0,
                    ),
                }
            )
            traces.append(trace)
        _check_starts(label, traces)
        checks[label + "/" + condition] = results
        for name, view in design.projections(label, condition, source):
            if name in panels:
                raise ValueError("Duplicate presentation")
            panels[name] = project(view, traces)
    return panels, checks


def _basin_event(row: dict, case: str) -> dict:
    first = detention.reference_rollout(row, case)
    other = detention.reference_rollout(row, case, method="Radau")
    err = float(np.max(abs(np.subtract(first["states"], other["states"]))))
    bal = max(r["maximum_relative_balance_error"] for r in [first, other])
    if not (err <= 1e-7 and bal <= 1e-8):
        raise ValueError("Failed basin reference audit")
    return {"solver": err, "balance": bal, "clean": first["states"][1]}


def _basin_job(folder: Path, row: dict, case: str, i: int, plan: str) -> dict:
    tag = design.neutral(i)
    return locks.stage(folder / case, tag, plan, lambda: _basin_event(row, case))


def observations(
    options: dict, case: str, level: int, rows: list[dict], clean: list, scale: float
) -> list:
    """Continue the original noise convention with an independent split index."""
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [
                options["root_seed"],
                design.BASINS.index(case),
                level,
                options["split_index"],
            ]
        )
    )
    result = []
    for i, (row, truth) in enumerate(zip(rows, clean, strict=True)):
        noise = rng.normal(0, options["noise_fractions"][level] * scale, len(truth))
        noise[0] = 0
        if truth[0] != row["initial_down"] or len(truth) != len(row["time"]):
            raise ValueError("Uncalibrated basin start or wrong horizon")
        result.append(
            {
                "trajectory_id": design.neutral(i),
                "time": row["time"].tolist(),
                "inputs": {k: row[k].tolist() for k in ("inflow_up", "inflow_down")},
                "auxiliaries": {},
                "targets": {"h_down": np.add(truth, noise).tolist()},
                "covariates": {**detention.GEOMETRY, "initial_up": row["initial_up"]},
            }
        )
    return result


def basins(
    spec: dict, train_sd: dict, root: Path, key: str, workers: int
) -> tuple[dict, dict]:
    options = spec["detention"]
    rows = design.storms(options)
    jobs = {
        (case, i): (root, row, case, i, key)
        for case in design.BASINS
        for i, row in enumerate(rows)
    }
    completed = execute(_basin_job, jobs, workers)
    panels, checks = {}, {}
    for case in design.BASINS:
        records = [completed[case, i] for i in range(len(rows))]
        clean = [r["clean"] for r in records]
        checks[case] = [
            {"solver": r["solver"], "balance": r["balance"], "clean": content_hash(v)}
            for r, v in zip(records, clean, strict=True)
        ]
        for j in range(len(options["noise_fractions"])):
            panels[design.basin_name(case, j)] = observations(
                options, case, j, rows, clean, train_sd[case]
            )
    return panels, checks
