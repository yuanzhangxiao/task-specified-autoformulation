"""Reconstruct the issued equations and check the integration without outcomes."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import replay
from scripts.feature_revision import readable
from scripts.formal_evaluation import freeze, issue, requests
from scripts.formal_evaluation import identity as ids
from scripts.formal_tasks import public_view
from scripts.graph_release import locks
from scripts.protected_rehearsal import audit, detached, predict


def _compare(
    other: np.ndarray, forecast: dict, order: list[str], scales: dict
) -> float:
    """Largest absolute error in training SDs including the first sample."""
    pred = np.column_stack([forecast[y] for y in order])
    sd = np.array([scales[y] for y in order])
    if (
        set(order) != forecast.keys()
        or len(order) != len(forecast)
        or other.shape != pred.shape
        or not np.isfinite(sd).all()
        or np.min(sd) <= 0
    ):
        raise ValueError("Unaligned target coordinates or scales")
    gap = float(np.max(np.abs(other - pred) / sd))
    if not np.isfinite(gap):
        raise ValueError("Nonfinite independent replay")
    return gap


def _check(folder: Path, item: dict, designs: list, receipts: list) -> dict:
    """Use the frozen primary and an alternate RK tableau on its registered grid."""
    bind = item["binding"]
    saved, packet, models, proof = predict.load(folder, bind["selection"])
    primary = saved["primary"]
    if (
        primary is None
        or packet["public"] != bind["public"]
        or not designs
        or len(designs) != len(receipts)
        or any(
            r.get("fallback") is not False
            or r["model"] != content_hash(primary)
            or r["design"] != content_hash(design)
            for design, r in zip(designs, receipts, strict=True)
        )
    ):
        raise ValueError("Require a complete primary-only batch for equation review")
    record = models[packet["order"][0]]
    team, graph = predict.bind(record, primary, proof, designs)
    if graph != saved["graph"]:
        raise ValueError("Reconstructed graph differs")
    names = bind["names"]
    eq = audit._equations(team.law, primary, designs)
    eq["short"] = readable.shorten(eq)
    scales = {k: item["scales"][names[k]] for k in team.law.targets}
    other = replay.alternative(team.law, primary["model"], primary["parts"])
    gaps = [
        _compare(curve, r["predicted"], team.law.targets, scales)
        for curve, r in zip(other, receipts, strict=True)
    ]
    return {
        "public": bind["public"],
        "selection": bind["selection"],
        "model": content_hash(primary),
        "choice": primary["choice"],
        "parts": primary["parts"],
        "equations": public_view._names(eq, names, expressions=True),
        "alternate_gap_sd": gaps,
        "grid_gap_sd": [r["gap"] for r in receipts],
    }


def verify(root: Path, pins: dict, out: Path) -> dict:
    """Verify input-only identities before using any equation checkpoint."""
    model = root / "method"
    method = freeze.load(model, pins["method"])
    public = ids.read(root / "intake/public/requests.json", pins["request"])
    issued = ids.read(root / "issued/predictions.json", pins["predictions"])
    if public["split"] != "val":
        raise ValueError("Expected a validation request")
    issue.validate(method, public, issued)
    designs = requests.schedules(method, public)
    with _lock(out), TemporaryDirectory(dir=out) as scratch:
        plan = ids.write(
            out / "plan.json",
            {
                "implementation": ids.sha(Path(__file__)),
                **{k: pins[k] for k in ("method", "request", "predictions")},
            },
        )
        detached.unpack(model / "MODELS.zip", Path(scratch), method["manifest"])
        cases = {}
        for name, item in method["tasks"].items():
            tag = item["binding"]["public"]
            records = issued["predictions"][tag]
            case = locks.stage(
                out,
                tag,
                plan[ids.DIGEST],
                lambda v=item, t=tag, rows=records: _check(
                    Path(scratch) / t, v, designs[t], rows
                ),
            )
            if (
                case["model"] != records[0]["model"]
                or case["public"] != tag
                or case["selection"] != item["binding"]["selection"]
                or len(case["alternate_gap_sd"]) != len(records)
            ):
                raise ValueError("Reassigned equation review")
            cases[name] = case
    return cases
