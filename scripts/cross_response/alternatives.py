"""Return an optional level-preserving alternative alongside the main response fit.

The command consumes one public task directory. It includes the exact-preservation
experiment, keeps that result unchanged and never selects on omitted observations.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release

from . import (
    api,
    audit,
    isolation,
    measure,
    pair_levels,
    policy,
    rate_levels,
    structure,
    timing,
)


def verify(original: dict, model: dict, rows: list[dict], witness: dict) -> dict:
    """Recompute all exclusions, both event losses and protected predictions."""
    prior, curves = audit.baseline(original, rows)
    if not witness or witness != next(iter(measure.priorities(prior)), None):
        raise ValueError("Mismatched automatic diagnostic")
    prior["curves"] = list(curves.values())
    target = witness["target"]
    allowed = structure.isolated(original, rows, target)
    if not isolation.unchanged_except(original, model, allowed):
        raise ValueError("Changed equations or protected parameters")
    checks = audit.assess(model, rows, original, prior, witness)
    if (
        not checks["eligible"]
        or not isolation.verify(original, model, checks, target)["passed"]
    ):
        raise ValueError("Failed independent response audit")
    after, _ = audit.baseline(model, rows)
    events = [witness[k] for k in ("on", "off")]
    before = [prior["events"][i][target] for i in events]
    values = [after["events"][i][target] for i in events]
    if any(x > y + rate_levels.EPS for x, y in zip(values, before, strict=True)):
        raise ValueError("Individual error increased")
    return {
        "model": model,
        "events": events,
        "original_losses": before,
        "losses": values,
        "audit": checks,
    }


def _compare(folder: Path, pin: str, m: dict, rows: list[dict], parent: dict):
    seed = m["chosen_model"]
    if parent["route"] == "abstain" or not seed:
        return {"level_status": "no_prior_repair", "alternative": None}
    original = parent["payload"]["choice"]["model"]
    if seed["spec"] != original["spec"]:
        return {"level_status": "different_equations", "alternative": None}
    witness = m["witness"]
    start = {"id": m["choice"], "model": seed, "audit": m["repair_statistics"]}
    step = locks.stage(
        folder,
        "affine",
        pin,
        lambda: pair_levels.inspect(original, start, rows, witness),
    )
    # The affine problem can be unresolved. No optimizer status ever overrides
    # the original admission tests or a numerical disagreement.
    path = {"affine": step["status"]}
    if step["status"] == "matrix_replay_disagreement":
        return path | {"level_status": "review_numerics", "alternative": None}
    if rate_levels.needed(step):
        step = locks.stage(
            folder,
            "rates",
            pin,
            lambda: rate_levels._one(
                original, seed, rows, witness, policy.LIMIT, "original"
            ),
        )
        path["rates"] = step["status"]
    if step["status"] == "already_preserved":
        verify(original, seed, rows, witness)
        return path | {"level_status": "already_preserved", "alternative": None}
    if step["status"] != "replayed_alternative":
        return path | {"level_status": "unresolved", "alternative": None}
    checked = verify(original, step["model"], rows, witness)
    return path | {"level_status": "optional_alternative", "alternative": checked}


def fit(root: Path, public: Path) -> dict:
    """Start from scratch or reuse the verified exact fit in this same directory."""
    public = public.resolve(strict=True)
    candidate = api.fit(root, public, mode="exact")
    folder = root / "levels"
    with _lock(folder):
        prompt, rows = release.packet(public)
        name = public.name
        parent = sealed_read(root / "basis" / name / "fit" / "export.json")
        if (
            candidate["config"]["public"] != content_hash([prompt, rows])
            or parent["artifact_sha256"] != candidate["parent"]
            or parent["route"] != candidate["registered_route"]
        ):
            raise ValueError("Different public task or original fit")
        code = {
            "solver": timing.implementation(),
            "files": {
                p.name: content_hash(p.read_text())
                for p in (
                    Path(__file__),
                    Path(pair_levels.__file__),
                    Path(rate_levels.__file__),
                )
            },
        }
        pin = locks.pin(folder, {"exact": candidate["artifact_sha256"]}, code)
        detail = _compare(folder, pin, candidate, rows, parent)
        return sealed_write(
            folder / "result.json",
            locks.plain(
                {
                    "plan": pin,
                    "exact": candidate["artifact_sha256"],
                    "training_only": True,
                    "registered_route": parent["route"],
                    "registered_reason": parent["reason"],
                    "action": candidate["action"],
                    "choice": candidate["choice"],
                    **detail,
                }
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--public", type=Path, required=True)
    args = cli.parse_args()
    result = fit(args.root, args.public)
    print(
        result["registered_route"],
        result["action"],
        result["level_status"],
        result["artifact_sha256"],
    )
