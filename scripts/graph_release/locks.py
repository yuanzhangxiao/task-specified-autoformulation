"""Content-addressed stages with deterministic JSON round trips."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from autoformalism.fitting.public_fitting import _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash


def plain(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def revision(*names: str) -> dict[str, str]:
    base = Path(__file__).parent
    return {
        n: content_hash((base / (n + ".py")).read_text())
        for n in ("__init__", "locks", *names)
    }


def pin(root: Path, configuration: dict, implementation: dict) -> str:
    """Bind arguments, input content hashes, code and the numerical environment."""
    plan = plain(
        {
            "config": configuration,
            "code": implementation,
            "source": _source_identity(),
            "runtime": _runtime(),
            "training_only": True,
        }
    )
    return sealed_write(root / "plan.json", plan)["artifact_sha256"]


def stage(root: Path, name: str, parent: str, run: Callable[[], dict]) -> dict:
    """Read a verified stage if present. The caller holds the output directory lock."""
    path = root / (name + ".json")
    if path.exists():
        saved = sealed_read(path)
        if saved["plan"] != parent:
            raise ValueError(f"Checkpoint plan differs for {name}")
    else:
        saved = sealed_write(path, {"plan": parent, "value": plain(run())})
    return saved["value"]
