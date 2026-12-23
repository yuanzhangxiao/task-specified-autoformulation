"""Immutable study inputs and per-stage commitments, without reading any outcomes."""

from __future__ import annotations

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from autoformalism.llm.staged_topology import atomic_json
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.graph_release.release import read_json

HERE = Path(__file__).resolve().parent
FILE = HERE.parents[1] / "configs" / "phase_c_ordered_assessment_v1.json"
SETTINGS = "65122a4f1d884dedbba03f7d4be56d99898baa156f8d5901f2110cb7a259e724"


def read(path: Path, digest: str):
    """Require a trusted raw digest, including for external public inputs."""
    if ids.sha(path) != digest:
        raise ValueError(f"Changed release at {path.name}")
    return read_json(path)


def settings() -> dict:
    return read(FILE, SETTINGS)


def bind(root: Path, options: dict, *files: str) -> str:
    scripts = (
        "__init__",
        "assessment",
        "geometry",
        "bank",
        "ordered",
        "predictive",
        "storage",
        *files,
    )
    local = {f: ids.sha(HERE / (f + ".py")) for f in scripts}
    deps = locks.revision("bayes", "rank", "topology", "release")
    return locks.pin(
        root,
        {"study": settings(), "options": options},
        {"local": local, "graph": deps, "identity": ids.sha(Path(ids.__file__))},
    )


def array_digest(a: np.ndarray) -> str:
    data = np.ascontiguousarray(a, dtype="<f8")
    return hashlib.sha256(str(data.shape).encode() + data.tobytes()).hexdigest()


def stream(config: dict, *args) -> np.random.Generator:
    """Use only predeclared exogenous identifiers. Never seed from responses."""
    return np.random.default_rng(int(content_hash([config["seed"], *args]), 16))


def parallel(fn, args, workers: int) -> list:
    if not 1 <= workers <= 16:
        raise ValueError("Choose 1-16 workers")
    if workers == 1:
        return list(map(fn, args))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(fn, args))


def export(path: Path, payload: dict) -> str:
    """Export a separate raw file in an external reader's schema exactly once."""
    if path.is_symlink():
        raise ValueError("Linked export")
    if not path.exists():
        atomic_json(path, payload)
    if content_hash(read_json(path)) != content_hash(payload):
        raise ValueError("Different export")
    return ids.sha(path)
