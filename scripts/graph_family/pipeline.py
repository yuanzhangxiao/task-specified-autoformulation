"""Optional command comparison, complete training fit and blind prediction."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release
from scripts.orion_grouped import cold

from . import choice, prefix, train


def identity():
    return {
        "prefix": prefix.identity(),
        "files": {
            p.name: content_hash(p.read_text())
            for p in [
                Path(__file__),
                Path(choice.__file__),
                Path(choice.evaluate.__file__),
            ]
        },
    }


def _fit(root: Path, packet: Path, mode: str, workers: int):
    path = root / mode
    issued = root / (mode + "-issued")
    train.fit(path, packet, mode, workers, {})
    prefix.issue(issued, packet, path, None, workers)
    return path, issued, None


def fit(root: Path, packet: Path, workers: int, compare: bool):
    """The optional arm can select a model. It never imposes a loss threshold."""
    cold.separate(root, [packet])
    text, rows = release.packet(packet)
    with _lock(root):
        code = identity()
        pin = locks.pin(
            root, {"public": content_hash([text, rows]), "compare": compare}, code
        )
        full = _fit(root, packet, "all", workers)
        internal = _fit(root, packet, "omissions", workers) if compare else None
        selected = choice.decide(packet, root / "review", full, internal)
        if identity() != code:
            raise ValueError("Changed source")
        return sealed_write(
            root / "complete.json",
            {"plan": pin, "decision": selected["artifact_sha256"]},
        )


def freeze(root: Path, packet: Path, full: Path, inner: Path | None, workers: int):
    """Same selection from exact, already completed training runs."""
    cold.separate(root, [packet, full, *([inner] if inner else [])])
    prefix.issue(root / "all-issued", packet, full, None, workers)
    internal = None
    if inner is not None:
        prefix.issue(root / "omissions-issued", packet, inner, None, workers)
        internal = inner, root / "omissions-issued", None
    return choice.decide(
        packet, root / "review", (full, root / "all-issued", None), internal
    )


def issue(root: Path, decision: Path, requests: list, comparison: str, workers: int):
    """Use the same choice for a batch of commands without accessing outcomes."""
    cold.separate(root, [decision])
    approved = sealed_read(decision)
    if not isinstance(requests, list) or not requests:
        raise ValueError("Expected one or more input-only requests")
    which = approved["choices"][comparison]["selected"]
    graph = approved["models"][comparison][which]
    with _lock(root):
        key = locks.pin(
            root,
            {
                "decision": approved["artifact_sha256"],
                "comparison": comparison,
                "schedules": content_hash(requests),
            },
            identity(),
        )
        jobs = {
            i: (root / str(i), key, graph, {str(i): r}) for i, r in enumerate(requests)
        }
        issued = train.execute(prefix.batch, jobs, workers)
        return sealed_write(
            root / "issued.json",
            {
                "plan": key,
                "choice": which,
                "model": content_hash(graph),
                "predictions": [issued[i][str(i)] for i in range(len(requests))],
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("fit", "freeze", "predict"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, required=True)
        p.add_argument("--workers", type=int, default=1)
        if name == "predict":
            p.add_argument("requests", type=Path)
            p.add_argument("--decision", type=Path, required=True)
            p.add_argument(
                "--choice", choices=["fixed_budget", "depth"], default="fixed_budget"
            )
        else:
            p.add_argument("packet", type=Path)
            if name == "fit":
                p.add_argument("--compare-commands", action="store_true")
            else:
                p.add_argument("--full", type=Path, required=True)
                p.add_argument("--internal", type=Path)
    a = parser.parse_args()
    if a.cmd == "fit":
        out = fit(a.root, a.packet, a.workers, a.compare_commands)
    elif a.cmd == "freeze":
        out = freeze(a.root, a.packet, a.full, a.internal, a.workers)
    else:
        out = issue(
            a.root, a.decision, release.read_json(a.requests), a.choice, a.workers
        )
    print(out["artifact_sha256"])


if __name__ == "__main__":
    main()
