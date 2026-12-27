"""Fit the same generic probes to the sealed public packets, in isolated workers."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from scripts.feedback_paths import fit
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import probes, training

DESIGN = "a312a069c70d79aae8c50ac61bd8c71434beab0a38f7867cce4d1f945a06c021"


def design(root: Path, digest: str = DESIGN) -> dict:
    path = root / "design.json"
    if ids.sha(path) != digest:
        raise ValueError("Unrecognized training index")
    records = read_seal(path)["packets"]
    if not records or {d.name for d in (root / "packets").iterdir()} != set(records):
        raise ValueError("Incomplete public panel")
    return records


def code() -> dict:
    scripts = Path(__file__).resolve().parents[1]
    paths = [
        Path(__file__).resolve(),
        Path(probes.__file__).resolve(),
        Path(training.__file__).resolve(),
        Path(locks.__file__).resolve(),
    ]
    for module in ("feedback_paths", "graph_release"):
        paths.extend((scripts / module).glob("*.py"))
    return {str(p.relative_to(scripts)): ids.sha(p) for p in sorted(paths)}


def plan(root: Path, digest: str) -> str:
    return locks.pin(
        root,
        {
            "design": digest,
            "modes": list(probes.MODES),
            "starts": [0, 1],
            "budget": fit.LIMIT,
        },
        code(),
    )


def run(args: tuple[Path, Path, dict, str]) -> tuple[str, str]:
    """Only a packet, file identities and plan digest are supplied to each worker."""
    src, dest, files, pin = args
    if {p.name: ids.sha(p) for p in src.iterdir()} != files:
        raise ValueError("Changed training files")
    with _lock(dest):
        t = training.receive(src)
        inputs = ids.content_hash({"packet": files, "method": pin})
        roster = locks.plain(probes.roster(t))
        book = ids.write(dest / "roster.json", {"inputs": inputs, "roster": roster})
        results = {}
        for name, o in sorted(roster.items()):
            slot = ids.content_hash([book[ids.DIGEST], name])
            value = locks.stage(dest, name, slot, lambda o=o: probes.trial(t, o))
            results[name] = ids.content_hash(value)
        obj = ids.write(
            dest / "receipts.json", {"roster": book[ids.DIGEST], "fits": results}
        )
    return src.name, obj[ids.DIGEST]


def restore(src: Path, dest: Path, digest: str, pin: str) -> dict:
    """Require the enclosing receipt and every local trial to agree."""
    receipt = ids.read(dest / "receipts.json", digest)
    book = ids.read(dest / "roster.json", receipt["roster"])
    files = {p.name: ids.sha(p) for p in src.iterdir()}
    if (
        book["inputs"] != ids.content_hash({"packet": files, "method": pin})
        or book["roster"].keys() != receipt["fits"].keys()
    ):
        raise ValueError("Stale fitting panel")
    pool = {}
    for name, o in sorted(book["roster"].items()):
        slot = ids.content_hash([book[ids.DIGEST], name])
        result = locks.stage(dest, name, slot, missing)
        if ids.content_hash(result) != receipt["fits"][name]:
            raise ValueError("Changed fit")
        pool[name] = {"result": result, "option": o}
    return pool


def missing():
    raise ValueError("Incomplete slot")


def campaign(root: Path, workers: int, digest: str = DESIGN) -> str:
    records = design(root, digest)
    dest = root / "fits"
    with _lock(dest):
        ticket = plan(dest, digest)
        work = [
            (root / "packets" / k, dest / k, r["files"], ticket)
            for k, r in sorted(records.items())
        ]
        index = {}
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for token, seal in ex.map(run, work):
                index[token] = seal
                print(len(index), "/", len(work), token, flush=True)
        return ids.write(dest / "index.json", {"plan": ticket, "results": index})[
            ids.DIGEST
        ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--design", default=DESIGN)
    args = p.parse_args()
    print("Fit receipts", campaign(args.root, args.workers, args.design))
