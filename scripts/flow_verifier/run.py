"""Run a paired training-only verifier replay. No fitting or proposal calls."""

from __future__ import annotations

import argparse
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import casadi
import numpy

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import corpus, replay

PROTOCOL = ids.PROJECT / "docs/PHASE_C_FLOW_VERIFIER_PLAN.md"
SOURCES = (
    "actors",
    "clamp",
    "corpus",
    "features",
    "language",
    "process",
    "quantities",
    "replay",
    "response",
    "run",
    "verify",
)
INHERITED = (
    "effect_verifier",
    "feedback_paths",
    "graph_release",
    "hypothesis_selection",
    "joint_construction",
    "mechanism_effects",
    "mechanism_scope",
    "controlled_recovery",
    "independent_verifier",
    "process_evidence",
)


def method() -> dict:
    code = Path(__file__).resolve().parent
    files = [code / (name + ".py") for name in SOURCES]
    for dep in INHERITED:
        files.extend((code.parent / dep).glob("*.py"))
    return {
        "sources": {str(p.relative_to(code.parent)): ids.sha(p) for p in sorted(files)},
        "study": ids.sha(PROTOCOL),
        "public": corpus.provenance(),
        "versions": [platform.python_version(), casadi.__version__, numpy.__version__],
        "held_out_events": 0,
        "proposal_calls": 0,
        "fits_added": 0,
    }


def one(args):
    j, base, folder, pin, calibration, verify = args
    ticket = j.parent(pin)
    name = j.name
    path = folder / (name + ".json")
    try:
        if verify:
            if not path.is_file():
                raise ValueError("Missing checkpoint")
            again = replay.evaluate(j, base, calibration, masked=True)
            ids.read(path, ids.content_hash({"plan": ticket, "value": again}))
        else:
            locks.stage(
                folder, name, ticket, lambda: replay.evaluate(j, base, calibration)
            )
    except Exception as exc:
        raise ValueError(f"Verification failed at {name}") from exc
    return name, ids.sha(path)


def run(base: Path, dest: Path, workers: int, *, verify=False) -> str:
    """The checkpoint unit is one unchanged comparison pool."""
    if workers < 1:
        raise ValueError("Need a worker")
    spec = method()
    with _lock(dest):
        print("Reading the signed design and training receipts", flush=True)
        inputs = corpus.Inputs.load(base)
        calibration = corpus.calibration(inputs)
        print("Calibration", calibration, flush=True)
        folder = dest / "pools"
        config = {
            "engine": spec,
            "calibration": calibration,
            "jobs": sorted(inputs.jobs),
        }
        pin = ids.write(dest / "method.json", config)[ids.DIGEST]
        work = [
            (j, inputs.source.root, folder, pin, calibration, verify)
            for k, j in sorted(inputs.jobs.items(), reverse=verify)
        ]
        manifest = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for key, digest in pool.map(one, work):
                manifest[key] = digest
                print(len(manifest), len(work), key, flush=True)
        if spec != method() or set(manifest) != set(inputs.jobs):
            raise ValueError("Verification inputs changed")
        receipt = ids.write(dest / "index.json", {"method": pin, "pools": manifest})[
            ids.DIGEST
        ]
        if verify:
            ids.write(
                dest / "repeated.json",
                {
                    "index": receipt,
                    "masked": len(work),
                    "reverse_order": True,
                },
            )
        return receipt


def load(dest: Path, pin: str, *, require_repeat=True) -> tuple[dict, dict]:
    index = ids.read(dest / "index.json", pin)
    config = ids.read(dest / "method.json", index["method"])
    if config["engine"] != method() or config["jobs"] != sorted(index["pools"]):
        raise ValueError("Different experiment")
    if require_repeat:
        ids.read(
            dest / "repeated.json",
            ids.content_hash(
                {
                    "index": pin,
                    "masked": len(index["pools"]),
                    "reverse_order": True,
                }
            ),
        )
    out = {}
    for key, digest in index["pools"].items():
        path = dest / "pools" / (key + ".json")
        if path.is_symlink() or ids.sha(path) != digest:
            raise ValueError("Unrecognized pool")
        # The manifest commits to the exact serialized receipt.
        out[key] = sealed_read(path)["value"]
    return config, out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--verify", action="store_true")
    print(run(**vars(cli.parse_args())), flush=True)
