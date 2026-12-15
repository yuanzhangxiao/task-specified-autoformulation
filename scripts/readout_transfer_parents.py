"""Run the two-peak challenge on both eligible non-D33 fitting lineages."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from mmap import ACCESS_READ, mmap
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import polish_double_peak as fine
from scripts import probe_local_peak as upstream
from scripts import run_automatic_construction as public
from scripts import run_double_peak as f
from scripts import run_feature_refit as previous

ROOT = Path("output/orion-readout-parents-20261214")
PANEL = Path("output/input-revision-folds-20261212/t2-easy-D.json")
DIGEST = "06c349f07a9f11305a843278e90b53a264f818bffeeb5f9e0d91a723b8200f4d"
PARENTS = ("D32", "D35")
FAMILY = "meal3"


def _subset(packet: dict, path: Path) -> list[dict]:
    """Decode only the named training objects and authenticate the assembled rows."""
    rows = []
    with path.open("rb") as fp, mmap(fp.fileno(), 0, access=ACCESS_READ) as source:
        for name in packet["fit_ids"]:
            marker = b'\n        "trajectory_id": "' + name.encode() + b'"\n      }'
            end = source.find(marker)
            start = source.rfind(b"\n      {\n", 0, end)
            if start < 0 or end < 0 or source.find(marker, end + 1) >= 0:
                raise ValueError("Expected a unique training object")
            row = json.loads(source[start : end + len(marker)])
            row["inputs"] = row.pop("external_inputs")
            row["covariates"] = row.pop("fixed_covariates")
            rows.append(row)
    if f.content_hash(rows) != packet["fit_data_sha256"]:
        raise ValueError("Different training subset")
    return rows


def inputs() -> dict:
    """Use the same retained and slower two-peak initializations as the pilot."""
    packet = f.sealed_read(PANEL)
    if packet["artifact_sha256"] != DIGEST:
        raise ValueError("Different training panel")
    rows = _subset(packet, public.PUBLIC / public.TASKS[packet["task"]] / "train.json")
    contract = packet["contract"] | {
        "required_inputs": packet["contract"]["external_inputs"]
    }
    fitted = upstream.source.runner.support._fits(upstream.source.ROOT, upstream.FROZEN)
    manifest = f.sealed_read(upstream.ROOT / "search.json")
    if manifest["artifact_sha256"] != previous.SEARCH:
        raise ValueError("Changed initialization source")
    cases = {}
    for name in PARENTS:
        label = "t2-easy-D-" + name[1:]
        key = "cold-" + label
        item = next(r for r in packet["candidates"] if r["id"] == label)
        item = item | {
            "task": packet["task"],
            "panel": PANEL.stem,
            "start": "cold",
            "pairs": packet["nominations"][item["parent_id"]]["pairs"],
        }
        prior = fitted[key]
        if (
            not prior["feedback"]["stable"]
            or prior["selected"] != "continued"
            or prior["fit_ids"] != packet["fit_ids"]
            or item["form"] != "filtered"
        ):
            raise ValueError("Unqualified transfer parent")
        slow = previous.receipt(upstream.ROOT, manifest, key + "-slower-0.1")[
            "parameters"
        ]
        base = prior["fit"]["parameters"]
        if set(base) != set(slow) or base == slow:
            raise ValueError("Different start coordinates")
        cases[name] = (
            ((contract, item, rows), prior),
            {"retained": base, "slower": slow},
        )
    return cases


def controls(model, family, start, params):
    """Preserve the two-gain coordinates and use 25 for a lone filtered gain."""
    initial = dict(params)
    first = start == f.STARTS[0]
    if family not in ("control", "interaction"):
        initial.update(
            fastRate=-np.log(7 if first else 11), slowRate=-np.log(20 if first else 35)
        )
        if not first:
            initial.update(
                auto1b0=0.25,
                auto1b1=0.0,
                auto1a=-0.72,
                shapeGain0=1.5,
                shapeGain1=1.8,
                shapeGain2=1.0,
                shapeGain3=0.4,
            )
    rate = model.names.index("auto1r")
    keys = [key for key in model.names if key.startswith("revisionGain")]
    if keys not in (["revisionGain0"], ["revisionGain0", "revisionGain1"]):
        raise ValueError("Unexpected gain coordinates")
    gains = [model.names.index(k) for k in keys]
    active = model.active
    if len(active) != len(model.e.keys):
        raise ValueError("Expected all parameters free")
    x = model.e.vector(initial)
    k = np.exp(x[rate]) / np.sqrt(300.0)
    x[gains] /= k
    if not first:
        x[gains] = (22.0, 25.0)[-len(keys) :]
    x[rate] = np.log(np.sqrt(300.0) / (3.0 if first else 10.0))
    low = np.full(len(x), -15.0)
    high = -low
    for i, key in enumerate(model.names):
        if key.startswith("revisionGain"):
            low[i], high[i] = 0.0, 200.0
        elif key == "revisionLogRate":
            low[i], high[i] = -np.log(300.0), 0.0
        elif key == "fastRate":
            low[i], high[i] = -np.log(60.0), -np.log(1.0)
        elif key == "slowRate":
            low[i], high[i] = -np.log(150.0), -np.log(4.0)
        elif key.startswith("shapeGain") and family != "interaction":
            low[i] = 0.0
        elif key in ("auto1r", "auto0r", "autoM0r"):
            low[i], high[i] = (
                -5.0,
                np.log(np.sqrt(300.0) * (2 if key == "auto1r" else 0.5)),
            )
    return x, low, high, rate, gains


def _job(args):
    root, plan, name, start, case, params = args
    label = f"{name}-{start}"
    child = f.dp.edit(case, FAMILY)
    # Workers have private module state. Keep the hashed legacy pilot unchanged.
    with patch.object(f, "controls", controls):
        shot = f.checkpoint(
            root / "fits",
            label,
            f.content_hash([plan, label]),
            partial(f.trial, child, params, FAMILY, start),
        )
        print(label, "screen", shot["calls"], shot["stop"], flush=True)
        result = f.checkpoint(
            root / "continuations",
            label,
            f.content_hash([plan, label, shot]),
            partial(fine.polish, child, FAMILY, shot["parameters"]),
        )
    print(
        label, "polish", result["calls"], result["success"], result["stop"], flush=True
    )
    return name, start, result


def _plan(cases):
    code = f.identity() | {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path(fine.__file__))
    }
    return {
        "code": code,
        "source": DIGEST,
        "cases": f.content_hash(cases),
        "family": FAMILY,
        "starts": list(f.STARTS),
        "limit": [f.LIMIT, fine.LIMIT],
    }


def run(root: Path = ROOT, workers: int = 2):
    """Seal both stages per parent and start, including unsuccessful attempts."""
    if not 1 <= workers <= 4:
        raise ValueError("Expected one to four workers")
    cases = inputs()
    with f._lock(root):
        plan = f.sealed_write(root / "plan.json", _plan(cases))
        digest = plan["artifact_sha256"]
        jobs = [
            (root, digest, name, start, case, params)
            for name, (case, starts) in cases.items()
            for start, params in starts.items()
        ]
        results = {k: {} for k in PARENTS}
        with ProcessPoolExecutor(workers) as pool:
            for name, start, result in pool.map(_job, jobs):
                results[name][start] = result
        if _plan(cases)["code"] != plan["code"]:
            raise ValueError("Changed pilot code")
        return f.sealed_write(
            root / "summary.json", {"plan": digest, "results": results}
        )


def load(root: Path = ROOT) -> dict:
    """Return authenticated terminal shots indexed by parent and start."""
    plan = f.sealed_read(root / "plan.json")
    report = f.sealed_read(root / "summary.json")
    digest = plan["artifact_sha256"]
    if (
        plan != _plan(inputs()) | {"artifact_sha256": digest}
        or report["plan"] != digest
    ):
        raise ValueError("Changed upstream identity")
    for name in PARENTS:
        for start in f.STARTS:
            label = f"{name}-{start}"
            shot = f.sealed_read(root / "fits" / f"{label}.json")
            trial = f.sealed_read(root / "continuations" / f"{label}.json")
            if (
                shot["upstream"] != f.content_hash([digest, label])
                or trial["upstream"] != f.content_hash([digest, label, shot["result"]])
                or trial["result"] != report["results"][name][start]
            ):
                raise ValueError("Different source stage")
    return report["results"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
