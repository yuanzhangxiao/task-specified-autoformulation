"""Check every formula reassignment, without another call or choosing a donor."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.curve_families import positive
from scripts.graph_release import locks
from scripts.shape_screen.review import summary

from . import forecast, selection, transfer

ARMS = ("catalog", "surface")
POLICIES = ("combined", "proposed")


def assignment(matrix: np.ndarray) -> dict:
    """Exact moments of the mean cost under a uniformly random permutation."""
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or len(matrix) < 2
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("A finite square error matrix is required")
    n = len(matrix)
    double = matrix - matrix.mean(0) - matrix.mean(1, keepdims=True) + matrix.mean()
    own = matrix.diagonal()
    others = np.array([row[np.arange(n) != i].mean() for i, row in enumerate(matrix)])
    return {
        "own": float(own.mean()),
        "others": float(others.mean()),
        "delta": float(np.mean(own - others)),
        "differences": (own - others).tolist(),
        "random_mean": float(matrix.mean()),
        "random_sd": float(np.linalg.norm(double) / n / np.sqrt(n - 1)),
        "matrix": matrix.tolist(),
    }


def _fit(box, forms):
    fit = selection.fit(box, forms)
    return {
        f"{a}_{kind}": fit["arms"][f"{a}_{kind}"]["exhaustive"]
        for a in ARMS
        for kind in POLICIES
    }


def _recipient(job):
    root, pin, i, block = job
    box = transfer.training(i)
    key = content_hash([pin, i, box])
    result = {}
    for j, draw in block.items():
        for donor, sample in enumerate(draw["subjects"]):
            forms = {a: sample[a]["forms"] for a in ARMS}
            ref = f"r{j}-{i:02d}-{donor:02d}"
            subkey = content_hash([key, ref, forms])
            folder = root / f"recipient-{i:02d}"
            with _lock(folder):
                locks.stage(folder, ref, subkey, partial(_fit, box, forms))
                result[ref] = sealed_read(folder / (ref + ".json"))["artifact_sha256"]
        print("recipient", i, "round", j, flush=True)
    return result


def identity():
    return {
        "selection": selection.identity(),
        "files": {
            p.name: content_hash(p.read_text())
            for p in (Path(__file__), Path(forecast.__file__))
        },
    }


def fit_all(root: Path, workers: int):
    """Apply a fixed list of candidate families on each recipient, from scratch."""
    previous, _ = summary(root, "selection")
    block = selection.batches(root)
    path = root / "exchange"
    if sealed_read(root / "selection" / "plan.json")["config"][
        "batches"
    ] != locks.plain(block):
        raise ValueError("Different proposal receipts")
    with _lock(path):
        pin = locks.pin(path, {"selection": previous["artifact_sha256"]}, identity())
        items = [(path, pin, i, block) for i in range(transfer.N)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records = {
                tag: h
                for data in pool.map(_recipient, items)
                for tag, h in data.items()
            }
        if len(records) != len(transfer.SHIFTS) * transfer.N**2:
            raise ValueError("Incomplete transfer matrix")
        return sealed_write(path / "summary.json", {"plan": pin, "cases": records})


def _evaluate(root, i, index):
    events, _ = transfer.simulate(i, transfer.FRESH, forecast.EVENTS)
    scale = transfer.training(i)["scale"]
    result = {}
    for j in range(len(transfer.SHIFTS)):
        for donor in range(transfer.N):
            tag = f"r{j}-{i:02d}-{donor:02d}"
            fit = sealed_read(
                root / "exchange" / f"recipient-{i:02d}" / (tag + ".json")
            )
            if fit["artifact_sha256"] != index["cases"][tag]:
                raise ValueError("Different reassignment model")
            result[tag] = {
                k: positive.score(item["model"], events, scale)
                for k, item in fit["value"].items()
            }
    return result


def collect(root: Path):
    """Check original scores with the same recipient and the cyclic donor."""
    index, cfg = summary(root, "exchange")
    selected, _ = summary(root, "selection")
    actual, setup = summary(root, "forecast")
    code = identity()
    if (
        cfg["selection"] != selected["artifact_sha256"]
        or setup["study"] != cfg["selection"]
        or sealed_read(root / "exchange" / "plan.json")["code"] != code
    ):
        raise ValueError("Unmatched selection, exchange or solver")
    folder = root / "specificity"
    matrices = {
        f"{a}_{p}": np.zeros((len(transfer.SHIFTS), transfer.N, transfer.N))
        for a in ARMS
        for p in POLICIES
    }
    with _lock(folder):
        pin = locks.pin(
            folder,
            {"exchange": index["artifact_sha256"], "scores": actual["artifact_sha256"]},
            code,
        )
        for i in range(transfer.N):
            values = locks.stage(
                folder, f"law-{i:02d}", pin, partial(_evaluate, root, i, index)
            )
            for j, case in enumerate(actual["cases"][i]["rows"]):
                for key, data in matrices.items():
                    for donor in range(transfer.N):
                        data[j, i, donor] = values[f"r{j}-{i:02d}-{donor:02d}"][key]
                    if not np.isclose(
                        data[j, i, i],
                        case["arms"][key]["exhaustive"]["fresh"],
                        rtol=1e-7,
                        atol=1e-10,
                    ):
                        raise ValueError("Own proposal changed during reassignment")
                    if key.startswith("surface"):
                        other = key.replace("surface", "reassigned")
                        if not np.isclose(
                            data[j, i, i - 1],
                            case["arms"][other]["exhaustive"]["fresh"],
                            rtol=1e-7,
                            atol=1e-10,
                        ):
                            raise ValueError("Cyclic check failed")
        for policy in POLICIES:
            matrices["difference_" + policy] = (
                matrices["surface_" + policy] - matrices["catalog_" + policy]
            )
        report = {
            k: assignment(v.mean(0)) | {"by_round": [assignment(d)["delta"] for d in v]}
            for k, v in matrices.items()
        }
        return sealed_write(folder / "summary.json", {"plan": pin, "rows": report})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    fit_all(args.root, args.workers)
    print(collect(args.root)["artifact_sha256"])
