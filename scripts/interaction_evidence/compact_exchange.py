"""Reassign sealed compact proposals to test whether the pairing mattered."""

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

from . import compact, compact_eval, forecast, selection, specificity, transfer

ARMS = ("plain", "guided", "fixed")


def _identity():
    return {
        p.name: content_hash(p.read_text())
        for p in (Path(__file__), Path(specificity.__file__))
    }


def _solve(box, forms):
    fit = selection.fit(box, forms)
    return {a: fit["arms"][a + "_combined"]["exhaustive"] for a in ARMS}


def _row(job):
    path, group, i, pin, items = job
    box = compact.examples(group).training(i)
    if content_hash(box) != items[f"case-{i:02d}"]["hash"]:
        raise ValueError("Changed recipient training data")
    output = []
    folder = path / f"row-{i:02d}"
    with _lock(folder):
        for j in range(transfer.N):
            packet = items[f"case-{j:02d}"]["answers"]
            forms = {k: packet[k]["forms"] for k in ARMS}
            label = f"set-{j:02d}"
            locks.stage(
                folder,
                label,
                content_hash([pin, i, j, forms]),
                partial(_solve, box, forms),
            )
            output.append(sealed_read(folder / (label + ".json"))["artifact_sha256"])
    print("recipient", i, flush=True)
    return output


def _score(i, group, path, receipts):
    gen = compact.examples(group)
    events, _ = gen.simulate(i, gen.FRESH, forecast.EVENTS)
    scale = gen.training(i)["scale"]
    row = {k: [] for k in ARMS}
    for j, digest in enumerate(receipts):
        item = sealed_read(path / f"row-{i:02d}" / f"set-{j:02d}.json")
        if item["artifact_sha256"] != digest:
            raise ValueError("Changed donor fit")
        for k in ARMS:
            row[k].append(positive.score(item["value"][k]["model"], events, scale))
    return row


def compare(rows, cases):
    """Only original training choices may define the diagonal for this check."""
    matrix = {}
    n = len(cases)
    for k in ARMS:
        a = np.array([r[k] for r in rows])
        check = [
            cases[f"case-{i:02d}"]["arms"][k + "_combined"]["exhaustive"]["fresh"]
            for i in range(n)
        ]
        if a.shape != (n, n) or not np.allclose(
            a.diagonal(), check, rtol=1e-7, atol=1e-10
        ):
            raise ValueError("Original compact selections not reproduced")
        matrix[k] = a
    matrix["difference"] = matrix["guided"] - matrix["plain"]
    return {k: specificity.assignment(a) for k, a in matrix.items()}


def run(root: Path, group: str, workers: int):
    """Fit the complete square first. Score it without choosing a donor or pooling."""
    compact.examples(group)
    folder = root / group
    primary, cfg = summary(folder, "fit")
    code = compact_eval.identity()
    if (
        cfg["group"] != group
        or len(cfg["cases"]) != transfer.N
        or sealed_read(folder / "fit" / "plan.json")["code"] != code
    ):
        raise ValueError("Original training configuration changed")
    path = folder / "exchange"
    with _lock(path):
        pin = locks.pin(path, {"fit": primary["artifact_sha256"]}, _identity())
        tasks = [(path, group, i, pin, cfg["cases"]) for i in range(transfer.N)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(_row, tasks))
        if len(records) != transfer.N or any(len(r) != transfer.N for r in records):
            raise ValueError("Incomplete exchange")
        fitted = sealed_write(path / "summary.json", {"plan": pin, "receipts": records})
    scores, meta = summary(folder, "assess")
    if (
        meta["fitted"] != primary["artifact_sha256"]
        or sealed_read(folder / "assess" / "plan.json")["code"] != code
    ):
        raise ValueError("Unmatched score panel")
    result = folder / "specificity"
    with _lock(result):
        ref = locks.pin(
            result,
            {
                "exchange": fitted["artifact_sha256"],
                "assess": scores["artifact_sha256"],
            },
            _identity(),
        )
        rows = [
            locks.stage(
                result, f"row-{i:02d}", ref, partial(_score, i, group, path, row)
            )
            for i, row in enumerate(records)
        ]
        return sealed_write(
            result / "summary.json",
            {"plan": ref, "rows": compare(rows, scores["cases"])},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("group", choices=("random", "crossed"))
    cli.add_argument("--workers", type=int, default=3)
    print(run(**vars(cli.parse_args()))["artifact_sha256"])
