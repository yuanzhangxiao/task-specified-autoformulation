"""Test sensitivity to input map order, holding clues and GPT proposals fixed."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import fit, menus, select, study


def ordered_slots(contract: dict, slots: dict) -> dict:
    """Assign argument positions by declared role order, independent of JSON maps."""
    names = contract["external_inputs"]
    if (
        not isinstance(names, (list, tuple))
        or len(names) != len(slots)
        or set(names) != set(slots)
    ):
        raise ValueError("Expected an ordered list of distinct declared drivers")
    return {name: slots[name] for name in names}


def _train(row: dict, records: dict) -> dict:
    """Reverse only the map being enumerated. Keep the task and data unchanged."""
    box = row["box"]
    backwards = dict(reversed(box["slots"].items()))
    restored = ordered_slots(box["case"]["contract"], backwards)
    if tuple(restored) != tuple(box["slots"]):
        raise ValueError("Original study used a different source order")
    results = {}
    cache = {}
    for tag, reply in row["draws"].items():
        forms = reply["forms"]
        canonical = menus.portfolio(restored, row["clue"], forms)
        swapped = menus.portfolio(backwards, row["clue"], forms)
        answers = {}
        for name in menus.METHODS:
            candidate = records[tag][name]
            if canonical[name] != candidate["offered"][: 2 * menus.WIDTH]:
                raise ValueError("Declared roles do not reproduce the frozen search")
            for mode, library in (("reversed", swapped), ("declared", canonical)):
                key = content_hash([library["wide"], library[name]])
                if key not in cache:
                    run = fit.solve(
                        box, box["decay"], library["wide"], library[name], pooled=False
                    )
                    cache[key] = fit.selected(run)
                restored_winner = fit.selected(candidate)
                if mode == "declared" and restored_winner != cache[key]:
                    raise ValueError("Changed declared-order fit")
                answers.setdefault(name, {})[mode] = cache[key]
        results[tag] = answers
    return results


def _one(args):
    dest, pin, key, row, records = args
    with _lock(dest / key):
        locks.stage(
            dest / key, "trial", content_hash([pin, key]), partial(_train, row, records)
        )
        metadata = sealed_read(dest / key / "trial.json")
    print(key, metadata["artifact_sha256"][:12], flush=True)
    return key, metadata["artifact_sha256"]


def _pin(folder: Path, base: dict) -> str:
    return locks.pin(
        folder,
        {"training": base["artifact_sha256"]},
        {
            "selection": select.identity(),
            "audit": content_hash(Path(__file__).read_text()),
        },
    )


def train(root: Path, workers: int = 3) -> dict:
    """Checkpoint every pair before looking at any new schedule."""
    base, records = select.load(root, True)
    _, inputs = study.read(root / "prompts")
    folder = root / "bindings"
    with _lock(folder):
        pin = _pin(folder, base)
        jobs = [(folder, pin, k, r, records[k]) for k, r in inputs.items()]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            cases = dict(pool.map(_one, jobs))
        if set(cases) != set(records) or pin != _pin(folder, base):
            raise ValueError("Incomplete binding audit")
        return sealed_write(folder / "summary.json", {"plan": pin, "cases": cases})


def load(root: Path) -> tuple[dict, dict]:
    """Check each restored choice against the original training decision."""
    base, records = select.load(root, True)
    folder = root / "bindings"
    summary = sealed_read(folder / "summary.json")
    if _pin(folder, base) != summary["plan"] or set(summary["cases"]) != set(records):
        raise ValueError("Wrong binding plan")
    rows = {}
    for key, digest in summary["cases"].items():
        trial = sealed_read(folder / key / "trial.json")
        if digest != trial["artifact_sha256"] or trial["plan"] != content_hash(
            [summary["plan"], key]
        ):
            raise ValueError("Changed binding trial")
        rows[key] = trial["value"]
        if set(rows[key]) != set(records[key]):
            raise ValueError("Missing draw")
        for draw, items in rows[key].items():
            for arm in menus.METHODS:
                if items[arm]["declared"] != fit.selected(records[key][draw][arm]):
                    raise ValueError("Changed declared winner")
    return summary, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    result = train(args.root, args.workers)
    if result != load(args.root)[0]:
        raise RuntimeError("Changed audit")
    print(result["artifact_sha256"])
