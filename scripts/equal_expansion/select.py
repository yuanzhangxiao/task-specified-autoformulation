"""Checkpoint complete training choices before any forecast is evaluated."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import process_time

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.shape_screen.review import summary

from . import fit, menus, study


def identity() -> dict:
    return {
        "study": study.identity(),
        "selection": content_hash(Path(__file__).read_text()),
    }


def _trial(box: dict, library: dict, arm: str) -> dict:
    start = process_time()
    result = fit.solve(box, box["decay"], library["wide"], library[arm])
    # Timing is deliberately outside the deterministic scientific records.
    print(f"CPU {arm} {len(library[arm])} {process_time() - start:.6f}", flush=True)
    return result


def _deterministic(entry: dict, blocks: int) -> dict:
    box = entry["box"]
    library = menus.portfolio(box["slots"], entry["clue"], [], blocks=blocks)
    if len(library["wide"]) != 48:
        raise ValueError("Unexpected common library in the registered panel")
    curve = _trial(box, library, "deterministic")
    # Independently re-fit the standalone policy without the extra price checks.
    if blocks > 2:
        library["deterministic"] = library["deterministic"][: 2 * menus.WIDTH]
        full = _trial(box, library, "deterministic")
        for field in ("common", "pooled", "blocks", "without_reserve"):
            expected, actual = full[field], curve[field]
            if (actual[:2] if isinstance(actual, list) else actual) != expected:
                raise ArithmeticError("Secondary pricing altered a primary decision")
    return curve


def _paired(entry: dict, draw: str, deterministic: dict) -> dict:
    box = entry["box"]
    options = menus.portfolio(
        box["slots"], entry["clue"], entry["draws"][draw]["forms"]
    )
    if options["deterministic"] != deterministic["offered"][: 2 * menus.WIDTH]:
        raise ValueError("Non-independent projection")
    records = {"deterministic": deterministic}
    for arm in ("20b", "combined"):
        records[arm] = _trial(box, options, arm)
    if (
        len({r["primary_supports"] for r in records.values()}) != 1
        or len({r["pooled_supports"] for r in records.values()}) != 1
    ):
        raise ValueError("Unmatched fit budgets")
    answers = fit.compare(records)
    return {
        "decisions": {name: content_hash(answer) for name, answer in answers.items()},
        "20b": records["20b"],
        "combined": records["combined"],
    }


def _one(args: tuple) -> tuple[str, dict]:
    path, pin, key, row, blocks, parent = args
    root = path / key
    with _lock(root):
        if parent is None:
            jobs = {"fixed": partial(_deterministic, row, blocks)}
        else:
            jobs = {tag: partial(_paired, row, tag, parent) for tag in row["draws"]}
        results = {}
        for tag, fn in jobs.items():
            stamp = content_hash([pin, key, tag, content_hash(row)])
            locks.stage(root, tag, stamp, fn)
            results[tag] = sealed_read(root / (tag + ".json"))["artifact_sha256"]
    print(key, len(jobs), flush=True)
    return key, results


def _config(root: Path, paired: bool, blocks: int) -> tuple:
    saved, rows = study.read(root / "prompts", replies=paired)
    cfg = {"observations": saved["artifact_sha256"], "blocks": blocks}
    fixed = {}
    if paired:
        baseline, fits = load(root, False, blocks)
        fixed = {k: v["fixed"] for k, v in fits.items()}
        cfg.update(
            {
                "reference": baseline["artifact_sha256"],
                "replies": {k: content_hash(r["draws"]) for k, r in rows.items()},
            }
        )
    return cfg, rows, fixed


def select(
    root: Path, paired: bool, blocks: int = max(menus.BUDGETS), workers: int = 3
) -> dict:
    """Run standalone projection first, then the two arms with identical 20B draws."""
    path = root / ("paired" if paired else "baseline")
    cfg, rows, fixed = _config(root, paired, blocks)
    code = identity()
    with _lock(path):
        pin = locks.pin(path, cfg, code)
        jobs = [
            (path, pin, key, row, blocks, fixed.get(key)) for key, row in rows.items()
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            cases = dict(pool.map(_one, jobs))
        if (
            cfg != _config(root, paired, blocks)[0]
            or code != identity()
            or set(cases) != set(rows)
        ):
            raise ValueError("Changed study during training")
        return sealed_write(path / "summary.json", {"plan": pin, "cases": cases})


def load(
    root: Path, paired: bool, blocks: int = max(menus.BUDGETS)
) -> tuple[dict, dict]:
    """Reconcile every request, training fit and sealed decision."""
    kind = "paired" if paired else "baseline"
    index, stored = summary(root, kind)
    path = root / kind
    cfg, rows, fixed = _config(root, paired, blocks)
    if (
        cfg != stored
        or index["plan"] != locks.pin(path, cfg, identity())
        or set(index["cases"]) != set(rows)
    ):
        raise ValueError("Incomplete or changed training plan")
    verified = {}
    for key, parts in index["cases"].items():
        expected = set(rows[key]["draws"]) if paired else {"fixed"}
        if set(parts) != expected:
            raise ValueError("Missing training fits")
        results = {}
        for tag, digest in parts.items():
            receipt = sealed_read(path / key / (tag + ".json"))
            if receipt["artifact_sha256"] != digest or receipt["plan"] != content_hash(
                [index["plan"], key, tag, content_hash(rows[key])]
            ):
                raise ValueError("Unknown fit identity")
            record = receipt["value"]
            if paired:
                records = {
                    "deterministic": fixed[key],
                    "20b": record["20b"],
                    "combined": record["combined"],
                }
                if record["decisions"] != {
                    k: content_hash(v) for k, v in fit.compare(records).items()
                }:
                    raise ValueError("Changed model choice")
                results[tag] = records
            else:
                results[tag] = record
        verified[key] = results
    return index, verified


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("step", choices=("baseline", "paired"))
    cli.add_argument("--workers", type=int, default=3)
    flags = cli.parse_args()
    result = select(flags.root, flags.step == "paired", workers=flags.workers)
    print(result["artifact_sha256"], len(result["cases"]))
