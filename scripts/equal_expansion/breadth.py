"""Select at matched large budgets using only training inputs and cached replies."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import fit, menus, study

SHARED = 30
PLAN = study.PLAN.with_name("PHASE_C_EXPANSION_BREADTH_CHECK.md")
METHODS = ("reserve", *menus.METHODS, "priced")


def identity() -> dict:
    return {
        "study": study.identity(),
        "selection": content_hash(Path(__file__).read_text()),
        "design": content_hash(PLAN.read_text()),
    }


def blocks(
    slots: dict, clue: dict, forms: list[str], wide: list, reserve: list, shared: int
) -> dict[str, list[menus.Entry]]:
    """Allocate columns after reserving the identical prefix for every method."""
    n = menus.WIDTH
    end = n * shared
    if (
        shared < 2
        or shared % 2
        or len(reserve) < 2 * end + 2 * n
        or len(forms) > len(menus.grammar.SLOTS)
    ):
        raise ValueError("Incomplete common allocation")
    used = wide + reserve[:end]
    extra = reserve[end:]
    fixed = menus.candidates(slots, tuple(menus.geometry.fixed(clue)), "deterministic")
    llm = menus.candidates(slots, tuple(forms), "20b")
    guided = menus.distinct(llm + extra, used, 2 * n)
    first = guided[:n]
    priced = menus.distinct(fixed + extra, used, end + 2 * n)
    choices = {
        "reserve": extra[: 2 * n],
        "deterministic": priced[: 2 * n],
        "20b": guided,
        "combined": first + menus.distinct(fixed + extra, used + first, n),
        "priced": priced,
    }
    if any(
        len(q) != 2 * n + (end if name == "priced" else 0)
        for name, q in choices.items()
    ):
        raise ValueError("Not enough distinct additional columns")
    return choices


def _solve(box: dict, wide: list, additions: list) -> list[dict]:
    """Chunk an even number of independent blocks without cross-block pooling."""
    count, remainder = divmod(len(additions), menus.WIDTH)
    if remainder or count % 2 or count == 0:
        raise ValueError("Expected complete pairs of blocks")
    result = []
    while count:
        size = max(k for k in menus.BUDGETS if k <= count)
        start = len(result) * menus.WIDTH
        batch = additions[start : start + size * menus.WIDTH]
        records = fit.solve(
            box, box["decay"], wide, [v.record() for v in batch], pooled=False
        )
        if records["total_supports"] != menus.charge(len(wide), size):
            raise ValueError("Unequal budget")
        result.extend(records["blocks"])
        count -= size
    return result


def _decide(common: list[dict], extra: list[dict], terms: list, base: int) -> dict:
    trial = common + extra
    index = fit.choose([x["training"] for x in trial])
    return {
        "model": trial[index],
        "index": index,
        "subsets": menus.charge(base, len(trial)),
        "extra_losses": [x["training"] for x in extra],
        "offered": [o.record() for o in terms],
    }


def select_case(row: dict) -> dict:
    """Compare all incremental offers with the same training incumbent."""
    box, clue = row["box"], row["clue"]
    slots = box["slots"]
    wide = menus.distinct(
        menus.candidates(slots, menus.search.families("wide", 0), "wide"), []
    )
    base = [e.record() for e in wide]
    n = SHARED * menus.WIDTH
    pool = menus.reserve(slots, wide, 2 * n + 2 * menus.WIDTH)
    common = _solve(box, base, pool[:n])
    offers = blocks(slots, clue, [], wide, pool, SHARED)
    priced = _solve(box, base, offers["priced"])
    extra = {
        "reserve": _solve(box, base, offers["reserve"]),
        "deterministic": priced[:2],
        "priced": priced,
    }
    fixed = {
        arm: _decide(common, keep, offers[arm], len(wide))
        for arm, keep in extra.items()
    }
    draws = {}
    for tag, reply in row["draws"].items():
        menu = blocks(slots, clue, reply["forms"], wide, pool, SHARED)
        if any(
            content_hash([v.record() for v in menu[k]]) != content_hash(r["offered"])
            for k, r in fixed.items()
        ):
            raise ValueError("Reply changed a deterministic allocation")
        draws[tag] = {}
        for arm in ("20b", "combined"):
            keep = _solve(box, base, menu[arm])
            draws[tag][arm] = _decide(common, keep, menu[arm], len(wide))
    return {
        "base": base,
        "prefix": [p.record() for p in pool[:n]],
        "losses": [v["training"] for v in common],
        "fixed": fixed,
        "draws": draws,
    }


def _one(args):
    folder, pin, key, row = args
    path = folder / key
    with _lock(path):
        locks.stage(
            path,
            "choice",
            content_hash([pin, key, content_hash(row)]),
            partial(select_case, row),
        )
        digest = sealed_read(path / "choice.json")["artifact_sha256"]
    print(key, digest[:12], flush=True)
    return key, digest


def _inputs(root: Path) -> tuple[dict, dict]:
    saved, rows = study.read(root / "prompts")
    return {
        "packets": saved["artifact_sha256"],
        "shared": SHARED,
        "requests": content_hash(rows),
    }, rows


def train(root: Path, workers: int = 3) -> dict:
    """Seal all decisions before joining them to any simulated outcomes."""
    cfg, rows = _inputs(root)
    folder = root / "breadth"
    code = identity()
    with _lock(folder):
        pin = locks.pin(folder, cfg, code)
        jobs = [(folder, pin, k, row) for k, row in rows.items()]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            cases = dict(pool.map(_one, jobs))
        if set(cases) != set(rows) or identity() != code or _inputs(root)[0] != cfg:
            raise ValueError("Changed breadth run")
        return sealed_write(folder / "summary.json", {"plan": pin, "cases": cases})


def load(root: Path) -> tuple[dict, dict, dict]:
    """Verify the full training ledger and all chosen models on resume."""
    folder = root / "breadth"
    index = sealed_read(folder / "summary.json")
    cfg, rows = _inputs(root)
    if set(index["cases"]) != set(rows) or index["plan"] != locks.pin(
        folder, cfg, identity()
    ):
        raise ValueError("Incomplete breadth ledger")
    records = {}
    for key, digest in index["cases"].items():
        item = sealed_read(folder / key / "choice.json")
        if item["artifact_sha256"] != digest or item["plan"] != content_hash(
            [index["plan"], key, content_hash(rows[key])]
        ):
            raise ValueError("Stale training decision")
        val = item["value"]
        if len(val["losses"]) != SHARED or set(val["draws"]) != set(rows[key]["draws"]):
            raise ValueError("Incomplete training budget")
        for draw in val["draws"].values():
            options = draw | val["fixed"]
            if set(options) != set(METHODS):
                raise ValueError("Missing source")
            for arm, r in options.items():
                count = 2 + (SHARED if arm == "priced" else 0)
                losses = val["losses"] + r["extra_losses"]
                if (
                    len(r["extra_losses"]) != count
                    or len(r["offered"]) != count * menus.WIDTH
                    or r["subsets"] != menus.charge(len(val["base"]), len(losses))
                    or fit.choose(losses) != r["index"]
                    or r["model"]["training"] != losses[r["index"]]
                ):
                    raise ValueError("Inconsistent training choice")
        records[key] = val
    return index, rows, records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    result = train(args.root, args.workers)
    if result != load(args.root)[0]:
        raise RuntimeError("Inconsistent replay")
    print(result["artifact_sha256"], len(result["cases"]))
