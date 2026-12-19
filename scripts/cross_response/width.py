"""Supplementary training-only batch after an upstream fitting refusal."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts import orion_fitting, orion_signed
from scripts.graph_release import (
    frozen,
    guard,
    guard_replay,
    locks,
    pool,
    protected,
    release,
)

from . import parents

EXTRA = 4


def identity() -> dict:
    return {
        "release": frozen.implementation(),
        "extra": EXTRA,
        "files": {
            f.name: content_hash(f.read_text())
            for f in (Path(__file__), Path(parents.__file__))
        },
    }


def _keys(roster: dict) -> list[str]:
    """Use the complete unfit specification, including its initialization."""
    keys = [content_hash(spec) for spec in roster["candidates"]]
    if keys != [p["spec_sha256"] for p in roster["provenance"]]:
        raise ValueError("Wrong candidate provenance")
    return keys


def remainder(plan: dict, rows: list[dict], limit: int, *, prior: list[str]) -> dict:
    """Preserve the declared training ranking. Never inject a fitted specification."""
    if not 1 <= limit <= EXTRA:
        raise ValueError("Unexpected number of retries")
    initial = pool.generate(plan, rows, protected.POLICY["parents"])
    if _keys(initial) != prior:
        raise ValueError("Earlier search did not reproduce")
    wider = pool.generate(plan, rows, pool.POLICY["width"])
    keys = _keys(wider)
    seen = set(prior)
    keep = []
    for i, key in enumerate(keys):
        if key not in seen:
            keep.append(i)
            seen.add(key)
        if len(keep) >= limit:
            break
    return wider | {
        "candidates": [wider["candidates"][i] for i in keep],
        "provenance": [wider["provenance"][i] for i in keep],
        "extra_batch": {"earlier": prior, "indices": keep, "menu": keys},
    }


def intake(public: Path, base: Path, semantics: str) -> dict:
    text, rows = release.packet(public)
    stamp = content_hash([text, rows])
    original = parents.read(base, public.name, "full", {"public": stamp}, semantics)
    engine = original["engine"]
    result = {
        "parent": original["artifact_sha256"],
        "public": stamp,
        "engine": engine,
        "route": original["route"],
        "reason": original["reason"],
        "retry": False,
    }
    if original["route"] != "abstain" or engine not in guard_replay.LEGACY:
        return result
    source = base / public.name / "full/base"
    earlier = sealed_read(source / "export.json")
    if (
        earlier["artifact_sha256"] != original["base"]["digest"]
        or earlier["public"] != stamp
    ):
        raise ValueError("Upstream refusal changed")
    if (
        earlier["route"] != "abstain"
        or earlier["choice"]["reason"] != "no_eligible_fit"
    ):
        return result
    folder = source / "first" / engine / "fit"
    if engine == "protected":
        folder /= "joint"
    prior = _keys(sealed_read(folder / "roster.json")["result"])
    return result | {
        "reason": earlier["choice"]["reason"],
        "prior": prior,
        "retry": True,
    }


def review(root: Path, model: dict, item: dict, rows: list[dict], pin: str) -> dict:
    """Repeat the integrated engine's graph checks and independent input-only guard."""
    graph = protected.review(model, rows)
    if not graph["admissible"]:
        return {
            "verdict": "abstain",
            "reasons": ["effective graph failed"],
            "graph": graph,
        }
    record = sealed_write(
        root / "candidate.json",
        locks.plain(
            {
                "model": model,
                "engine": item["engine"],
                "graph_review": graph,
                "route": item["route"],
                "parent": item["parent"],
                "public": item["public"],
                "plan": pin,
                "protocol": "supplementary-training-candidate",
            }
        ),
    )
    try:
        verdict = guard._alternative(
            record, model, 0, None, [], [inputs(r) for r in rows]
        )
    except guard_replay.FAILURES as err:
        verdict = {"verdict": "abstain", "reasons": [guard._reason(err)]}
    return verdict | {"candidate": record["artifact_sha256"], "graph": graph}


def _fit(job) -> tuple[str, dict]:
    folder, path, entry, pin, method = job
    text, rows = release.packet(path)
    engine = entry["engine"]
    if (
        not entry["retry"]
        or release.route(text, rows) != engine
        or content_hash([text, rows]) != entry["public"]
    ):
        raise ValueError("Different training packet or invalid retry")
    with _lock(folder):
        fit_public = {
            "signed": orion_signed.fit_public,
            "protected": orion_fitting.fit_public,
        }[engine]
        chosen = fit_public(
            folder / "fit",
            text,
            rows,
            parents=EXTRA,
            calls=protected.POLICY["calls"],
            recovery=protected.POLICY["recovery"],
            constructor=partial(remainder, prior=entry["prior"]),
            constructor_id=content_hash([method, entry["prior"]]),
        )
        lookup = "fit/roster.json" if engine == "signed" else "fit/joint/roster.json"
        roster = sealed_read(folder / lookup)["result"]
        if len(_keys(roster)) > EXTRA or set(_keys(roster)).intersection(
            entry["prior"]
        ):
            raise ValueError("Unexpected retry roster")
        stats = {k: chosen[k] for k in ("route", "reason", "stage", "work")}
        model = chosen["model"]
        if bool(model) != (stats["route"] != "abstain"):
            raise ValueError("Inconsistent fitting receipt")
        assessment = None
        if model:
            assessment = review(folder, model, entry | stats, rows, pin)
            if assessment["verdict"] != "pass":
                stats.update(route="abstain", reason="failed independent review")
        receipt = sealed_write(
            folder / "result.json",
            locks.plain(
                {
                    "plan": pin,
                    "attempt": chosen["artifact_sha256"],
                    "roster": roster["extra_batch"],
                    "review": assessment,
                    "initial": entry,
                    "training_only": True,
                    **stats,
                }
            ),
        )
        return path.name, receipt


def run(root: Path, paths: list[Path], base: Path, workers: int) -> dict:
    if workers < 1 or not paths or len({p.name for p in paths}) != len(paths):
        raise ValueError("Unique packets and positive workers required")
    with _lock(root):
        method = identity()
        entries = {
            p.name: intake(p, base, content_hash(method["release"]))
            for p in sorted(paths)
        }
        pin = locks.pin(root, entries, method)
        jobs = [
            (root / p.name, p, entries[p.name], pin, method)
            for p in sorted(paths)
            if entries[p.name]["retry"]
        ]
        print(f"Extra batch for {len(jobs)} of {len(paths)} full packets", flush=True)
        selected = {}
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for finished in as_completed([executor.submit(_fit, j) for j in jobs]):
                name, result = finished.result()
                selected[name] = result["artifact_sha256"]
                print(
                    name,
                    len(result["roster"]["indices"]),
                    result["route"],
                    result["reason"],
                    flush=True,
                )
        if method != identity():
            raise ValueError("Implementation changed during fitting")
        return sealed_write(
            root / "locked.json", {"plan": pin, "extra": selected, "packets": entries}
        )


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--parents", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("paths", type=Path, nargs="+")
    opt = parser.parse_args(args)
    print(run(opt.root, opt.paths, opt.parents, opt.workers)["artifact_sha256"])


if __name__ == "__main__":
    main()
