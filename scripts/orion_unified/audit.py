"""Replay every available single method on archived, full training records only."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_choice import policy
from scripts.graph_release import locks, release

from . import api

MIXTURES = {"midpoint", "support_blend"}


def _archive(archive: Path) -> dict:
    choices = sealed_read(archive / "joint/choices.json")
    forecasts = sealed_read(archive / "joint/issued/forecasts.json")
    keys = sorted(k for k in choices["records"] if k.endswith("/full"))
    if not keys or forecasts["choices"] != choices["artifact_sha256"]:
        raise ValueError("Missing or changed training choices")
    for key in keys:
        if len(Path(key).parts) != 2 or key.split("/")[0] in ("", ".", ".."):
            raise ValueError("Unexpected training packet path")
    return {
        "choices": choices["artifact_sha256"],
        "packets": {k: [choices["records"][k], forecasts["records"][k]] for k in keys},
    }


def _review(bundle: tuple, requests: dict, receipts: dict) -> dict:
    methods = sorted(
        set.union(*(set(v["attempts"]) for v in receipts.values())) - MIXTURES
    )
    results = {}
    for name in methods:
        record = locks.plain(api.export(bundle, name))
        api.graph(record)
        archive = {
            k: v["attempts"][name] for k, v in receipts.items() if name in v["attempts"]
        }
        clean = [
            k
            for k, a in archive.items()
            if a["status"] == "forecast" and not a["warnings"]
        ]
        issued = api.predict(record, [requests[k] for k in clean]) if clean else []
        for key, curve in zip(clean, issued, strict=True):
            if curve != archive[key]["predicted"]:
                raise ValueError(f"Curve mismatch in {name}, {key}")
        rejected = {}
        for key in sorted(archive.keys() - set(clean)):
            entry = archive[key]
            try:
                api.predict(record, [requests[key]])
            except ValueError as exc:
                if entry["status"] == "forecast" and not all(
                    w in str(exc) for w in entry["warnings"]
                ):
                    raise ValueError("Unrelated rejection") from exc
                rejected[key] = str(exc)
            else:
                raise ValueError(f"Failed to withhold {name}, {key}")
        results[name] = {
            "record": record["artifact_sha256"],
            "scope": record["graph_scope"],
            "exact": len(clean),
            "rejected": rejected,
        }
    selected = Counter()
    for key, entry in receipts.items():
        name = entry["methods"]["selected"]
        if key in results[name]["rejected"] or name not in entry["attempts"]:
            raise ValueError("No matching selected forecast")
        selected[name] += 1
    return {"methods": results, "selected": dict(selected)}


def _packet(task: tuple) -> tuple:
    archive, root, key, pin, config = task
    panel = archive / "fresh" / key
    bundle = policy.restore(archive / "joint" / key, panel, archive / "closed" / key)
    prompt, rows = release.packet(panel / "base/public")
    requests = {r["trajectory_id"]: inputs(r) for r in rows}
    lock = content_hash([config["choices"], key, requests])
    issued = sealed_read(archive / "joint/issued" / key / "curves.json")
    values = issued["value"]
    if (
        lock != issued["plan"]
        or set(requests) != set(values)
        or len(requests) != len(rows)
        or content_hash([prompt, rows]) != bundle[-1]["public"]
        or [bundle[-1]["artifact_sha256"], content_hash([lock, values])]
        != config["packets"][key]
    ):
        raise ValueError(f"Unverified full training series for {key}")
    result = locks.stage(
        root / key,
        "replay",
        content_hash([pin, key]),
        lambda: _review(bundle, requests, values),
    )
    return key, result


def _identity() -> dict:
    return {"api": api.identity(), "audit": content_hash(Path(__file__).read_text())}


def run(archive: Path, root: Path, workers: int = 1) -> dict:
    """Check all full panels and resume verified per-packet results."""
    if workers < 1 or root.resolve().is_relative_to(archive.resolve()):
        raise ValueError("Use a separate output directory and positive worker count")
    with _lock(root):
        config = _archive(archive)
        code = _identity()
        pin = locks.pin(root, config, code)
        tasks = [(archive, root, k, pin, config) for k in config["packets"]]
        records = {}
        selected, exact, rejected, scopes = (Counter() for _ in range(4))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for k, result in pool.map(_packet, tasks):
                records[k] = content_hash(result)
                selected.update(result["selected"])
                for name, method in result["methods"].items():
                    exact[name] += method["exact"]
                    rejected[name] += len(method["rejected"])
                    scopes[method["scope"]] += 1
                print(f"Verified {len(records)}/{len(tasks)}", flush=True)
        if config != _archive(archive) or code != _identity():
            raise ValueError("Changed archive or implementation during replay")
        totals = {
            "packets": len(records),
            "methods": sum(scopes.values()),
            "scopes": dict(scopes),
            "exact": dict(exact),
            "selected": dict(selected),
            "rejected": +rejected,
        }
        return sealed_write(
            root / "summary.json",
            locks.plain({"plan": pin, "records": records, "totals": totals}),
        )


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(run(args.archive, args.root, args.workers)["totals"], indent=2))


if __name__ == "__main__":
    main()
