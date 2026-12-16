"""Challenge a pair of budget-limited training checkpoints without promoting them."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import (
    candidate_recovery as api,
)
from autoformalism.research import (
    fit_information,
)
from autoformalism.research import (
    fit_recovery_search as search,
)
from autoformalism.research import (
    fit_recovery_stopping as stop,
)
from autoformalism.staged_topology import content_hash
from scripts.run_public_cstr_discovery import checkpoint

BUDGET = 800
BLOCKS = 4


def _load(source: Path, previous: Path, label: str):
    """Require a verified training lineage and reproduce both starting forecasts."""
    e, original, proofs = api.load(source, label)
    plan = sealed_read(previous / "plan.json")
    summary = sealed_read(previous / "summary.json")
    file = sealed_read(previous / f"{label}.json")
    record = file["result"]
    if (
        record["input_sha256"] != original["input_sha256"]
        or record["protocol"] != api.PROTOCOL
        or record["training_only"] is not True
        or record["inactive"] != proofs
        or record["profiled"]
        or plan["inputs"][label]
        != sealed_read(source / f"{label}.json")["artifact_sha256"]
        or summary["plan"] != plan["artifact_sha256"]
        or file["upstream"]
        != content_hash([summary["plan"], label, record["input_sha256"]])
        or [r["result"] for r in summary["rows"] if r["id"] == label]
        != [file["artifact_sha256"]]
    ):
        raise ValueError("Changed recovery source")
    e.set_resolution(record["steps"])
    seeds = [a for a in record["attempts"] if a["stage"] == "pooled"]
    if [a["start"] for a in seeds] != [0, 1] or any(
        a["stop"] != "budget" for a in seeds
    ):
        raise ValueError("Expected two budget stops")
    for a in seeds:
        check = e.replay({"parameters": a["parameters"]})
        if (
            not check
            or check[0] != a["report"]["fit"]
            or check[1]["nmse"] != a["training_nmse"]
        ):
            raise ValueError("Pooled replay differs")
    return e, seeds, record, file["artifact_sha256"]


def _one(job):
    source, previous, label, root, plan, i = job
    e, seeds, record, pin = _load(source, previous, label)
    if plan["receipt"] != pin:
        raise ValueError("Changed pooled pair")
    origin = point = seeds[i]["parameters"]
    runs = []
    for n in range(BLOCKS):
        key = content_hash([plan["artifact_sha256"], i, n, point])
        shot = checkpoint(
            root / "attempts",
            f"{i}-{n}",
            key,
            lambda point=point: search.recover(e, point, budget=BUDGET),
        )
        runs.append(shot)
        print(i, n, shot["stop"], shot["objective"], flush=True)
        if (
            shot["stop"] != "budget"
            or shot["parameters"] is None
            or point == shot["parameters"]
        ):
            break
        point = shot["parameters"]
    result = api._record(e, "pooled", i, origin, runs, record["before"])
    if "report" in result:
        result["information"] = fit_information.assess(e, result["parameters"])
    return result


def run(source: Path, previous: Path, label: str, root: Path, workers: int) -> dict:
    """Use the same ordinary optimization limit on each branch. Keep incumbents."""
    if workers not in (1, 2) or any(
        root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(root.resolve())
        for p in (source, previous)
    ):
        raise ValueError("Separate directory and one or two workers required")
    e, seeds, record, pin = _load(source, previous, label)
    with _lock(root):
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "training-pooled-pair-1",
                "label": label,
                "training_only": True,
                "source": _source_identity(),
                "runtime": _runtime(),
                "receipt": pin,
                "script": content_hash(Path(__file__).read_text()),
                "budget": BUDGET,
                "blocks": BLOCKS,
            },
        )
        jobs = [(source, previous, label, root, plan, i) for i in range(2)]
        if workers == 1:
            group = list(map(_one, jobs))
        else:
            with ProcessPoolExecutor(2) as pool:
                group = list(pool.map(_one, jobs))
        checks = stop.assess(e, group, record["before"]["contrasts"]["pairs"], "pooled")
        if (
            plan["source"] != _source_identity()
            or pin != _load(source, previous, label)[-1]
        ):
            raise ValueError("Changed pooled continuation inputs")
        return sealed_write(
            root / "summary.json",
            {
                "plan": plan["artifact_sha256"],
                "training_only": True,
                "diagnostic_only": True,
                "starting_nmse": [a["training_nmse"] for a in seeds],
                "incumbent_nmse": record["nmse"],
                "attempts": group,
                "checks": checks,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "previous", "root"):
        parser.add_argument("--" + k, required=True, type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--workers", type=int, default=1)
    print(run(**vars(parser.parse_args()))["checks"])
