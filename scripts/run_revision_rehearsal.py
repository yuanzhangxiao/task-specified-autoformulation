"""Run matched public and evidence-guided construction with training-only recovery."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import (
    candidate_fitting,
    candidate_recovery,
    common_construction,
    discovery_systems,
    input_contrast_revision,
    prose_reader,
    rehearsal_fit,
    required_delay_slot,
    revision_rehearsal,
    specification_revision,
    transfer_panel,
)
from autoformalism.staged_topology import content_hash
from scripts import fitting_intake
from scripts import run_automatic_construction as public
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/revision-rehearsal-20261217")
PUBLIC = ("t2-easy", "t2-hard", "cstr-hard")


def _code():
    modules = (
        candidate_fitting,
        candidate_recovery,
        common_construction,
        discovery_systems,
        input_contrast_revision,
        prose_reader,
        rehearsal_fit,
        required_delay_slot,
        revision_rehearsal,
        specification_revision,
        transfer_panel,
        public,
        fitting_intake,
    )
    paths = [
        Path(__file__),
        Path(__file__).with_name("run_public_cstr_discovery.py"),
        *(Path(m.__file__) for m in modules),
    ]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def read_public(task):
    """Task names choose files only. The proposer text and training rows suffice."""
    packet = public.PUBLIC / fitting_intake.TASKS[task]
    text = (packet / "proposer_prompt.txt").read_text()
    rows = public.events(packet, "train")
    answer = prose_reader.incumbent(text, rows)
    reader, contract = answer or (None, None)
    return {
        "reader": reader,
        "prompt": content_hash(text),
        "contract": contract,
        "train": rows,
    }


def inputs():
    cases = {task: read_public(task) for task in PUBLIC}
    for name in transfer_panel.cases():
        c, rows = transfer_panel.train_case(name)
        cases["control-" + name] = {
            "reader": "structured_control",
            "contract": c,
            "train": rows,
        }
    return cases


def _panel(case):
    if case["contract"] is None:
        return {"arms": {}, "plan": {"blockers": ["unresolved public roles"]}}
    return revision_rehearsal.construct(case["contract"], case["train"])


def _job(job):
    root, key, case, spec, pin = job
    settings = revision_rehearsal.POLICY
    print("fit or verify", key[:10], spec["family"], flush=True)
    # Use the identical public fitting objective in both arms. Additional
    # constraints are applied in generation and independently at final replay.
    record = checkpoint(
        root / "fits",
        key,
        pin,
        partial(
            rehearsal_fit.fit,
            case["contract"],
            spec,
            case["train"],
            seed=settings["seed"],
            calls_per_start=settings["calls_per_start"],
            recover=True,
        ),
    )
    print(key[:10], record["status"], record["metrics"]["nmse"], flush=True)
    return key, content_hash(record)


def run(root: Path, workers: int = 1):
    """Lock both rosters before any solve. Reuse exact matches, never near matches."""
    cases = inputs()
    plan = sealed_write(
        root / "plan.json",
        {
            "settings": revision_rehearsal.POLICY,
            "code": _code(),
            "runtime": _runtime(),
            "cases": {name: content_hash(value) for name, value in cases.items()},
        },
    )
    index, queue = {}, {}
    for name, case in cases.items():
        panel = checkpoint(
            root / "rosters", name, content_hash([plan, name]), partial(_panel, case)
        )
        arms = {}
        for arm, entries in panel["arms"].items():
            keys = []
            for entry in entries:
                spec = entry["spec"]
                key = content_hash([case["contract"], spec, case["train"]])
                keys.append(key)
                queue[key] = root, key, case, spec, content_hash([plan, key])
            arms[arm] = keys
        index[name] = {
            "panel": content_hash(panel),
            "reader": case["reader"],
            "arms": arms,
        }
        print(
            name,
            {arm: [k[:10] for k in keys] for arm, keys in arms.items()},
            flush=True,
        )
    roster = sealed_write(
        root / "index.json", {"plan": plan["artifact_sha256"], "cases": index}
    )
    jobs = list(queue.values())
    if workers == 1:
        fits = dict(map(_job, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            fits = dict(pool.map(_job, jobs))
    if _code() != plan["code"]:
        raise ValueError("Study implementation changed")
    return sealed_write(
        root / "completed.json", {"index": roster["artifact_sha256"], "fits": fits}
    )


def read(root):
    """Validate every case and score only a complete immutable experiment."""
    plan = sealed_read(root / "plan.json")
    index = sealed_read(root / "index.json")
    completed = sealed_read(root / "completed.json")
    if (
        index["plan"] != plan["artifact_sha256"]
        or completed["index"] != index["artifact_sha256"]
        or set(index["cases"]) != set(plan["cases"])
    ):
        raise ValueError("Mismatched experiment identities")
    fits = {}
    for name, item in index["cases"].items():
        record = sealed_read(root / "rosters" / (name + ".json"))
        panel = record["result"]
        if (
            record["upstream"] != content_hash([plan, name])
            or content_hash(panel) != item["panel"]
        ):
            raise ValueError("Unverified construction")
        for key in {k for keys in item["arms"].values() for k in keys}:
            fit = sealed_read(root / "fits" / (key + ".json"))
            if (
                fit["upstream"] != content_hash([plan, key])
                or content_hash(fit["result"]) != completed["fits"][key]
                or fit["result"]["input_sha256"] != key
            ):
                raise ValueError("Unverified fit")
            fits[key] = fit["result"]
        yield name, panel, item["arms"], fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    with _lock(args.root):
        output = run(args.root, args.workers)
        print(len(output["fits"]), "unique fits", output["artifact_sha256"])
