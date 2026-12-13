"""Retrospective control for the incremental contribution of interpretation."""

from __future__ import annotations

import argparse
import hashlib
from itertools import product
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import public_interpretation as language
from autoformalism.staged_topology import content_hash
from scripts import public_interpretation as pilot
from scripts import run_common_construction as run


def enumerate_paths(prompt: str, rows: list[dict]) -> list[dict]:
    """Try all supported simple paths with a unique driver and endpoint."""
    roles = language.common_prompt._roles(rows)
    if (
        len(roles["targets"]) != 1
        or len(roles["external_inputs"]) != 1
        or roles["fixed_covariates"]
        or len(language.clauses(prompt)) != 1
    ):
        return []
    source = roles["external_inputs"][0]
    endpoint = roles["targets"][0]
    candidates = []
    for kind, policy in product(("path", "delayed_path"), ("common_hidden", "causal")):
        proposal = {
            "initialization": policy,
            "inputs": {source: "required"},
            "m1": {
                "kind": kind,
                "driver": source,
                "endpoint": endpoint,
                "stock": "none",
                "baseline": "none",
            },
        }
        try:
            candidates.append(language.compile_reply(prompt, rows, proposal))
        except ValueError:
            continue
    return candidates


def compare(root: Path) -> dict:
    """Regenerate shortlists without reading the 20B replies or any scores."""
    settings, _ = run.inputs(suite=True)
    entries, data = {}, {}
    for task, item in settings["abstentions"].items():
        packet = run.base.PUBLIC / settings["releases"][task]
        prompt = (packet / "proposer_prompt.txt").read_text()
        rows = run.base.events(packet, "train")
        if (item["prompt"], item["training"]) != (
            content_hash(prompt),
            content_hash(rows),
        ):
            raise ValueError("Development inputs changed")
        options = enumerate_paths(prompt, rows)
        if len(options) == 1:
            entries[task] = item | {"contract": options[0]}
            data[task] = rows
    directory = root / "single-path-control"
    settings.update(
        protocol="retrospective-single-path-1",
        launcher=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        inputs=entries,
        abstentions={
            k: v for k, v in settings["abstentions"].items() if k not in entries
        },
    )
    with run._lock(directory):
        trial = run._plan(directory, settings, data)
        # Only now compare with the original training plan. Reuse no outcomes.
        original = sealed_read(root / "new" / "plan.json")
        frozen = sealed_read(root / "new" / "frozen.json")
        if frozen["plan"] != original["artifact_sha256"]:
            raise ValueError("Reference search differs from frozen training plan")
        contracts = {
            t: v["contract"] for t, v in original["settings"]["inputs"].items()
        }
        return sealed_write(
            directory / "comparison.json",
            {
                "original": original["artifact_sha256"],
                "control": trial["artifact_sha256"],
                "variants": len(entries),
                "contracts_identical": contracts
                == {t: v["contract"] for t, v in entries.items()},
                "job_count": len(trial["jobs"]),
                "shortlists_identical": original["jobs"] == trial["jobs"],
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=pilot.ROOT)
    print(compare(cli.parse_args().root))
