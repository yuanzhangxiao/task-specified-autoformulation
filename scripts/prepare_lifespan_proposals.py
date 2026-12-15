"""Prepare new equation-free lifespan prompts, independent of the earlier fits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.research.grouped_incidence import Bands
from autoformalism.staged_topology import content_hash
from scripts import fit_public_age_proposals as trial
from scripts import prompt_20b_transport as api
from scripts import public_age_proposals as prior
from scripts.refit_incidence_profiles import read_table

TASK = (
    "Use all 18 grouped rates. Explain the fall from the first to the second "
    "age group, the subsequent rise and slowdown, and the fall in the final group. "
    "Before answering, check that your equations can produce both declines and "
    "the intervening rise. The last group has unknown age weights. For integration "
    "assume uniform person-time from 85 up to 95 years. "
    "Keep each text field brief. Give one model only."
)


def packets(data: Bands) -> dict:
    """Only the pooled development sample is visible, including the open group."""
    if data.start != 0 or len(data.cases) != 18:
        raise ValueError("Expected the entire pooled age table")
    rows = []
    for i, (n, exposure, rate) in enumerate(
        zip(data.cases, data.exposure, data.observed, strict=True)
    ):
        age = f"{5 * i}-{5 * i + 4}" if i < 17 else "85+"
        rows.append(f"{age} {int(n)} {exposure:.0f} {rate:.4f}")
    table = (
        "Pooled European cancer registry data, both sexes, 2008-2017. "
        "All cancers excluding C44. Ages in years.\n"
        "Age_group Cases Person_years Rate_per_100000_person_years\n" + "\n".join(rows)
    )
    records = {}
    for arm in prior.PLAN["arms"]:
        hint = prior.HINT + " " if arm == "p" else ""
        message = prior.GOAL + " " + hint + TASK + "\n\n" + table
        for seed in prior.PLAN["seeds"]:
            records[f"{arm}{seed - 100:02}"] = {
                "messages": [
                    {"role": "system", "content": prior.SYSTEM},
                    {"role": "user", "content": message},
                ],
                "schema": prior.schema(),
            }
    return records


def prepare(table: Path, root: Path) -> dict:
    """Stage paired requests. Treat the complete pooled curve as development."""
    data = read_table(table)
    manifest = api.prepare(
        root, packets(data), keep_order=True, sampling=api.worker.SAMPLING
    )
    policy = {
        "requests": len(manifest["requests"]),
        "sha256": manifest["sha256"],
        "data": content_hash([data.cases.tolist(), data.exposure.tolist()]),
        "purpose": "descriptive development, separate population transfer",
        "primary_tail_bins": 2,
        "sensitivity_tail_bins": [1, 3],
        "model": "independent proposals, no equation examples",
    }
    trial._save_once(root / "design.json", policy)
    return policy


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("table", type=Path)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    print(json.dumps(prepare(args.table, args.root)))
