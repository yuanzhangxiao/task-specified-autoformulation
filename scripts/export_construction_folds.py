"""Regenerate nominees on each of Orion's fitting subsets without fitting them."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.discovery_checks import preflight
from autoformalism.staged_topology import content_hash
from scripts import run_automatic_construction as run

GROUPS = Path("configs/t2_insulin_undershoot_v1.json")


def partition(task: str, rows: list[dict]) -> dict[str, list[str]]:
    """Match the training-only fitting pilot without importing its reference models."""
    ids = sorted(r["trajectory_id"] for r in rows)
    if task == "t2-easy":
        sets = json.loads(GROUPS.read_text())["groups"]
        panels = {
            key: [f"train_{i:03d}" for i in indices] for key, indices in sets.items()
        }
    else:
        count = 3 if task == "basin" else 4
        panels = {str(i): ids[i::count] for i in range(count)}
    if (
        not all(panels.values())
        or len(ids) != len(set(ids))
        or not all(k.startswith("train_") for k in ids)
        or sorted(k for panel in panels.values() for k in panel) != ids
    ):
        raise ValueError("Expected disjoint nonempty training panels")
    return panels


def _generate(task, group, rows, prompt, contract, limit):
    """All numerical calibration happens here, using fitting rows alone."""
    pool = run.construct(contract, prompt, rows, limit)
    return [
        {
            "id": f"{task}-{group}-{i + 1:02d}",
            "spec": s,
            "preflight": preflight(contract, s, rows),
        }
        for i, s in enumerate(pool)
    ]


def build(root: Path) -> dict:
    """Seal each subset independently and resume across completed subsets."""
    settings, training, prompts = run._inputs()
    sources = {
        key: settings[key] for key in ("sources", "launcher", "runtime", "limit")
    }
    sources["exporter"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    records = {}
    with _lock(root):
        for task, rows in training.items():
            entry = settings["inputs"][task]
            contract = entry["contract"]
            for group, omitted in partition(task, rows).items():
                subset = [r for r in rows if r["trajectory_id"] not in omitted]
                key = f"{task}-{group}"
                path = root / f"{key}.json"
                sig = content_hash([sources, key, contract, prompts[task], subset])
                if path.exists():
                    panel = sealed_read(path)
                    if panel["identity"] != sig:
                        raise ValueError(f"Fitting subset changed for {key}")
                else:
                    candidates = _generate(
                        task, group, subset, prompts[task], contract, settings["limit"]
                    )
                    panel = sealed_write(
                        path,
                        {
                            "identity": sig,
                            "contract": contract,
                            "task": task,
                            "fit_ids": [r["trajectory_id"] for r in subset],
                            "fit_data_sha256": content_hash(subset),
                            "candidates": candidates,
                        },
                    )
                records[key] = {
                    "sha256": panel["artifact_sha256"],
                    "omitted_ids": omitted,
                    "nominees": len(panel["candidates"]),
                    "admitted": sum(
                        not r["preflight"]["reasons"] for r in panel["candidates"]
                    ),
                }
        return sealed_write(
            root / "manifest.json",
            {
                "protocol": "training-subset-construction-1",
                "sources": sources,
                "panels": records,
                "optimizer_fits": 0,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=run.ROOT / "fitting-panels")
    print(build(parser.parse_args().root)["panels"])
