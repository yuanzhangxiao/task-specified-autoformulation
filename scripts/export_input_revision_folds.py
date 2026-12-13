"""Export unfitted input revisions for the existing staged fitter.

Each parent belongs to a sealed construction panel. Only that panel's fitting
rows and the parent's proposed equations reach the nominator. The original
public contracts are applied separately to screen its output. No fitted
parameters, validation trajectories or omitted-event predictions are read.
"""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import common_input_revision as revision
from autoformalism.research.discovery_checks import preflight
from autoformalism.research.fitting_input_support import analyze_support
from autoformalism.staged_topology import content_hash
from scripts import run_staged_fitting as fitting

ROOT = Path("output/input-revision-folds-20261212")
PROTOCOL = "unfitted-input-revisions-1"
NOTE = (
    "Exploratory proposals only. Measured auxiliaries can already transmit "
    "an intervention response. A missing explicit route and an observed "
    "contrast do not establish a need for an additional effect."
)


def _revise(key: str, source: dict, contract: dict, rows: list[dict]) -> dict:
    """Keep every compatible edit and account for all parents and exclusions."""
    if [r["trajectory_id"] for r in rows] != source["fit_ids"] or content_hash(
        rows
    ) != source["fit_data_sha256"]:
        raise ValueError("Fitting subset differs")
    candidates, nominations = [], {}
    for item in source["candidates"]:
        parent = item["id"]
        result = revision.nominate(item["spec"], rows)
        record = {k: v for k, v in result.items() if k != "candidates"}
        record.update(accepted=[], rejected=[])
        nominations[parent] = record
        for spec in result["candidates"]:
            driver = record["driver"]
            form = spec["revision"]["form"]
            check = preflight(contract, spec, rows)
            support = analyze_support(contract, spec, rows)
            if (
                check["reasons"]
                or support["missing_inputs"]
                or support["missing"]
                or not support["inputs"][driver]["reachable_targets"]
            ):
                record["rejected"].append(
                    {"form": form, "preflight": check, "support": support}
                )
                continue
            child = f"{key}-{len(candidates) + 1:02d}"
            record["accepted"].append(child)
            candidates.append(
                {
                    "id": child,
                    "parent_id": parent,
                    "driver": driver,
                    "target": record["target"],
                    "form": form,
                    "spec": spec,
                    "support": support,
                    "preflight": check,
                }
            )
    return {
        "parent_panel": source["artifact_sha256"],
        "task": source["task"],
        "contract": source["contract"],
        "fit_ids": source["fit_ids"],
        "fit_data_sha256": source["fit_data_sha256"],
        "candidates": candidates,
        "nominations": nominations,
    }


def _sources(settings: dict) -> dict:
    """Pin the nomination and screening code alongside the parent panel seals."""
    code = settings["code"].copy()
    for path in (
        Path(__file__),
        Path(revision.__file__),
        Path(revision.__file__).with_name("input_contrast_revision.py"),
    ):
        code[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "parent_manifest": settings["panels"],
        "revision_protocol": PROTOCOL,
        "runtime": settings["runtime"],
        "code": code,
    }


def build(root: Path = ROOT, source: Path = fitting.PANELS) -> dict:
    """Validate the original panels and resume at complete panel boundaries."""
    if root.resolve() == source.resolve():
        raise ValueError("Use a separate directory for revisions")
    settings, panels, tasks = fitting.inputs(source)
    sources = _sources(settings)
    records = {}
    with _lock(root):
        for key, panel in panels.items():
            path = root / f"{key}.json"
            contract = settings["contracts"][panel["task"]]
            identity = content_hash([sources, key, panel["artifact_sha256"], contract])
            if path.exists():
                revised = sealed_read(path)
                if revised["identity"] != identity:
                    raise ValueError(f"Revision inputs or code changed for {key}")
            else:
                rows = [
                    r
                    for r in tasks[panel["task"]]
                    if r["trajectory_id"] in panel["fit_ids"]
                ]
                data = _revise(key, panel, contract, rows)
                revised = sealed_write(path, {"identity": identity, **data})
            decisions = revised["nominations"].values()
            records[key] = {
                "sha256": revised["artifact_sha256"],
                "omitted_ids": settings["omitted"][key],
                "nominees": len(revised["candidates"]),
                "admitted": len(revised["candidates"]),
                "parents": len(decisions),
                "parent_status_counts": dict(Counter(d["status"] for d in decisions)),
                "rejected": sum(len(d["rejected"]) for d in decisions),
            }
        manifest = sealed_write(
            root / "manifest.json",
            {
                "protocol": "training-subset-construction-1",
                "sources": sources,
                "panels": records,
                "optimizer_fits": 0,
                "note": NOTE,
            },
        )
        # Exercise exactly the same admission and split checks as the consumer.
        fitting.inputs(root)
        return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--source", type=Path, default=fitting.PANELS)
    args = cli.parse_args()
    print(build(args.root, args.source)["panels"])
