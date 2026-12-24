"""Use the official development metric only after both panels are issued."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.formal_evaluation import score
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.protected_rehearsal import shapes

from . import chain, early, issue, replay, train


def read_panel(
    root: Path, plan: str, name: str, split: str, ref: str, commitment: str
) -> tuple:
    pin = content_hash([plan, split, ref])
    key = content_hash([pin, name])
    path = root / "issued" / split / name
    record = ids.read(path / "index.json", commitment)
    if record["plan"] != key or record["arms"]["frozen"] != "original":
        raise ValueError("Unbound evaluation decisions")
    data = {}
    for k, v in record["receipts"].items():
        item = ids.read(path / (k + ".json"), v)
        if item["plan"] != key:
            raise ValueError("Mismatched forecast")
        data[k] = item["value"]["rows"]
    for arm in record["arms"].values():
        if arm is not None and not data[arm]:
            raise ValueError("Empty forecast after issue")
    return record["arms"], data


def task(
    root: Path,
    plan: str,
    name: str,
    split: str,
    index: dict,
    pin: str,
    commitment: str,
    item: dict,
    rows: list,
) -> str:
    labels, issued = read_panel(root, plan, name, split, index[ids.DIGEST], commitment)
    key = content_hash([pin, commitment])
    dest = root / "scored" / split / name
    with _lock(dest):
        metrics = {}
        details = {}
        for tag in sorted(set(labels.values()) - {None}):
            records = issued[tag]
            saved = locks.stage(
                dest, tag, key, lambda records=records: score.task(item, rows, records)
            )
            value = saved["summary"]["mean"]
            report = saved["diagnostics"]
            metrics[tag] = {
                "nmse": value,
                "per_target": saved["per_target"],
                "fallbacks": saved["fallbacks"],
                "events": len(saved["events"]),
                "features": shapes.counts(report) if report else None,
                "contrast": report["contrasts"]["pairs"] if report else None,
            }
            details[tag] = content_hash({"plan": key, "value": saved})
        return ids.write(
            dest / "index.json",
            {"plan": key, "arms": labels, "metrics": metrics, "reports": details},
        )[ids.DIGEST]


def run(root: Path, commitment: str, workers: int) -> dict:
    method = design.method()
    issued = ids.read(root / "issued/sealed.json", commitment)
    spec = ids.read(root / "issued/plan.json", issued["plan"])
    if (
        spec["implementation"] != ids.sha(Path(issue.__file__))
        or spec["method"] != method[ids.DIGEST]
    ):
        raise ValueError("Changed implementation")
    plan, policies = train.read(root / "train", method, spec["training"])
    construction = early.read(
        root / "early", method, spec["initial"], list(plan["calls"])
    )
    recovery = replay.read(
        root / "recovery",
        method,
        spec["initial"],
        spec["recovery"],
        list(plan["calls"]),
    )
    revisions = chain.read(
        root / "chain", method, spec["recovery"], spec["revised"], list(plan["calls"])
    )
    if (
        revisions["cases"].keys() != policies.keys()
        or recovery["cases"].keys() != policies.keys()
        or issued["panels"].keys() != issue.REFERENCES.keys()
        or construction["cases"].keys() != policies.keys()
        or construction["calls"] != plan["calls"]
    ):
        raise ValueError("Incomplete issuance")
    info = {}
    for split in issue.REFERENCES:
        index, public, frozen = issue.packets(method, split)
        info[split] = index, public
        if issued["panels"][split].keys() != policies.keys():
            raise ValueError("Wrong case list")
        for name, receipt in issued["panels"][split].items():
            labels, records = read_panel(
                root, issued["plan"], name, split, index[ids.DIGEST], receipt
            )
            tag = method["tasks"][name]["binding"]["public"]
            if records["original"] != frozen["predictions"][tag]:
                raise ValueError("Changed comparison baseline")
            expected = set(policies[name]["decisions"]) | {
                "early_" + k for k in construction["cases"][name]["arms"]
            }
            expected.update("replay_" + k for k in recovery["cases"][name])
            expected.update("chain_" + k for k in revisions["cases"][name])
            if set(labels) != expected:
                raise ValueError("Incomplete policy roster")

    dest = root / "scored"
    with _lock(dest):
        source = ids.sha(Path(__file__))
        pin = ids.write(
            dest / "plan.json", {"issuance": commitment, "implementation": source}
        )[ids.DIGEST]
        results = {}
        # Verify all forecasts above before opening any outcomes.
        for split, (index, public) in info.items():
            directory = issue.REFERENCES[split][0]
            private = ids.read(
                directory / "intake/private/outcomes.json", index["outcomes"]
            )
            panels = score._restore(method, public, private)
            items = {
                name: (
                    root,
                    issued["plan"],
                    name,
                    split,
                    index,
                    pin,
                    receipt,
                    method["tasks"][name],
                    panels[name],
                )
                for name, receipt in issued["panels"][split].items()
            }
            results[split] = execute(task, items, workers)
        if source != ids.sha(Path(__file__)):
            raise ValueError("Changed scoring implementation")
        return ids.write(dest / "sealed.json", {"plan": pin, "panels": results})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("issuance")
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.issuance, args.workers)[ids.DIGEST])
