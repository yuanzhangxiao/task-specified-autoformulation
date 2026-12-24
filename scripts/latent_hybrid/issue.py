"""Replay registered schedules. This module reads no scoring outcomes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research import integrated_forecast
from autoformalism.staged_topology import content_hash
from scripts import orion_signed
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.formal_evaluation import issue as reference
from scripts.formal_evaluation import requests
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.protected_rehearsal import predict

from . import chain, early, graph, replay, train

REFERENCES = {
    "train": (
        design.METHOD.parent,
        "staged.json",
        "0498b1950b82692e70a21c77f5937f6dd6b36902f2e47f3c5d354ba4bfdfa6e6",
        "9a3bcbba99832fc97017d9cca3657c37c10dbe66d50c72ee2ba94110353c37fc",
    ),
    "val": (
        Path("output/formal-validation-20261223"),
        "commitments.json",
        "2510be9fef5f0999e9f1ed7fad911571c86f3adcda5b6c9ba5ea69627b5f8102",
        "85c7cdbbadf9bb0f01c435b54105240bb07dd349141335137524946ccbf4cbf1",
    ),
}


def packets(method: dict, split: str) -> tuple[dict, dict, dict]:
    if split not in REFERENCES:
        raise ValueError("Only registered development panels are available")
    root, ref, key, pred = REFERENCES[split]
    index = ids.read(root / ref, key)
    if index["method"] != method[ids.DIGEST]:
        raise ValueError("Reference method differs")
    public = ids.read(root / "intake/public/requests.json", index["request"])
    issued = ids.read(root / "issued/predictions.json", pred)
    if public["split"] != split:
        raise ValueError("Wrong split")
    reference.validate(method, public, issued)
    return index, public, issued


def identified(rule: dict, choice: dict) -> dict | None:
    """Separate deliberate retention of the parent from a missing diagnostic."""
    if rule["id"] is None:
        return None
    fit = choice["fits"][rule["id"]]
    step = fit["checks"][rule["step"]]
    if not step["executable"]:
        raise ValueError("Invalid diagnostic")
    return fit["offer"] | {"gain": step["gain"], "tau": step["tau"]}


def _forecast(model: tuple, event: dict, offer: dict | None) -> dict:
    saved, item, models, proof = model
    pr = saved["primary"]
    parent = models[item["order"][0]]
    team, review = predict.bind(parent, pr, proof, [event])
    if offer:
        review = graph.declaration(parent, proof, graph.Link(*offer["link"]))
        team = graph.extend(team, pr["model"], [event], offer)
        pr = {"model": team.initial(), "parts": pr["parts"]}
        status = team.structural(pr["model"])
        if not (status["eligible"] and status["support"]):
            raise ValueError("Retained graph no longer active")
    (curve,), gap = predict.simulate(parent, team, pr, [event], saved["scales"])
    return {
        "predicted": curve,
        "gap": gap,
        "review": review,
        "model": content_hash(pr),
        "fallback": False,
        "design": content_hash(event),
    }


def extension(model: tuple, batch: list, frozen: list, offer: dict | None) -> list:
    """Issue each complete trajectory before accessing any later target."""
    data = []
    for event, original in zip(batch, frozen, strict=True):
        try:
            value = _forecast(model, event, offer)
        except (ArithmeticError, np.linalg.LinAlgError) as ex:
            if offer is None:
                raise
            value = original | {"fallback": True, "failure": str(ex)}
        if offer is None:
            if (
                "failed" in original
                or original["fallback"]
                or content_hash(value["predicted"])
                != content_hash(original["predicted"])
            ):
                raise ArithmeticError("Cannot reproduce archived frozen prediction")
            value = original
        data.append(value)
    return data


def candidate(folder: Path, record: dict, batch: list) -> list:
    fit = ids.read(folder / "choice.json", record["receipt"])
    if fit["route"] == "abstain" or not record["audit"]["admissible"]:
        return []
    model = fit["model"]
    f = {"signed": orion_signed.predict, "protected": integrated_forecast.predict}[
        record["engine"]
    ]
    data = []
    for e in batch:
        identity = content_hash(e)
        try:
            (y,) = f(model, [e])
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as ex:
            if (
                isinstance(ex, ValueError)
                and "replay" not in str(ex)
                and "audit" not in str(ex)
            ):
                raise
            data.append({"design": identity, "failed": str(ex)})
        else:
            data.append(
                {
                    "design": identity,
                    "predicted": y,
                    "fallback": False,
                    "model": model[ids.DIGEST],
                    "method": "initial_graph",
                    "review": {
                        "paths": "represented",
                        "scientific_conclusion": "unresolved",
                    },
                }
            )
    return data


def forecast(
    directory: Path,
    name: str,
    task: dict,
    batch: list,
    frozen: list,
    choice: dict,
    initial: dict,
    recovered: dict,
    revised: dict,
    dest: Path,
    pin: str,
) -> str:
    path = dest / name
    key = content_hash([pin, name])
    with _lock(path):
        bind = task["binding"]
        trained = predict.load(
            design.ROOT / "run/connected" / bind["public"], bind["selection"]
        )
        if trained[1]["public"] != bind["public"]:
            raise ValueError("Incorrect frozen variant")
        record = trained[2][trained[1]["order"][0]]
        arm_ids = {}
        unique = {}
        for arm, decision in choice["decisions"].items():
            offer = identified(decision, choice)
            if not offer and arm.endswith("_diagnostic"):
                arm_ids[arm] = None
                continue
            label = content_hash(offer) if offer else "original"
            arm_ids[arm] = label
            if label not in unique:
                unique[label] = locks.stage(
                    path,
                    label,
                    key,
                    lambda offer=offer: {
                        "rows": extension(trained, batch, frozen, offer)
                    },
                )["rows"]
        for arm, selected in initial["arms"].items():
            tag = selected["key"] or "ordinary"
            label = "early-" + tag
            arm_ids["early_" + arm] = label
            if label not in unique:
                unique[label] = locks.stage(
                    path,
                    label,
                    key,
                    lambda tag=tag: {
                        "rows": candidate(
                            directory / "early" / name / tag,
                            initial["data"][tag],
                            batch,
                        )
                    },
                )["rows"]
            if not unique[label]:
                arm_ids["early_" + arm] = None
        for arm, (tag, ref) in recovered.items():
            label = "replay-" + tag
            data = ids.read(directory / "recovery" / name / (tag + ".json"), ref)[
                "value"
            ]
            arm_ids["replay_" + arm] = label
            if label not in unique:
                unique[label] = locks.stage(
                    path,
                    label,
                    key,
                    lambda data=data: {"rows": replay.predict(data["chosen"], batch)},
                )["rows"]
            if not unique[label]:
                arm_ids["replay_" + arm] = None
        for arm, item in revised.items():
            if not item:
                arm_ids["chain_" + arm] = None
                continue
            label = "chain-" + item["checkpoint"]
            arm_ids["chain_" + arm] = label
            if label not in unique:
                data = chain.check(
                    directory / "chain" / name, item["checkpoint"], item["receipt"]
                )
                backup = unique[arm_ids["replay_" + arm]]
                unique[label] = locks.stage(
                    path,
                    label,
                    key,
                    lambda data=data, backup=backup: {
                        "rows": chain.issue(data, batch, backup)
                    },
                )["rows"]
        for label in set(arm_ids.values()) - {None}:
            for event, row in zip(batch, unique[label], strict=True):
                reference._check(row, event, record["domains"])
        return ids.write(
            path / "index.json",
            {
                "plan": key,
                "arms": arm_ids,
                "receipts": {
                    k: content_hash({"plan": key, "value": {"rows": v}})
                    for k, v in unique.items()
                },
            },
        )[ids.DIGEST]


def issue(
    root: Path,
    trained: str,
    constructed: str,
    replayed: str,
    revised: str,
    workers: int = 1,
) -> dict:
    method = design.method()
    plan, policies = train.read(root / "train", method, trained)
    second = early.read(root / "early", method, constructed, list(plan["calls"]))
    if second["calls"] != plan["calls"] or second["cases"].keys() != policies.keys():
        raise ValueError("Unmatched proposals or tasks")
    replayed_data = replay.read(
        root / "recovery", method, constructed, replayed, list(plan["calls"])
    )
    if replayed_data["cases"].keys() != policies.keys():
        raise ValueError("Mismatched replay panel")
    revisions = chain.read(
        root / "chain", method, replayed, revised, list(plan["calls"])
    )
    if revisions["cases"].keys() != policies.keys():
        raise ValueError("Mismatched revision panel")
    out = root / "issued"
    with _lock(out):
        source = ids.sha(Path(__file__))
        pin = ids.write(
            out / "plan.json",
            {
                "training": trained,
                "initial": constructed,
                "recovery": replayed,
                "revised": revised,
                "method": method[ids.DIGEST],
                "implementation": source,
            },
        )[ids.DIGEST]
        results = {}
        for split in REFERENCES:
            index, public, frozen = packets(method, split)
            schedules = requests.schedules(method, public)
            requests_by_case = {}
            for name, choice in policies.items():
                task = method["tasks"][name]
                tag = task["binding"]["public"]
                requests_by_case[name] = (
                    root,
                    name,
                    task,
                    schedules[tag],
                    frozen["predictions"][tag],
                    choice,
                    second["cases"][name],
                    replayed_data["cases"][name],
                    revisions["cases"][name],
                    out / split,
                    content_hash([pin, split, index[ids.DIGEST]]),
                )
            results[split] = execute(forecast, requests_by_case, workers)
        if source != ids.sha(Path(__file__)):
            raise ValueError("Forecast code changed")
        return ids.write(out / "sealed.json", {"plan": pin, "panels": results})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("trained")
    cli.add_argument("constructed")
    cli.add_argument("replayed")
    cli.add_argument("revised")
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(
        issue(
            args.root,
            args.trained,
            args.constructed,
            args.replayed,
            args.revised,
            args.workers,
        )[ids.DIGEST]
    )
