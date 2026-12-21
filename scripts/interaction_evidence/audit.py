"""Verify sampled suggestions, paired fit receipts and fresh-schedule summaries."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as api
from scripts.graph_release import locks
from scripts.shape_screen.review import summary

from . import forecast, messages, metrics, pilot, selection, stage, transfer


def origins(family, screen):
    """Read archived fitting summaries for exact rerun checks on the scalar cases."""
    study = stage.archives(family, screen)
    earlier = {}
    for mode in ("controls", "generated"):
        result, config = summary(family, mode)
        if config["index"] != study["scalar"][1]["artifact_sha256"]:
            raise ValueError("Changed original fitting study")
        earlier[mode] = result["cases"]
    return study, earlier


def _original(earlier, label, record):
    for key, item in record["arms"].items():
        source = "generated" if key.startswith(pilot.OLD + "_") else "controls"
        old = earlier[source][label]["arms"][key.removeprefix(pilot.OLD + "_")]
        if old["solves"] != item["solves"] or old["nmse"] != item["nmse"]:
            raise ValueError("Failed to reproduce original fits")


def merge(p: Path, group: str, name: str, one: dict, two: dict) -> dict:
    """Require the same fitted parent and the full set of matched methods."""
    if (
        one["parent_hash"] != two["parent_hash"]
        or one["name"] != name
        or two["name"] != name
    ):
        raise ValueError("Different fitted parents")
    for record, arms in ((one, [pilot.OLD]), (two, messages.ARMS)):
        if (
            record["group"] != group
            or set(record["ideas"]) != set(arms)
            or set(record["arms"]) != set(pilot.choices(record["ideas"]))
        ):
            raise ValueError("Missing comparison or prompt condition")
    return one | {
        "arms": one["arms"] | two["arms"],
        "ideas": one["ideas"] | two["ideas"],
        "evidence": sealed_read(p)["value"]["evidence"],
    }


def pilot_results(root: Path, family: Path, screen: Path):
    study, earlier = origins(family, screen)
    idx, bindings = pilot.link(study, root, False)
    _, old = pilot.link(study, root, True)
    code = pilot.identity()
    datasets = {}
    for mode in ("reference", "new", "controls"):
        result, config = summary(root, mode)
        if (
            sealed_read(root / mode / "plan.json")["code"] != code
            or (mode != "controls" and config.get("index") != idx["artifact_sha256"])
            or (
                mode == "controls"
                and config != {k: v["artifact_sha256"] for k, v in datasets.items()}
            )
        ):
            raise ValueError("Changed study or inputs")
        datasets[mode] = result
    cases = {}
    old_requests = {g: api._load(p / "20b")["requests"] for g, (p, _) in study.items()}
    new_requests = api._load(root / "20b")["requests"]
    joined = {(r["group"], r["case"], r["arm"]): k for k, r in idx["tasks"].items()}
    for (g, n), ideas in bindings.items():
        label = study[g][1]["tasks"][n]["label"]
        tag = f"{g}-{label}"
        original = datasets["reference"]["cases"][tag]
        if g == "scalar":
            _original(earlier, label, original)
        record = merge(
            root / f"{tag}.json", g, n, original, datasets["new"]["cases"][tag]
        )
        if record["ideas"] != old[g, n] | ideas:
            raise ValueError("Changed replies")
        record["prompts"] = {pilot.OLD: old_requests[g][label]["messages"]}
        for arm in messages.ARMS:
            request = new_requests[joined[g, n, arm]]
            record["prompts"][arm] = request["messages"]
            if any(
                request[k] != old_requests[g][label][k]
                for k in request
                if k != "messages"
            ):
                raise ValueError("Different decoding conditions")
        if g == "control":
            record.update(datasets["controls"]["cases"][tag])
        cases[tag] = record
    scalars = [r for r in cases.values() if r["group"] == "scalar"]
    return {
        "receipts": {k: v["artifact_sha256"] for k, v in datasets.items()},
        "cases": cases,
        "scalar": metrics.summarize_scalar(scalars),
        "calls": {
            a: metrics.call_summary([r["ideas"][a] for r in cases.values()])
            for a in metrics.ARMS
        },
    }


def transfer_results(root: Path):
    decisions, ready = forecast.read_choices(root, selection.identity())
    scored, config = summary(root, "forecast")
    if (
        config["study"] != decisions["artifact_sha256"]
        or config["seed"] != transfer.FRESH
        or config["events"] != forecast.EVENTS
        or sealed_read(root / "forecast" / "plan.json")["code"]["driver"]
        != content_hash(Path(forecast.__file__).read_text())
    ):
        raise ValueError("Changed forecast audit")
    sampling = sealed_read(root / "selection" / "plan.json")["config"]["batches"]
    responses = [record for v in sampling.values() for record in v["subjects"]]
    requests = api._load(root / "round-0" / "20b")["requests"]
    for case in scored["cases"]:
        i = case["case"]
        case["prompts"] = {
            k: requests[v]["messages"] for k, v in transfer.paired(0, i).items()
        }
        for r in case["rows"]:
            tag = f"r{r['round']}-{i:02d}"
            if {a: x["forms"] for a, x in r["ideas"].items()} != ready[tag]["ideas"]:
                raise ValueError("Incorrect assigned suggestions")
            sample = sampling[str(r["round"])]["subjects"][i]
            r["seed"] = 100 + int(sample["catalog"]["label"][1:])
            r["diagnostics"] = {k: sample[k] for k in ("catalog", "surface")}
    return {
        "receipts": {
            "choices": decisions["artifact_sha256"],
            "fresh": scored["artifact_sha256"],
        },
        "cases": scored["cases"],
        "calls": {
            a: metrics.call_summary([r[a] for r in responses])
            for a in ("catalog", "surface")
        },
        "metrics": {
            m: metrics.summarize_transfer(scored["cases"], m) for m in forecast.METHODS
        },
    }


def write(root: Path, kind: str, family: Path, screen: Path):
    if kind == "pilot":
        result = pilot_results(root / kind, family, screen)
    elif kind == "transfer":
        result = transfer_results(root / kind)
    else:
        raise ValueError("Unknown audit")
    folder = root / "audit" / kind
    code = {
        p.name: content_hash(p.read_text())
        for p in (Path(__file__), Path(metrics.__file__))
    }
    with _lock(folder):
        pin = locks.pin(folder, result["receipts"], code)
        return sealed_write(folder / "summary.json", {"plan": pin, **result})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=["pilot", "transfer"])
    for arg in ("root", "family", "screen"):
        cli.add_argument("--" + arg, type=Path, required=True)
    print(write(**vars(cli.parse_args()))["artifact_sha256"])
