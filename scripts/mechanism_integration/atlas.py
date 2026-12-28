"""Join auditable per-system scientific reviews with predictions after all locks."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.model_discovery import evidence
from scripts.verification_feedback import revise

from . import records


def sample(x: list) -> list:
    """Nine significant digits are for plotting only. Keep full precision scores."""
    return [float(format(t, ".9g")) for t in x]


def curves(validation: dict, cards: dict) -> list:
    """Check fit identities before pairing validation curves with training equations."""
    events = []
    for x in validation.values():
        targets = x["observed"]
        models = {}
        for label, row in x["models"].items():
            mode, k = label.split("/")
            key = cards[mode]["strategies"][k]["digest"]
            score = row["score"]
            if (
                row["fit"] != "fit-" + key
                or score["status"] != "valid"
                or score["fallback"]
                or set(targets) != set(row["predicted"])
                or score["raw_nmse"] != score["nmse"]
            ):
                raise ValueError("Cannot graph an unpaired, missing or fallback curve")
            models[label] = {
                "predicted": {a: sample(v) for a, v in row["predicted"].items()},
                "per_output": score["per_output"],
                "nmse": score["nmse"],
                "outside": score["outside"],
            }
        events.append(
            {
                "name": x["event"],
                "time": sample(x["schedule"]["time"]),
                "targets": {a: sample(v) for a, v in targets.items()},
                "models": models,
            }
        )
    return sorted(events, key=lambda e: e["name"])


def measurement(panel: dict, orders: dict, field: str) -> dict:
    tag = panel["mapping"]["revision"]["forecast"]
    target = panel["models"][tag]
    screens = target["primary"]["sensors"][field]
    linked = bool(panel["references"][field]["links"])
    level = screens["role" if linked else "all"]
    contrast = screens["role_contrast" if linked else "contrast"]
    if level["status"] != "estimated":
        return {"linked": linked, "status": level["status"]}
    bounds = orders["models"][tag]
    if bounds["status"] != "ready":
        raise ValueError("Missing resolution control")
    channels = bounds["sensors"][field]
    all_coordinates = {}
    for key, x in channels["coordinates"].items():
        fixed = level["fixed"].get(key)
        all_coordinates[key] = {
            "least_squares": {
                label: v
                for label, v in screens["monotone"][key].items()
                if label in ("status", "lower", "upper")
            },
            "fixed": x["fixed"]["fraction_of_range"],
            "relaxed": x["relaxed"],
            "width": x["largest_width"],
            "gain": fixed["all_events"]["gain"] if fixed else None,
            "offset": fixed["all_events"]["offset"] if fixed else None,
            "level": fixed["nmse"] if fixed else None,
            "contrast": contrast.get("fixed", {}).get(key),
        }
    return {
        "linked": linked,
        "status": "estimated",
        "eligible": channels["eligible"],
        "selection": level["selection_counts"],
        "ties": level["sensitivity"]["groups_with_ties"],
        "coordinate": all_coordinates,
        "nmse": level["nmse"],
        "by_event": level["per_event"],
        "contrast": contrast.get("ratio"),
        "pairs": len(contrast.get("pairs", [])),
        "polarity": level["orientations"],
        "prediction": sample(level["prediction"]),
    }


def probes(root: Path, idx: dict, k: str, links: dict) -> list:
    """Label only the models used when the measurement positions were calculated."""
    folder = root / "measurements" / k
    proposals = ids.read(folder / "design.json", idx["plans"]["mapping"][k])
    outcome = ids.read(folder / "probe_outcomes.json", idx["answers"]["mapping"][k])
    if (
        outcome["design"] != proposals[ids.DIGEST]
        or set(proposals["interpretations"]) != links.keys()
        or set(outcome["audits"])
        != {idx["panel"]["mapping"][f"{mode}/{k}"] for mode in links.values()}
    ):
        raise ValueError("Stale evidence for proposed measurements")
    tests = [
        (role["claim"], p) for role in proposals["roles"] for p in role["comparisons"]
    ]
    out = []
    for (claim, q), test in zip(tests, outcome["comparisons"], strict=True):
        if claim != test["claim"] or q["models"] != test["models"]:
            raise ValueError("Measurement pair changed")
        labels = [
            sorted(
                {
                    f"{links[v['interpretation']]}/{v['strategy']}/{v['role']}"
                    for v in proposals["models"][code]
                }
            )
            for code in q["models"]
        ]
        out.append({"labels": labels, "proposal": q, "outcome": test})
    return out


def case(root: Path, idx: dict, key: str) -> dict:
    task = idx["book"]["tasks"][key]
    k = task["packet"]
    train = records.rows(root, idx, key)
    cards = {}
    views = {}
    links = {}
    for mode, digest in sorted(task["selections"].items()):
        card, pan, bounds = records.condition(root, idx, k, mode)
        if (
            card["training"] != digest
            or card["packet"] != k
            or pan["events"] != [v["trajectory_id"] for v in train]
        ):
            raise ValueError("Changed training events or choices")
        links[card["interpretation"]] = mode
        cards[mode] = card
        for field, y in pan["observations"].items():
            ref = pan["references"][field]
            obj = views.setdefault(
                field,
                {
                    "observed": sample(y),
                    "reference": {
                        q: sample(ref[q]["prediction"])
                        for q in ("clock", "observed")
                        if "prediction" in ref[q]
                    },
                    "methods": {},
                },
            )
            if obj["observed"] != sample(y):
                raise ValueError("The extra measurements differ")
            obj["methods"][mode] = measurement(pan, bounds, field)
    return {
        "system": task["system"],
        "packet": k,
        "cards": cards,
        "sensors": views,
        "validation": curves(records.validation(root, idx, key), cards),
        "probes": probes(root, idx, k, links),
        "train": [
            {"name": v["trajectory_id"], "time": sample(v["time"])} for v in train
        ],
    }


def summary(cases: dict) -> dict:
    """Compare full rollouts and separate executable from complete support."""
    out = {}
    for name in next(iter(cases.values()))["validation"][0]["models"]:
        m, k = name.split("/")
        steps = [v["cards"][m]["strategies"][k] for v in cases.values()]
        errors = [
            fmean(e["models"][name]["nmse"] for e in row["validation"])
            for row in cases.values()
        ]
        out[name] = {
            "train": fmean(a["forecast"]["training_nmse"] for a in steps),
            "mean": fmean(errors),
            "median": float(np.median(errors)),
            "count": len(steps),
            "pass": sum(a["forecast"]["status"] == "supported" for a in steps),
            "endorsed": sum(a["forecast"]["supported_reading"] for a in steps),
            "starts": sum(a["additional_starts"] for a in steps),
            "initial": sum(row["cards"][m]["initial_starts"] for row in cases.values()),
        }
    return out


def run(root: Path, pins: dict, *, verify: bool = False) -> str:
    """Build the display copy from verified results. No training or model updates."""
    folder = root / "review" / "panel"
    idx = records.indexes(root, pins)
    cases = {}
    with _lock(folder):
        for k in sorted(idx["book"]["tasks"], reverse=verify):
            item = case(root, idx, k)
            if item["system"] in cases:
                raise ValueError("Expected unique systems in this panel")
            cases[item["system"]] = item
        cases = dict(sorted(cases.items()))
        control = ids.read(root / "controls/twins.json", pins["twins"])
        return revise.record(
            folder,
            "atlas",
            {
                "source": pins,
                "implementation": {
                    Path(p).name: ids.sha(Path(p))
                    for p in (__file__, records.__file__, evidence.__file__)
                },
                "systems": cases,
                "summary": summary(cases),
                "control": control,
            },
            verify,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("commitments", type=Path)
    p.add_argument("--verify", action="store_true")
    opt = p.parse_args()
    print(run(opt.root, read_json(opt.commitments), verify=opt.verify))
