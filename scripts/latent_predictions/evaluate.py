"""Score committed contrasts alongside all-event forecasts on development panels."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import score as metrics
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.formal_evaluation import score
from scripts.graph_release import locks
from scripts.latent_hybrid import issue, search

from . import fit, forecast, lock, robust, selection
from . import measurement as m

SPLITS = ("train", "val")


def forecasts(task: dict, run: dict, rows: list) -> dict:
    """Use the existing open-loop score, retaining warnings and numerical failures."""
    info = {k: run[k] for k in ("params", "warnings", "parts", "gap") if k in run}
    if not run["curves"]:
        return info | {"nmse": None, "targets": {}, "events": []}
    labels = task["binding"]["names"]
    events = []
    for row, series in zip(rows, run["curves"], strict=True):
        pred = {labels[t]: v for t, v in series.items()}
        rec = metrics.error(
            row,
            {"status": "forecast", "predicted": pred, "warnings": run["warnings"]},
            task["scales"],
        )
        if rec["status"] != "forecast":
            raise ValueError("Unscorable panel")
        events.append(
            {
                "id": row["trajectory_id"],
                "nmse": rec["nmse"],
                "targets": rec["per_target"],
            }
        )
    return info | {
        "nmse": fmean(ev["nmse"] for ev in events),
        "targets": {
            y: fmean(ev["targets"][y] for ev in events) for y in task["scales"]
        },
        "events": events,
    }


def rank(first: dict, other: dict, target: str | None = None) -> dict:
    """Report raw order and the earlier study's symmetric practical band."""
    if any(not r["events"] or r["warnings"] for r in (first, other)):
        return {"best": None, "practical": None}
    a, b = [
        r["targets"][target] if target is not None else r["nmse"]
        for r in (first, other)
    ]
    delta = search.band(a, b)
    return {
        "best": m.direction(b, a, 1e-12),
        "practical": m.direction(b, a, delta),
        "band": delta,
        "rival_minus_single": b - a,
    }


def measure(
    menu: m.Menu, row: dict, observations: list, recipient: str, sd: float
) -> dict:
    """Augment one already specified prediction. Do not tune a window or event."""
    if row["issue"]:
        return row
    loc = m.Window(**row["location"])
    event = observations[loc.event_index]
    actual = menu.value(loc, event["targets"][recipient])
    return row | {"event": event["trajectory_id"], **m.assess(row, actual, sd)}


def _rule(d: dict | None):
    return None if d is None else m.Test(**d)


def assess(
    context: tuple,
    tests: dict,
    rival: str,
    selected: dict,
    proposals: dict,
    observations: list,
    recipient: str,
) -> dict:
    """Repeat unaltered training requests, including those that become unsupported."""
    menu, _, sd = context

    def observed(record):
        return measure(menu, record, observations, recipient, sd)

    def value(test: dict | None):
        return observed(m.result(menu, _rule(test), tests))

    def candidate(record):
        return value(record.get("test"))

    choices = {"all": candidate(selected["all"])}
    trials = {}
    for mode, items in proposals.items():
        packet = selected["llm"][mode]
        for policy in ("verified", "measurement_only"):
            choices[mode + "_" + policy] = candidate(packet[policy])
        trials[mode] = [
            observed(selection.compare(menu, tests, nom, rival)) for nom in items
        ]
    uniform = {}
    for rule in ("uniform", "four"):
        uniform[rule] = [
            {"probability": d["probability"], "result": value(d["test"])}
            for d in selected[rule]
        ]
    return {
        "choices": choices,
        "trials": trials,
        "averages": uniform,
        "training_windows": selected["windows"],
        "training_executable": selected["executable"],
    }


def panel(
    task: dict,
    route: dict,
    models: dict,
    public: dict,
    rows: list,
    choices: dict,
    key: str,
):
    """Score the complete predeclared set. No refitting or replacement is allowed."""
    if public["split"] not in SPLITS:
        raise ValueError("Unknown development split")
    context = selection.make_menu(route, task, public)
    recipient = route["role"]["recipient"]
    summary = {}
    pairs = {}
    for phase in selection.PHASES:
        outcomes = {kind: forecasts(task, v[phase], rows) for kind, v in models.items()}
        summary[phase] = outcomes
        pairs[phase] = {}
        for rival, record in choices["chosen"][key].items():
            packet = choices["mapping"][key][rival]
            proposals = choices["replies"][packet]["controls"]
            fields = selection.tests_for(context, models, rival, phase)
            info = assess(
                context, fields, rival, record[phase], proposals, rows, recipient
            )
            a = outcomes["single"]
            b = outcomes[rival]
            pairs[phase][rival] = info | {
                "all_targets": rank(a, b),
                "recipient": rank(a, b, recipient),
            }
    return {"models": summary, "contrasts": pairs}


def load(folder: Path, decision_pin: str, forecast_pin: str):
    """Verify the training choices and the entire issued panel before scoring."""
    method = design.method()
    choices = lock.verify(folder, decision_pin, method)
    fit_pin, index, val, routes, held = forecast.read(folder, forecast_pin, method)
    d, _, same, train = fit.inventory(folder, fit_pin, method)
    training, public, _ = issue.packets(method, "train")
    if (
        training[ids.DIGEST] != choices["training"]
        or choices["fits"] != fit_pin
        or same != routes
        or choices["design"] != d
    ):
        raise ValueError("Mismatched training and validation predictions")
    sets = {
        "train": (training, public, {k: v[1] for k, v in train.items()}),
        "val": (index, val, {k: v["models"] for k, v in held.items()}),
    }
    return method, choices, routes, sets, train, held


def observations(method: dict, split: str, index: dict, schedules: dict) -> dict:
    if (
        split not in SPLITS
        or split != schedules["split"]
        or index[ids.DIGEST] != issue.REFERENCES[split][2]
    ):
        raise ValueError("Only the predeclared development outcomes are accessible")
    directory = issue.REFERENCES[split][0]
    private = ids.read(directory / "intake/private/outcomes.json", index["outcomes"])
    return score._restore(method, schedules, private)


def spec(decision_pin: str, forecast_pin: str, robust_pin: str) -> dict:
    return {
        "choices": decision_pin,
        "issued": forecast_pin,
        "protected": robust_pin,
        "code": {
            s.__name__: ids.sha(Path(s.__file__)) for s in (score, search, metrics)
        },
        "implementation": ids.sha(Path(__file__)),
    }


def run(folder: Path, decision_pin: str, forecast_pin: str, robust_pin: str):
    method, choices, routes, sets, trials, _ = load(folder, decision_pin, forecast_pin)
    fixed = ids.read(folder / "protected.json", robust_pin)
    extra = robust.prepare(folder, choices, fixed["nearby"], method, trials, routes)
    if fixed != extra | {ids.DIGEST: robust_pin}:
        raise ValueError("Sensitivity choices changed")
    loc = folder / "scored"
    with _lock(loc):
        plan = spec(decision_pin, forecast_pin, robust_pin)
        pin = ids.write(loc / "plan.json", plan)[ids.DIGEST]
        scores = {}
        for split, (index, public, models) in sets.items():
            panels = observations(method, split, index, public)
            scores[split] = {}
            for k, route in routes.items():
                case = route["case"]
                task = partial(
                    panel,
                    method["tasks"][case],
                    route,
                    models[k],
                    public,
                    panels[case],
                    choices,
                    k,
                )

                item = locks.stage(loc, split + "-" + k, pin, task)
                scores[split][k] = content_hash({"plan": pin, "value": item})
        return ids.write(loc / "sealed.json", {"plan": pin, "scores": scores})[
            ids.DIGEST
        ]


def read(folder: Path, expected: str):
    """Verify that every scored panel is included under the same experiment."""
    loc = folder / "scored"
    head = ids.read(loc / "sealed.json", expected)
    rec = ids.read(loc / "plan.json", head["plan"])
    choices, issued = rec["choices"], rec["issued"]
    if spec(choices, issued, rec["protected"]) | {
        ids.DIGEST: head["plan"]
    } != rec or head["scores"].keys() != set(SPLITS):
        raise ValueError("Changed evaluation")
    data = {}
    for split, pins in head["scores"].items():
        data[split] = {}
        for key, tag in pins.items():
            row = ids.read(loc / (split + "-" + key + ".json"), tag)
            if row["plan"] != head["plan"]:
                raise ValueError("Unrelated panel score")
            data[split][key] = row["value"]
    return choices, issued, rec["protected"], data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("choices")
    cli.add_argument("issued")
    cli.add_argument("protected")
    args = cli.parse_args()
    print(run(args.folder, args.choices, args.issued, args.protected))
