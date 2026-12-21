"""Fit the compact prompt experiment, then verify every choice before scoring."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.curve_families import positive
from scripts.graph_release import locks
from scripts.shape_screen.review import summary

from . import (
    challenge,
    compact,
    forecast,
    geometry,
    metrics,
    pilot,
    selection,
    stage,
    transfer,
)


def identity():
    return {
        "prompt": compact.identity(),
        "pilot": pilot.identity(),
        "solver": selection.identity(),
        "extra": {
            p.name: content_hash(p.read_text())
            for p in (Path(__file__), Path(forecast.__file__), Path(metrics.__file__))
        },
    }


def _fit_simulation(job):
    path, key, group, i, item = job
    src = compact.examples(group)
    box = src.training(i)
    if item["hash"] != content_hash(box):
        raise ValueError("Changed training trajectories")
    forms = {k: r["forms"] for k, r in item["answers"].items()}
    with _lock(path):
        locks.stage(path, "fitted", key, partial(selection.fit, box, forms))
        digest = sealed_read(path / "fitted.json")["artifact_sha256"]
    return path.name, {"fit": digest, "key": key}


def _jobs(path, pin, group, items, family, screen, public):
    if group == "replay":
        raw = stage.archives(family, screen)
        original = sealed_read(path.parent / "plan.json")
        if original["config"]["archives"] != {
            k: v["artifact_sha256"] for k, (_, v) in raw.items()
        }:
            raise ValueError("Changed pilot tasks")
        for g, (source, index) in raw.items():
            for name, row in index["tasks"].items():
                if "label" not in row:
                    continue
                tag = g + "-" + row["label"]
                key = content_hash([pin, tag, name, row])
                arguments = (source, public) if g == "coupled" else (g, source)
                fn = pilot._multi if g == "coupled" else pilot._single
                yield (
                    fn,
                    (path / tag, key, *arguments, name, row, items[tag]["answers"]),
                )
    else:
        for i in range(transfer.N):
            tag = f"case-{i:02d}"
            yield (
                _fit_simulation,
                (path / tag, content_hash([pin, tag]), group, i, items[tag]),
            )


def fit(root: Path, group: str, family=None, screen=None, public=None, workers=3):
    """Pin the complete paired response set before any family selection."""
    folder = root / group
    digest, items = compact.answers(folder)
    path = folder / "fit"
    code = identity()
    with _lock(path):
        pin = locks.pin(path, {"group": group, "input": digest, "cases": items}, code)
        jobs = list(_jobs(path, pin, group, items, family, screen, public))
        if len(jobs) != len(items):
            raise ValueError("Expected a full panel of training tasks")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(f, args) for f, args in reversed(jobs)]
            records = dict(f.result() for f in futures)
        if (
            set(records) != set(items)
            or (digest, items) != compact.answers(folder)
            or code != identity()
        ):
            raise ValueError("Changed training plan")
        return sealed_write(path / "summary.json", {"plan": pin, "cases": records})


def _simulated(group, i, record, raw):
    gen = compact.examples(group)
    box = gen.training(i)
    if box["scale"] != record["scale"] or content_hash(box) != raw["hash"]:
        raise ValueError("Different training panel")
    events, _ = gen.simulate(i, gen.FRESH, forecast.EVENTS)
    truth = challenge.draw()[i] if group == "random" else transfer.formula(i)
    scores = {}
    for k, method in record["arms"].items():
        trials = {}
        for mode in forecast.METHODS:
            trial = method[mode]
            fresh = positive.score(trial["model"], events, box["scale"])
            trials[mode] = {
                "fresh": fresh,
                "training": trial["training"][-1],
                "terms": trial["terms"],
            }
        scores[k] = trials | {"supports": method["supports"]}
    return {
        "truth": truth,
        "arms": scores,
        "events": content_hash(events),
        "oracle": forecast.oracle(box, truth, events),
        "matches": {
            k: forecast.similarity(box["slots"], v["forms"], truth)
            for k, v in raw["answers"].items()
        },
    }


def _controls(models, reference):
    """Only the four independent pilot controls have fresh events."""
    table = {}
    for k, entries in models.items():
        r = reference["cases"][k]
        if r["parent_hash"] != entries["parent_hash"]:
            raise ValueError("Unmatched pilot parent")
        if r["group"] != "control":
            continue
        events, _ = positive.simulate(r["name"], 418, 6)
        table[k] = {
            label: positive.score(spec, events, r["scale"])
            for label, spec in entries["specs"].items()
        }
    return table


def _review(folder, stage_data, config):
    """All 12 or 17 fits must pass verification before scoring any new row."""
    items = config["cases"]
    group = config["group"]
    if set(stage_data["cases"]) != set(items):
        raise ValueError("Missing cases")
    fits = {}
    for k, entry in stage_data["cases"].items():
        path = folder / "fit" / k
        if group == "replay":
            specs = {}
            if not k.startswith("coupled-"):
                for label, arm in entry["arms"].items():
                    trial = sealed_read(path / label / "result.json")
                    if trial["artifact_sha256"] != arm["receipt"]:
                        raise ValueError("Wrong selected equations")
                    specs[label] = trial["value"]["selected"]
            fits[k] = entry | {"specs": specs}
        else:
            record = sealed_read(path / "fitted.json")
            if record["artifact_sha256"] != entry["fit"] or record[
                "plan"
            ] != content_hash([stage_data["plan"], k]):
                raise ValueError("Mismatched fit")
            fits[k] = record["value"]
    return fits


def assess(root: Path, group: str):
    folder = root / group
    saved, config = summary(folder, "fit")
    digest, items = compact.answers(folder)
    code = identity()
    if (
        config != {"group": group, "input": digest, "cases": items}
        or code != sealed_read(folder / "fit" / "plan.json")["code"]
    ):
        raise ValueError("Changed policy or cached replies")
    fits = _review(folder, saved, config)
    path = folder / "assess"
    with _lock(path):
        receipt = {"fitted": saved["artifact_sha256"]}
        if group == "replay":
            original, _ = summary(root.parent / "pilot", "reference")
            receipt["pilot"] = original["artifact_sha256"]
        pin = locks.pin(path, receipt, code)
        cases = {}
        if group == "replay":
            fresh = locks.stage(
                path, "controls", pin, partial(_controls, fits, original)
            )
            for k, record in fits.items():
                cases[k] = {
                    **items[k],
                    "arms": record["arms"],
                    "name": original["cases"][k]["name"],
                    "fresh": fresh.get(k, {}),
                }
        else:
            for i in range(transfer.N):
                k = f"case-{i:02d}"
                actual = locks.stage(
                    path, k, pin, partial(_simulated, group, i, fits[k], items[k])
                )
                cases[k] = items[k] | actual
        calls = {
            a: metrics.call_summary([e["answers"][a] for e in items.values()])
            for a in geometry.ARMS
        }
        return sealed_write(
            path / "summary.json", {"plan": pin, "cases": cases, "calls": calls}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("group", choices=compact.SETS)
    for opt in ("family", "screen", "public"):
        cli.add_argument("--" + opt, type=Path)
    cli.add_argument("--workers", type=int, default=3)
    flags = cli.parse_args()
    print(fit(**vars(flags))["artifact_sha256"], flush=True)
    print(assess(flags.root, flags.group)["artifact_sha256"])
