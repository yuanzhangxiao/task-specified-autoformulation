"""Fit the same scalar revisions and protected coupled edits for each prompt."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.curve_families import (
    arity,
    compete,
    fit,
    interventions,
    joint,
    positive,
    review,
    run,
    search,
)
from scripts.graph_release import locks
from scripts.shape_screen import assemble, compare, safeguards
from scripts.shape_screen.review import summary

from . import messages, stage

BASE = ("small", "three_shapes", "wide")
OLD = "bins"


def identity():
    return {
        "stage": stage.identity(),
        "joint": joint.identity(),
        "local": {
            p.name: content_hash(p.read_text())
            for p in (
                Path(__file__),
                Path(compete.__file__),
                Path(interventions.__file__),
                Path(review.__file__),
                Path(compare.__file__),
            )
        },
    }


def choices(ideas: dict) -> dict:
    """Keep suggestions independent, including when none passed the grammar."""
    arms = {}
    if OLD in ideas:
        arms.update({k: (k, []) for k in BASE})
    for tag, idea in ideas.items():
        for method in ("proposed", "combined"):
            arms[tag + "_" + method] = (method, idea["forms"])
    return arms


def scalar(folder: Path, key: str, box: dict, ideas: dict) -> dict:
    """Reuse the matched fitting budget and verify post-start masking at replay."""
    case = box["case"]
    parent = locks.stage(folder, "reference", key, partial(fit.reference, case))
    out = {
        "parent": parent["scores"],
        "parent_hash": content_hash(parent),
        "panel": review.panel(case["rows"]),
        "target": case["target"],
        "scale": parent["report"]["fit"]["scales"][case["target"]],
        "arms": {},
    }
    for tag, (method, forms) in choices(ideas).items():
        sub = folder / tag
        sub.mkdir(exist_ok=True)
        pin = content_hash([key, tag, method, forms, parent])
        trial = partial(run.matched, sub, pin, box, parent, method, {"forms": forms})
        fitted = locks.stage(sub, "result", pin, trial)
        item = review._arm(case, fitted)
        if forms:
            item["novelty"] = arity.compare(box["slots"], forms, item["terms"])
        item.pop("lines")
        item["receipt"] = sealed_read(sub / "result.json")["artifact_sha256"]
        out["arms"][tag] = item
        print(folder.name, tag, item["nmse"], item["solves"], flush=True)
    return out


def _single(job):
    path, key, group, source, name, row, ideas = job
    with _lock(path):
        box = stage.scalar_box(group, source, name, row)
        result = locks.stage(
            path, "verified", key, partial(scalar, path, key, box, ideas)
        )
    return path.name, result


def protected_edit(folder, key, packet, record, rows, entry, panel, forms):
    """Evaluate the previous single-versus-pair choice with protected responses."""
    first = partial(joint._test, folder, key, entry, packet, record, rows, panel, forms)
    item = locks.stage(folder, "single", key, first)
    if item["status"] != "checked":
        return {"status": item["status"]}
    box = safeguards.case(record, rows, packet)
    other = folder / "competition"
    other.mkdir(exist_ok=True)
    task = partial(compete._run, box, record, entry, forms, item, other, key)
    winner = locks.stage(other, "decision", key, partial(compete.decide, item, task))
    trial = winner["trial"]
    selected = interventions._choice(trial)
    data = {
        "status": "checked",
        "choice": winner["choice"],
        "base": item["base"],
        "nmse": winner["nmse"],
        "edits": [],
        "comparisons": [],
    }
    if not selected:
        return data
    edits = [selected[k] for k in ("first", "change") if k in selected]
    name = {v: k for k, v in record["equations"]["symbols"].items()}[entry["location"]]
    variants = {"Parent": ([], item["base"]), "Selected": (edits, winner["nmse"])}
    curves = {
        k: interventions.replay(box, name, terms, 2 * entry["parts"], loss)
        for k, (terms, loss) in variants.items()
    }
    data["edits"] = edits
    for pair in selected["protected"]:
        report = compare.summarize(box, pair, curves)
        if not np.isclose(
            report["models"]["Selected"]["peak"],
            pair["candidate"],
            rtol=1e-6,
            atol=1e-9,
        ):
            raise ValueError("Changed protected contrast")
        data["comparisons"].append(report)
    return data


def _multi(job):
    folder, key, path, public, name, entry, ideas = job
    screen = path.parent
    ref = assemble.index(screen / "source")["tasks"][name]
    record, rows, _ = assemble.load(screen / "source", public, name, ref)
    text, _ = assemble.read_public(public / name, ref["public"])
    report = sealed_read(screen / "suite" / ref["public"] / "report.json")
    decision = summary(screen, "suite")[0]["tasks"][name]
    panel = report["value"]["screens"][-1] | {"sites": decision["locations"]}
    if (
        report["artifact_sha256"] != decision["digest"]
        or entry["public"] != ref["public"]
        or decision["action"] != "ask"
        or panel["sites"] != [entry["location"]]
        or panel["parts"] != entry["parts"]
    ):
        raise ValueError("Unexpected equation or resolution")
    out = {"arms": {}, "parent_hash": content_hash(record), "target": entry["location"]}
    for tag, (method, extra) in choices(ideas).items():
        shapes = search.families(method, 0, tuple(extra))
        if method in search.GENERATED and not extra:
            shapes = ()
        work = folder / tag
        pin = content_hash([key, tag, shapes])
        with _lock(work):
            task = partial(
                protected_edit, work, pin, text, record, rows, entry, panel, shapes
            )
            data = locks.stage(work, "verified", pin, task)
        out["arms"][tag] = data
        print(folder.name, tag, data["status"], data.get("nmse"), flush=True)
    return folder.name, out


def link(old: dict, root: Path, reference: bool) -> tuple[dict, dict]:
    """Match conditions by parent identity across batches with shared labels."""
    plan = sealed_read(root / "plan.json")
    if plan["config"] != {g: i["artifact_sha256"] for g, (_, i) in old.items()}:
        raise ValueError("Different sources")
    idx = stage.read(root, stage.identity())
    matched = {}
    for group, (source, batch) in old.items():
        answers = run.suggestions(source, batch) if reference else {}
        for name, row in batch["tasks"].items():
            if "label" in row:
                matched[group, name] = {OLD: answers[row["label"]]} if reference else {}
    if not reference:
        answers = run.suggestions(root, idx)
        for k, task in idx["tasks"].items():
            g, n = task["group"], task["case"]
            if task["original"] != old[g][1]["tasks"][n]["label"]:
                raise ValueError("Misaligned parent")
            matched[g, n][task["arm"]] = answers[k]
        if any(set(v) != set(messages.ARMS) for v in matched.values()):
            raise ValueError("Missing prompt condition")
    return idx, matched


def evaluate(
    root: Path, family: Path, screen: Path, public: Path, mode: str, workers: int = 3
):
    """Fit each menu from the untouched parent prior to any control evaluation."""
    if mode not in ("reference", "new") or workers < 1:
        raise ValueError("Unknown evaluation plan")
    old = stage.archives(family, screen)
    idx, bindings = link(old, root, mode == "reference")
    path = root / mode
    code = identity()
    with _lock(path):
        pin = locks.pin(
            path,
            {
                "index": idx["artifact_sha256"],
                "mode": mode,
                "receipts": {g + "/" + n: v for (g, n), v in bindings.items()},
            },
            code,
        )
        jobs = []
        cases = {}
        for (g, n), ideas in bindings.items():
            source, batch = old[g]
            row = batch["tasks"][n]
            tag = g + "-" + row["label"]
            key = content_hash([pin, g, n, row, ideas])
            if g == "coupled":
                jobs.append((_multi, (path / tag, key, source, public, n, row, ideas)))
            else:
                jobs.append((_single, (path / tag, key, g, source, n, row, ideas)))
            cases[tag] = {"name": n, "group": g, "ideas": ideas}
        if len(jobs) != len(cases):
            raise ValueError("Duplicate training parent")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fn, job) for fn, job in reversed(jobs)]
            for future in futures:
                tag, result = future.result()
                cases[tag].update(result)
        if identity() != code:
            raise ValueError("Changed fitting code")
        return sealed_write(path / "summary.json", {"plan": pin, "cases": cases})


def controls(root: Path):
    """Open the six independent simulated schedules only after both choices exist."""
    code = identity()
    index = stage.read(root, stage.identity())
    data = {}
    for mode in ("reference", "new"):
        fitted, cfg = summary(root, mode)
        if (
            cfg["index"] != index["artifact_sha256"]
            or cfg["mode"] != mode
            or sealed_read(root / mode / "plan.json")["code"] != code
        ):
            raise ValueError("Different evaluation")
        data[mode] = fitted
    output = root / "controls"
    with _lock(output):
        pin = locks.pin(
            output, {m: t["artifact_sha256"] for m, t in data.items()}, code
        )
        results = {}
        for tag, old in data["reference"]["cases"].items():
            new = data["new"]["cases"][tag]
            if old["parent_hash"] != new["parent_hash"]:
                raise ValueError("Different baseline")
            if old["group"] != "control":
                continue
            rows, _ = positive.simulate(old["name"], 418, 6)
            result = {}
            for mode, trial in (("reference", old), ("new", new)):
                for method, arm in trial["arms"].items():
                    original = sealed_read(root / mode / tag / method / "result.json")
                    if original["artifact_sha256"] != arm["receipt"]:
                        raise ValueError("Unmatched control")
                    result[method] = positive.score(
                        original["value"]["selected"], rows, old["scale"]
                    )
            results[tag] = {"fresh": result, "schedules": content_hash(rows)}
        return sealed_write(output / "summary.json", {"plan": pin, "cases": results})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["reference", "new", "controls"])
    cli.add_argument("--workers", type=int, default=3)
    for opt in ("root", "family", "screen", "public"):
        cli.add_argument("--" + opt, type=Path, required=True)
    args = cli.parse_args()
    result = controls(args.root) if args.mode == "controls" else evaluate(**vars(args))
    print(result["artifact_sha256"])
