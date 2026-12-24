"""Verify the two supplementary trials and prepare their offline reader."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks, release
from scripts.latent_predictions import forecast

from . import (
    decide,
    evidence,
    issue,
    library_trial,
    open_trial,
    refit,
    score,
    shortlist,
)


def head_to_head(rows: dict, source: str, other: str) -> dict:
    """Compare the two prompt policies when each returns a usable candidate."""
    result = Counter()
    for row in rows.values():
        blocks = {}
        for v in row["choices"]:
            if v["source"] != source or v["arm"] not in ("competing", other):
                continue
            arms = blocks.setdefault((v["mode"], v["seed"]), {})
            if v["arm"] in arms:
                raise ValueError("Duplicate opportunity")
            arms[v["arm"]] = v["either"]
        for group in blocks.values():
            if set(group) != {"competing", other}:
                raise ValueError("Incomplete block")
            a, b = group["competing"], group[other]
            if a and b:
                category = score.compare(row["val"], b, a).get("practical", "unscored")
            else:
                category = "only_competing" if a else "only_other" if b else "neither"
            result[category] += 1
    return dict(result)


def _values(cache: Path, key: str, part: str) -> dict:
    record = locks.sealed_read(cache / key / (part + ".json"))
    if record["plan"] != key:
        raise ValueError("Wrong cache entry")
    return record["value"]


def _extract(
    root: Path,
    phase: str,
    graph: str,
    link: dict,
    setup: dict,
    row: dict,
    events: list,
    context: dict,
    bank: dict,
) -> dict:
    """Reconstruct the hashed array of trajectories without fitting again."""
    training = phase == "train"
    data = {}
    for name in row["calls"] if training else row["params"]:
        params = None if training else row["params"][name]
        spec = bank[name]
        if "loss" in spec:
            key = content_hash(
                [context, graph, link, setup["calibration"], events, params, name, spec]
            )
            entry = _values(root / "balance_cache", key, "entry")
        else:
            key = refit.cache_key(graph, setup[ids.DIGEST], spec, name, refit.code())
            if training:
                entry = _values(root / "train_cache", key, "fit")
            else:
                key = content_hash(
                    [
                        key,
                        context["index"],
                        events,
                        params,
                        ids.sha(Path(issue.__file__)),
                    ]
                )
                entry = {"fitted": _values(root / "val_cache", key, "issued")}
        data[name] = entry
    return data


def append_curves(panel: dict, metrics: dict, records: dict, target: str, subset: set):
    """Never replace a previously reported result by one with different values."""
    for name in subset:
        metric = metrics[name]
        scores = panel["scores"]
        if name in scores:
            if scores[name]["nmse"] != metric["nmse"]:
                raise ValueError("Different repeated fit")
        else:
            scores[name] = {
                k: metric.get(k)
                for k in ("nmse", "params", "warnings", "targets", "gap")
            }
        if name not in records:
            if metric["nmse"] is not None:
                raise ValueError("Missing recorded simulation")
            continue
        curves = records[name]["fitted"]["curves"]
        if curves:
            for event, y in zip(panel["events"], curves, strict=True):
                samples = [float(format(x, ".8g")) for x in y[target]]
                if event["curves"].setdefault(name, samples) != samples:
                    raise ValueError("Different repeated trajectory")


def extended(
    root: Path,
    prev: Path,
    pin: str,
    decision: str,
    pairs: str,
    graphs: dict,
    *,
    whole_equation: bool = False,
) -> dict:
    """Verify selection, timing, prior choices and graph-specific trial identities."""
    stage = "whole" if whole_equation else "extended"
    folder = root / stage
    report = ids.read(folder / "scores.json", pin)
    issued = ids.read(folder / "issued.json", report["issued"])
    dec = ids.read(folder / "decisions.json", issued["choice"])
    plan = ids.read(folder / "plan.json", dec["plan"])
    if (
        plan["decision"] != decision
        or plan["audit" if whole_equation else "pairs"] != pairs
        or (whole_equation and plan["source"] != ids.sha(Path(open_trial.__file__)))
        or plan["code"] != library_trial.versions()
    ):
        raise ValueError("Wrong forecast experiment")
    prior, data = decide.verify(root / "synthesis", prev, decision)
    _, method, links, old, db, *_ = data
    val, _, schedules, _ = forecast.schedules(method)
    rows = report["rows"]
    if (
        val[ids.DIGEST] != issued["index"]
        or graphs.keys() != rows.keys()
        or report["summary"] != shortlist.summarize(rows)
    ):
        raise ValueError("Changed forecasts")
    counts = Counter()
    for k, row in rows.items():
        link = links[k]
        public = method["tasks"][link["case"]]["binding"]["public"]
        text, observations = release.packet(design.ROOT / "compiled" / link["case"])
        if (
            content_hash([text, observations]) != public
            or row != dec["rows"][k] | {"val": row["val"]}
            or row["choices"]
            != shortlist.select(
                plan["groups"][db["mapping"][k]],
                row["train"],
                prior["rows"][k]["selected"]["original"],
            )
        ):
            raise ValueError("Different training choices")
        entries = set(row["calls"])
        counts["fits"] += len(entries)
        counts["usable"] += sum(
            bool(evidence.choose(row["train"], [name])) for name in entries
        )
        panel = graphs[k]
        extra = entries - panel["train"]["scores"].keys()
        counts["extra"] += len(extra)
        panel[stage] = {"extra": sorted(extra), "choices": row["choices"]}
        for split in ("train", "val"):
            if split == "train":
                events = [inputs(r) for r in observations]
                context = plan["context"]
                expected = row["fits"]
            else:
                events = schedules[public]
                context = {n: issued[n] for n in ("choice", "split", "index")}
                expected = issued["records"][k]
            curves = _extract(
                root, split, k, link, old[k][0], row, events, context, plan["library"]
            )
            if content_hash(curves) != expected:
                raise ValueError("Changed library comparison")
            append_curves(
                panel[split], row[split], curves, link["item"]["target"], entries
            )
    return {
        "counts": dict(counts),
        "summary": report["summary"],
        "matched": {}
        if whole_equation
        else {
            g: {
                s: {
                    a: head_to_head(
                        {
                            k: v
                            for k, v in rows.items()
                            if v["extra"] == (g == "additional")
                        },
                        s,
                        a,
                    )
                    for a in ("two", "independent")
                }
                for s in arms
            }
            for g, arms in report["summary"].items()
        },
        "library": plan["library"],
    }
