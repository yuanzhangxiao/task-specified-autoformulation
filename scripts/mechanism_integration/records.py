"""Authenticated data for a post-selection comparison. No new model decisions."""

from __future__ import annotations

from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.model_discovery import evidence, inputs

from . import pools


def indexes(root: Path, pins: dict) -> dict:
    """Follow distinct public, decision, forecast and optional sensor commitments."""
    dev = root / "development"
    sensor = root / "physical"
    m = root / "measurements"
    training = ids.read(root / "training/lock.json", pins["training"])
    parity = ids.read(dev / "parity.json", pins["parity"])
    book = ids.read(dev / "lock.json", parity["lock"])
    scores = ids.read(dev / "scores/manifest.json", parity["scores"])
    predict = ids.read(dev / "predictions/manifest.json", scores["predictions"])
    ask = ids.read(dev / "requests/manifest.json", scores["requests"])
    orders = ids.read(sensor / "orders.json", pins["orders"])
    panel = ids.read(sensor / "manifest.json", orders["sensors"])
    interpretations = ids.read(
        sensor / "interpretations.json", panel["interpretations"]
    )
    answers = ids.read(m / "outcomes.json", pins["outcomes"])
    plans = ids.read(m / "designs.json", answers["designs"])
    tasks = book["tasks"]
    roster = {v["packet"] for v in tasks.values()}
    pairs = {f"{u}/{k}" for u in training["cases"] for k in roster}
    if (
        len(roster) != len(tasks)
        or parity["checks"].keys() != tasks.keys()
        or any(
            v["tasks"].keys() != tasks.keys() or v["lock"] != parity["lock"]
            for v in (scores, predict, ask)
        )
        or any(
            v["selection"] != pins["training"] for v in (book, panel, interpretations)
        )
        or any(set(training["cases"][u]) != roster for u in training["cases"])
        or any(set(v["mapping"]) != pairs for v in (orders, panel, interpretations))
        or any(
            set(v["mapping"]) != roster
            or v["interpretations"] != panel["interpretations"]
            for v in (answers, plans)
        )
        or predict["request"] != scores["requests"]
        or answers["sensors"] != panel[ids.DIGEST]
    ):
        raise ValueError("Different study rosters")
    return {
        "training": training,
        "parity": parity,
        "book": book,
        "scores": scores,
        "predict": predict,
        "ask": ask,
        "orders": orders,
        "panel": panel,
        "interpretations": interpretations,
        "answers": answers,
        "plans": plans,
    }


def validation(root: Path, idx: dict, key: str) -> dict:
    """Join requests, curves, observations and scores by slot."""
    phase = root / "development"
    tags = {label: idx[label]["tasks"][key] for label in ("ask", "predict", "scores")}
    ask, pred, score = [
        ids.read(phase / d / key / f, tags[tag])
        for tag, d, f in (
            ("ask", "requests", "questions.json"),
            ("predict", "predictions", "curves.json"),
            ("scores", "scores", "results.json"),
        )
    ]
    task = idx["book"]["tasks"][key]
    if (
        any(
            v["key"] != key or v["lock"] != idx["book"][ids.DIGEST]
            for v in (ask, pred, score)
        )
        or score["request"] != idx["ask"][ids.DIGEST]
        or score["predictions"] != idx["predict"][ids.DIGEST]
        or pred["request"] != tags["ask"]
        or set(score["scores"]) != set(task["choices"])
        or ask["request"]["packet"] != task["packet"]
    ):
        raise ValueError("Different validation questions")
    forecasts = pred["responses"]
    truth = {r["slot"]: r for r in score["truth"]["answers"]}
    val = {k: {e["slot"]: e for e in rows} for k, rows in score["scores"].items()}
    curves = {}
    for item in ask["request"]["batch"]:
        k = item["slot"]
        response = forecasts[k]
        row = response["forecasts"]
        if (
            k in curves
            or response["design"] != ids.content_hash(item["schedule"])
            or set(row) != set(val)
            or any(val[a][k]["event"] != truth[k]["event"] for a in val)
        ):
            raise ValueError("Duplicate or mislabeled curve")
        name = truth[k]["event"]
        curves[k] = {
            "event": name,
            "schedule": item["schedule"],
            "observed": truth[k]["targets"],
            "models": {
                a: {
                    "predicted": r["curve"]["targets"],
                    "score": val[a][k],
                    "fit": r["selected"],
                }
                for a, r in row.items()
            },
        }
    if (
        len(curves) != idx["book"]["events"]
        or curves.keys() != truth.keys()
        or len(curves) * len(val) != idx["parity"]["checks"][key]["scored"]
    ):
        raise ValueError("Incomplete forecasts")
    return curves


def source(folder: Path, r: dict, initial: dict, policy: str) -> list:
    """Trace the actual selected fit to typed nominations or a revision start."""
    branch = r["strategies"][policy]
    out = []
    if branch["charged"]:
        stamp = branch["last"]
        for i in (1, 0):
            prev = folder / policy
            records = ids.read(prev / f"round-{i}.json", stamp)
            plan = ids.read(prev / f"round-{i}-plan.json", records["plan"])
            stamp = plan["previous"]
            if branch["forecast"] in plan["slots"]:
                job = plan["slots"][branch["forecast"]]
                out.append(
                    {
                        "slot": branch["forecast"],
                        "origin": job["source"],
                        "label": job["family"],
                    }
                )
    for label in branch["source_slots"]:
        if label in initial["slots"]:
            entry = initial["slots"][label]
            out.append(
                {"slot": label, "origin": entry["origin"], "label": entry["label"]}
            )
    if not out:
        raise ValueError("Missing model provenance")
    return out


def condition(root: Path, idx: dict, pkt: str, mode: str) -> tuple:
    member = f"{mode}/{pkt}"
    fits = pools.location(root / "training", mode, pkt)
    audit = pools.location(root / "physical", mode, pkt)
    decision = ids.read(fits / "result.json", idx["training"]["cases"][mode][pkt])
    report = ids.read(
        fits / "interpretation.json", idx["interpretations"]["mapping"][member]
    )
    sensors = ids.read(audit / "sensors.json", idx["panel"]["mapping"][member])
    orders = ids.read(audit / "compatibility.json", idx["orders"]["mapping"][member])
    if (
        orders["sensors"] != sensors[ids.DIGEST]
        or orders["mapping"] != report["mapping"]
    ):
        raise ValueError("Changed coordinate comparisons")
    summary = evidence.review(decision, report, sensors)
    pool = ids.read(fits / "initial/pool.json", decision["pool"])
    menu = ids.read(fits / "initial/nominations.json", pool["nominations"])
    summary["reading"] = report["reading"]
    summary["computed"] = pool["computed"]
    summary["eligible"] = pool["eligible"]
    summary["groups"] = len(set(sensors["groups"]))
    summary["sketches"] = menu["positional"]["sketches"]
    for policy, row in summary["strategies"].items():
        step = decision["strategies"][policy]
        selected = step["selected"][step["forecast"]]
        row.update(
            origin=source(fits, decision, menu, policy),
            cost=selected["assessment"]["cost"],
            digest=ids.content_hash(selected["fit"]),
            retained=step["retained"],
            guard=step["switch_guard"],
        )
    return summary, sensors, orders


def rows(root: Path, idx: dict, key: str) -> list:
    path = root / "entry/inputs" / idx["book"]["tasks"][key]["packet"]
    if inputs.files(path) != idx["book"]["tasks"][key]["files"]:
        raise ValueError("Changed original training data")
    return read_json(path / "train.json")["value"]["rows"]
