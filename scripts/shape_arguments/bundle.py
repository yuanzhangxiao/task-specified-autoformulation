"""Build a post-selection data pack with trajectories, equations and decisions."""

from __future__ import annotations

import argparse
import io
from collections import Counter
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.curve_families import prepare
from scripts.open_expansion import assess, report

from . import (
    audit,
    competition_review,
    diagnostics,
    metrics,
    nominate,
    panel,
    policies,
    precision,
    transfer_review,
)


def public_data(folder: Path, parents: Path) -> dict:
    """Use only frozen benchmark training parents and previously verified rollouts."""
    scores = sealed_read(folder / "replay" / "scores.json")["value"]
    tasks = prepare.check(parents)["tasks"]
    status = {k: r["status"] for k, r in tasks.items()}
    if {k for k, v in status.items() if v == "eligible"} != {
        r["name"] for r in scores["cases"].values()
    }:
        raise ValueError("Unmatched set of transfer tasks")
    result = {}
    for name, entry in scores["cases"].items():
        score = sealed_read(folder / "replay" / (name + ".json"))["value"]
        if score != entry:
            raise ValueError("Changed transfer replay")
        task = tasks[entry["name"]]
        snapshot = prepare.snapshot(parents, task)
        initial = snapshot["case"]["spec"]
        path = folder / "fit" / name
        raw = sealed_read(path / "initial.json")["value"]["curves"]
        det = entry["target"]
        events = [
            {
                "id": v["trajectory_id"],
                "time": v["time"],
                "observed": v["observed"][det],
            }
            for v in raw
        ]
        fitted = {}
        for m, v in entry["scores"].items():
            spec, curves = initial, raw
            if m != "parent":
                k = content_hash(v["expression"])
                trial = sealed_read(path / ("trial-" + k + ".json"))["value"]
                if trial["status"] == "improved":
                    curves = trial["evaluation"]["curves"]
                    spec = trial["model"]
            if content_hash(spec) != v["model"]:
                raise ValueError("Wrong submitted model")
            fitted[m] = spec["formula"]
            for e, row in zip(events, curves, strict=True):
                if (
                    row["trajectory_id"] != e["id"]
                    or row["time"] != e["time"]
                    or e["observed"] != row["observed"][det]
                ):
                    raise ValueError("Inconsistent event coordinates")
                e[m] = row["predicted"][det]
        result[name] = entry | {
            "events": events,
            "equations": fitted,
            "scales": {
                k: {p: snapshot["slots"][k][p] for p in ("center", "scale")}
                for k in entry["pair"]
            },
        }
    check = transfer_review.summarize(scores["cases"])
    if check != scores:
        raise ValueError("Different benchmark results")
    return scores | {
        "cases": result,
        "eligibility": status,
        "counts": dict(Counter(status.values())),
        "comparison": diagnostics.paired_public(result),
    }


def portable_model(entry: dict, additions: dict, raw: dict, links: dict) -> dict:
    """Add the exploratory competition trace without modifying primary decisions."""
    item = audit.case_data(entry)
    for j, draw in item["draws"].items():
        alt = additions[j]["lm_shape"]
        draw["models"]["compete"] = alt["model"]
        draw["scores"]["compete"] = alt["score"]
        draw["slots"]["compete"] = alt["menu"]
    lookup = {}
    for j, traces in links.items():
        for m, label in traces.items():
            lookup[content_hash(item["draws"][j]["models"][m])] = label
    layout = None
    for j, draw in item["draws"].items():
        model = draw["models"]["compete"]
        score = draw["scores"]["compete"]
        if score["status"] != "ok":
            continue
        key = content_hash(model)
        if key not in lookup:
            if layout is None:
                rows = [
                    {"time": raw["time"], "inputs": {"u": u, "v": v}}
                    for u, v in zip(raw["u"], raw["v"], strict=True)
                ]
                layout = assess._layout(entry["box"], rows, 32)
            start = raw["observed"][:, 0]
            arr = np.column_stack(
                (start, np.array(layout.predict(start.tolist(), model)))
            )
            label = "p" + str(len(raw))
            if label in raw:
                raise ValueError("Repeated plot id")
            raw[label] = arr
            lookup[key] = label
        links[j]["compete"] = lookup[key]
    return item | {"links": links}


def event_rows(key: str, item: dict, arrays: dict) -> list:
    """Cross-check each saved curve, then write one score per schedule."""
    result = []
    target = arrays["observed"]
    for j, data in item["draws"].items():
        for m, rec in data["scores"].items():
            base = {"case": key, "draw": j, "method": m, "status": rec["status"]}
            if rec["status"] != "ok":
                result.append(base)
                continue
            link = item["links"][j][m]
            pred = arrays[link]
            if not np.array_equal(pred[:, 0], target[:, 0]):
                raise ValueError("Different initial conditions")
            losses = np.mean(
                np.square((pred[:, 1:] - target[:, 1:]) / item["scale"]), axis=1
            )
            np.testing.assert_allclose(losses, rec["events"], atol=2e-12, rtol=1e-7)
            np.testing.assert_allclose(
                losses.mean(), rec["nmse"], atol=2e-12, rtol=1e-7
            )
            result.extend(
                base | {"curve": link, "schedule": i, "nmse": e}
                for i, e in enumerate(rec["events"])
            )
    return result


def _experiments(root: Path, rows: dict, scores: dict) -> tuple[dict, dict]:
    numeric = sealed_read(root / "precision" / "scores.json")
    if precision.summarize(numeric["cases"]) != numeric["value"]:
        raise ValueError("Failed numerical replay check")
    extra = root / "competition" / "evaluation"
    extended = sealed_read(extra / "scores.json")
    cases = {}
    for k in rows:
        saved = sealed_read(extra / (k + ".json"))
        if content_hash(saved["value"]) != extended["index"][k] or saved[
            "plan"
        ] != content_hash([extended["plan"], k]):
            raise ValueError("Changed exploratory results")
        cases[k] = saved["value"]
    if competition_review.summarise(scores["cases"], cases) != {
        k: extended[k] for k in ("summary", "case_means")
    }:
        raise ValueError("Different competition scores")
    return numeric, {
        "results": cases,
        "summary": extended["summary"],
        "case_means": extended["case_means"],
    }


def _sensitivity(folder: Path) -> dict:
    saved = sealed_read(folder / "scores.json")
    for k, v in saved["cases"].items():
        s = sealed_read(folder / (k + ".json"))
        if s["value"] != v or s["plan"] != content_hash([saved["plan"], k]):
            raise ValueError("Changed stress test")
    return saved


def inputs(box: dict, pair: list[str]) -> dict:
    """Write a minimal training packet without any evaluation fields."""
    case = box["case"]
    return {
        "target": case["target"],
        "decay": box["decay"],
        "pair": pair,
        "coordinates": {
            k: {n: v[n] for n in ("center", "scale")} for k, v in box["slots"].items()
        },
        "train": [
            {n: r[n] for n in ("time", "inputs", "targets")} for r in case["rows"]
        ],
    }


def pack(folder: Path, parents: Path) -> dict[str, bytes]:
    root = folder / "study"
    summary, rows, pin = audit.setup(root)
    replay = sealed_read(root / "replay" / "index.json")
    if replay["plan"] != pin or set(replay["items"]) != set(rows):
        raise ValueError("Wrong set of replayed decisions")
    numeric, extra = _experiments(root, rows, summary)
    supplemental = _sensitivity(folder / "sensitivity")
    unit_check = _sensitivity(root / "unit-check")
    public = public_data(folder / "transfer", parents)
    results, records, arrays, events, overview = {}, {}, {}, [], []
    for key, entry in rows.items():
        links, raw = audit.read_case(root / "replay", replay, key)
        item = portable_model(entry, extra["results"][key], raw, links)
        records[key] = item
        events.extend(event_rows(key, item, raw))
        for n, a in raw.items():
            buf = io.BytesIO()
            np.save(buf, a, allow_pickle=False)
            arrays[f"{key}_{n}.npy"] = buf.getvalue()
        c = summary["cases"][key]
        overview.append(
            {
                "case": key,
                "block": c["block"],
                "argument": c["group"],
                "rank": c["rank"],
                **c["means"],
                "compete": extra["case_means"][key]["compete"],
            }
        )
        results[key] = entry["plan"]["assignment"]["rankings"]
    training = {k: inputs(row["box"], records[k]["pair"]) for k, row in rows.items()}
    # A display example picked after the study. Never passed back to search.
    chosen = records["case-019"]["draws"]["2"]["operations"]
    example = nominate.Request.model_validate(
        training["case-019"]
        | {"operations": dict(zip(("first", "second", "third"), chosen, strict=True))}
    )
    summary.update(
        units=unit_check["summary"],
        precision=numeric["value"],
        competition=extra["summary"],
        per_case=extra["case_means"],
        sensitivity=supplemental["summary"],
        additional=diagnostics.additional(
            summary["cases"], records, extra["case_means"]
        ),
        methods=list(metrics.METHODS),
        library=list(policies.LIBRARY),
        preset=list(policies.PRESET),
        equation_groups=list(panel.GROUPS),
    )
    payload = {
        "summary": summary,
        "models": records,
        "rankings": results,
        "precision": numeric,
        "competition": extra,
        "sensitivity": supplemental,
        "units": unit_check,
        "synthetic-training": training,
        "example": example.model_dump(),
        "example-arguments": nominate.nominate(example),
        "packet-schema": nominate.Request.model_json_schema(),
        "training": public,
    }
    return {
        **{k + ".json": report._text(v).encode() for k, v in payload.items()},
        "forecasts.npz": report.archive(arrays),
        "events.csv": report._csv(events),
        "equations.csv": report._csv(overview),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("parents", type=Path)
    args = cli.parse_args()
    outputs = pack(args.folder, args.parents)
    outputs["MANIFEST.sha256"] = report.checks(outputs)
    tmp = args.folder / "bundle.partial"
    tmp.write_bytes(report.archive(outputs))
    tmp.replace(args.folder / "evidence.zip")
    print({k: len(v) for k, v in outputs.items()})
