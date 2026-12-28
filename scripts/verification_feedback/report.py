"""Render a local, self-contained scientific audit from sealed comparison records."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import panels, prefix, review, tables

HERE = Path(__file__).parent


def public_titles(root: Path, tasks: dict):
    """Use the original report's titles in the display only."""
    path = root.parent / panels.REFERENCE / "tables" / "decisions.csv"
    with path.open() as fp:
        titles = {
            r["system"]: r["title"]
            for r in csv.DictReader(fp)
            if r["panel"] == "archive"
        }
    return {k: titles[k] for k in tasks}


def summary(r: dict):
    return {
        k: r[k]
        for k in (
            "citation",
            "kind",
            "role",
            "source",
            "target",
            "actor",
            "status",
            "basis",
            "missing",
        )
        if k in r
    } | {"refined": bool(r.get("refinement"))}


def digest_fit(r):
    return {
        k: r[k]
        for k in (
            "loss",
            "operator",
            "source",
            "slot",
            "grade",
            "id",
            "result",
            "change",
        )
        if k in r
    } | {"equations": r["fit"]["render"], "checks": [summary(c) for c in r["checks"]]}


def digest_case(record: dict, cap: dict):
    after = {}
    for arm, r in record["after"].items():
        if r["slot"] is None:
            after[arm] = r
        else:
            after[arm] = digest_fit(r) | {
                "prior": digest_fit(r["prior"]) if r["prior"] else None
            }
    return {k: record[k] for k in ("system", "panel", "parent", "roles")} | {
        "before": digest_fit(record["before"]),
        "after": after,
        "details": cap,
    }


def compact(packet: dict):
    """Share identical forecasts. Keep every point and full precision."""
    fits = {k: v["render"] for k, v in packet["fits"].items()}
    score = {}
    for code, v in packet["reports"].items():
        score[code] = {
            "checks": list(map(summary, v["checks"])),
            "coarse": list(map(summary, v["coarse"] or v["checks"])),
            "optional": list(map(summary, v["optional"])),
        }
    series = {}
    curves = {}
    for label in packet["policies"]:
        y = packet["validation"]["curves"][label]
        mark = ids.content_hash(y)
        if series.setdefault(mark, y) != y:
            raise ValueError("Colliding trajectories")
        curves[label] = mark
    data = packet["validation"]
    audit = {k: [v["fallback"] for v in rows] for k, rows in data["audit"].items()}
    return {
        k: packet[k]
        for k in ("channels", "requirements", "policies", "train", "sensitivity")
    } | {
        "fits": fits,
        "reports": score,
        "validation": {
            "series": curves,
            "curves": series,
            "nmse": data["nmse"],
            "observed": data["observed"],
            "fallbacks": audit,
        },
    }


def study(root: Path, pin: str, cases_pin: str, tab: str):
    spec, records, datasets = review.read(root, pin)
    index = ids.read(root / "tables/index.json", tab)
    if index["review"] != pin or any(
        ids.sha(root / "tables" / k) != v for k, v in index["files"].items()
    ):
        raise ValueError("Edited tables")
    cases = ids.read(root / "account/cases.json", cases_pin)
    if cases["tables"] != spec["account"] or cases["lock"] != spec["lock"]:
        raise ValueError("Different intervention or choice")
    models = []
    for task, row in sorted(datasets.items()):
        models.extend(tables.errors(task, row)[2])
    samples = {}
    for k, v in sorted(cases["cases"].items()):
        cap = {
            r["method"]: r
            for r in records["capacity"]
            if all(r[part] == v[part] for part in ("system", "panel", "parent"))
        }
        if cap.keys() != v["after"].keys():
            raise ValueError("Incomplete case record")
        samples[k] = digest_case(v, cap)
    calls = [r for r in records["attempts"] if r["operational"]]
    return {
        "titles": public_titles(root, datasets),
        "tasks": {k: compact(v) for k, v in datasets.items()},
        "cases": samples,
        "models": models,
        "decisions": records["decisions"],
        "summary": tables.main_scores(models, set(datasets)),
        "counts": tables.summary(records["capacity"], capacity=True),
        "prefixes": prefix.data(records)[1],
        "work": tables.summary(records["attempts"], capacity=False),
        "calls": [
            {
                k: r[k]
                for k in (
                    "method",
                    "system",
                    "panel",
                    "operator",
                    "kind",
                    "via",
                    "wave",
                    "start",
                    "slot",
                    "protected",
                    "competitive",
                    "eligible",
                    "loss",
                    "passes",
                    "in_static_graphs",
                )
            }
            for r in calls
        ],
        "seals": spec | {"casebook": cases_pin, "tables": tab, "review": pin},
    }


def safe(value) -> str:
    """JSON in an inert script element must never terminate it early."""
    return (
        json.dumps(
            value,
            separators=(",", ":"),
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )


def html(data, test=False):
    def content(name):
        return (HERE / name).read_text(encoding="utf-8")

    tpl = content("report.html")
    for key, file in (
        ("@CSS@", "report.css"),
        ("@JS@", "report.js"),
        ("@SMOKE@", "smoke.js"),
    ):
        if tpl.count(key) != 1:
            raise ValueError("Bad template")
        tpl = tpl.replace(key, content(file) if key != "@SMOKE@" or test else "")
    if tpl.count("@DATA@") != 1:
        raise ValueError("Missing data placeholder")
    return tpl.replace("@DATA@", safe(data))


def output(root, data, test=False):
    file = root / ("smoke.html" if test else "REPORT.html")
    part = file.with_suffix(".part")
    part.write_text(html(data, test), encoding="utf-8")
    part.replace(file)
    return ids.sha(file)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("review")
    cli.add_argument("cases")
    cli.add_argument("tables")
    cli.add_argument("--smoke", action="store_true")
    a = cli.parse_args()
    print(output(a.root, study(a.root, a.review, a.cases, a.tables), a.smoke))
