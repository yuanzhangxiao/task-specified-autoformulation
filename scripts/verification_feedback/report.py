"""Render a local, self-contained scientific audit from sealed comparison records."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import overlap, panels, prefix, review, tables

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


def why(row: dict) -> list[str]:
    """Describe concrete witnesses, keeping a possible route distinct from proof."""
    e = row.get("evidence") or {}
    show = []
    if "matched" in e and "reproduced" in e:
        show.append(
            f"Matched return directions on {e['reproduced']} of {e['matched']} pairs."
        )
    if "witness" in e:
        candidates = [("Witness", e["witness"])]
    else:
        candidates = [("Candidate", q) for q in e.get("alternatives", [])]
    for label, trial in candidates:
        if not isinstance(trial, dict):
            continue
        if trial.get("legs") and trial.get("path"):
            route = " → ".join(trial["path"])
            signs = " then ".join(trial["legs"])
            show.append(f"{label} route {route} with signs {signs}.")
        if "integrator" in trial:
            noun = "an accumulator" if trial["integrator"] else "no pure accumulator"
            show.append(f"{label} {trial['actor']} has {noun} in this realization.")
    if e.get("basis") == "same_loss_rate":
        show.append(
            f"Process {e['index'] + 1} depletes {row['target']} and {e['actor']} "
            "with one active rate."
        )
    for hit in e.get("entries", []):
        if isinstance(hit, dict) and {"donor", "entry", "result"} <= hit.keys():
            desc = hit["result"].replace("_", " ")
            show.append(f"Entry {hit['donor']} → {hit['entry']} was {desc}.")
    for q in e.get("routes", []):
        if isinstance(q, dict) and q.get("path") and q.get("polarity"):
            show.append(f"Route {' → '.join(q['path'])} has sign {q['polarity']}.")
    return list(dict.fromkeys(show))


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
    } | {"refined": bool(r.get("refinement")), "details": why(r)}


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


def prior_results(root: Path, spec: dict, prior: tuple[Path, str, str]) -> dict:
    """Only juxtapose scores tied to the two training runs in the comparison."""
    first, pin, check = prior
    pair = ids.read(root / "comparison/fits.json", check)
    old, _, systems = review.read(first, pin)
    for path, config, key in ((first, old, "original"), (root, spec, "corrected")):
        lock = ids.read(path / "development/lock.json", config["lock"])
        audit = ids.read(path / "repeated/index.json", pair[key])
        if lock["selection"] != audit["fit"] or lock["supplement"] != audit["control"]:
            raise ValueError("Unpaired forecast and training replication")
    models = [x for k, row in systems.items() for x in tables.errors(k, row)[2]]
    return {
        "audit": pair["comparison"],
        "review": pin,
        "pair": check,
        "models": [row for row in models if row["role"] == "forecast"],
        "summary": tables.main_scores(models, set(systems)),
    }


def response_losses(records: dict) -> dict:
    """A retained requirement can still hide a lost individual response."""

    def key(r):
        return (r["panel"], r["system"], r["parent"], r["method"], r["slot"])

    lost = {
        key(r)
        for r in records["findings"]
        if r["lost_returns"] and r["protected"] and r["method"] != "guard"
    }
    starts = [r for r in records["attempts"] if key(r) in lost]
    if len(starts) != len(lost):
        raise ValueError("Unmatched return evidence")
    return {
        "count": len(starts),
        "passing": sum(r["passes"] for r in starts),
        "competitive": sum(r["competitive"] for r in starts),
    }


def singles(rows: list[dict], samples: dict) -> dict:
    """Join auxiliary choices by both pool and anchor. Slot names alone recur."""
    cases = {(c["panel"], c["system"], c["parent"]): c for c in samples.values()}
    if len(cases) != len(samples):
        raise ValueError("Repeated anchor")
    expected = {(*key, arm) for key, c in cases.items() for arm in c["details"]}
    found = {}
    for row in rows:
        key = tuple(row[k] for k in ("panel", "system", "parent", "method"))
        if key not in expected:
            raise ValueError("Duplicate or unexpected isolated decision")
        expected.remove(key)
        c = cases[key[:-1]]
        if (
            row["starting_grade"] != c["before"]["grade"]
            or float(row["parent_loss"]) != c["before"]["loss"]
            or row["selected_grade"] not in {"supported", "unresolved", "conflicting"}
        ):
            raise ValueError("Different starting fit or grade")
        found.setdefault(key[:-1], {})[key[-1]] = {
            "choice": row["choice"],
            "grade": row["selected_grade"],
            "loss": float(row["selected_loss"]),
        }
    if expected:
        raise ValueError("Incomplete isolated decisions")
    return {
        k: found[(c["panel"], c["system"], c["parent"])] for k, c in samples.items()
    }


def study(root: Path, pin: str, cases_pin: str, tab: str, prior=None, isolated=None):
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
    old = prior_results(root, spec, prior) if prior else None
    if old and {r["system"] for r in old["models"]} != set(datasets):
        raise ValueError("Different systems in the original comparison")
    trial, extra = None, {}
    if isolated:
        base = root / "isolated"
        info = ids.read(base / "index.json", isolated)
        path = base / "one_parent.csv"
        if (
            info["account"] != spec["account"]
            or info["lock"] != spec["lock"]
            or ids.sha(path) != info["files"][path.name]
        ):
            raise ValueError("Isolated study does not match the training comparison")
        with path.open(newline="", encoding="utf-8") as fp:
            trial = singles(list(csv.DictReader(fp)), samples)
        extra["isolated"] = isolated
    return {
        "prior": old,
        "isolated": trial,
        "overlap": overlap.analyze(records)[1],
        "lost": response_losses(records),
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
        "seals": spec | extra | {"casebook": cases_pin, "tables": tab, "review": pin},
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
    cli.add_argument("--isolated")
    cli.add_argument("--compare", nargs=3, metavar=("ROOT", "REVIEW", "PAIR"))
    a = cli.parse_args()
    old = (Path(a.compare[0]), *a.compare[1:]) if a.compare else None
    data = study(a.root, a.review, a.cases, a.tables, old, a.isolated)
    print(output(a.root, data, a.smoke))
