"""Subset authenticated training evidence for an offline scientific audit."""

from __future__ import annotations

import base64
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.formal_evaluation import identity as ids
from scripts.mechanism_effects import report as original_report

from . import axis_audit, language, metrics, study, supplement, sweep

CURVES = "8d5b5e2e26ea43b7bff4188a0676a3fd1c5b30a1c96c5e44a9a5996c180ae959"
MODELS = "b7f50f28648b0ea5d95df6ce3eb694cb5b734e6a0449fe615ca4652110fd02e7"
NAMES = Path(original_report.__file__).with_name("exhibits.json")


def archive(path: Path, digest: str) -> dict:
    if ids.sha(path) != digest:
        raise ValueError("Training display artifact changed")
    return json.loads(path.read_bytes())


def series(seq: list, n: int) -> str:
    """Encode full time grids in portable little-endian binary32 for display only."""
    a = np.asarray(seq, dtype="<f4")
    if n < 1 or a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError("Bad time-series length or range")
    return base64.b64encode(a.tobytes()).decode("ascii")


def training(c: dict) -> list[dict]:
    """Preserve the order that was used to reset each intervention."""
    result = []
    for e in c["events"]:
        t = e["time"]
        if len(t) < 2 or not np.all(np.diff(t) > 0) or not np.isfinite(t).all():
            raise ValueError("Invalid plotting grid")
        result.append(
            {
                "name": e["trajectory_id"],
                "time": t,
                "data": {
                    key: series(a, len(t))
                    for key, a in (e["inputs"] | e["targets"]).items()
                },
            }
        )
    if len({a["name"] for a in result}) != len(result):
        raise ValueError("Repeated schedule")
    return result


def traces(item: dict, plots: list, pairs: list) -> dict:
    """Transmit sensitivities separately from predictions in observed units."""
    trace = item["trace"]
    n = [len(r["time"]) for r in plots]
    slots = [(r["source"], r["target"]) for r in trace["rows"]]
    if (
        trace["sizes"] != n
        or len(slots) != len(set(slots))
        or set(slots) != {(r["source"], r["target"]) for r in pairs}
    ):
        raise ValueError("Mismatched probes or training events")
    indices = [0, *np.cumsum(n).tolist()]
    return {
        "forecasts": [
            {k: series(v, count) for k, v in row.items()}
            for row, count in zip(item["predicted"], n, strict=True)
        ],
        "answers": {
            r["source"] + "/" + r["target"]: {
                k: series(v, indices[-1])
                for k, v in r["series"].items()
                if k in {"direct", "via", "free", "frozen", "contrast"}
            }
            for r in trace["rows"]
        },
        "start": indices,
    }


def panel_model(slot, entry, summary, probe, record, chart, events, secondary):
    if (
        entry["slot"] != slot
        or not np.isclose(entry["training"], record["loss"], rtol=1e-14, atol=0.0)
        or bool(entry["selected"]) != summary["selected"]
        or entry["endpoint"] != probe["endpoint"]
    ):
        raise ValueError("Different reviewed realization")
    return {
        "display": entry["review"]["render"],
        "review": summary["review"],
        "loss": record["loss"],
        "winner": summary["selected"],
        "endpoint": entry["endpoint"],
        "original": record["cases"]["effects"],
        "earlier": metrics.verdict(record, "process"),
        "routes": metrics.verdict(record, "routes"),
        "verdict": metrics.verdict(record, "effects"),
        "proof": metrics.verdict(record, "analytic"),
        "secondary": secondary["cases"]["effects"] if secondary else None,
        "probe": probe["questions"],
        "pairs": probe["pairs"],
        "plot": traces(chart, events, probe["pairs"]),
    }


def describe(d: dict, scope: dict) -> dict:
    """Keep coverage gaps distinct from model-level unresolved findings."""
    select = d["selection"]["effects"]
    selected = select["primary"]
    slot = selected["key"]
    if not slot or slot not in select["band"]:
        raise ValueError("Missing in-band decision")
    cf = d["counterfactual"]
    return {
        "clauses": scope["checks"],
        "formal": scope["formal"],
        "inputs": scope["inputs"],
        "readings": scope["readings"],
        "issues": scope["issues"],
        "complete": scope["counts"],
        "coverage": scope["coverage"],
        "earlier": d["earlier"]["process"]["primary"],
        "primary": selected,
        "decision": select["decision"],
        "counter": {k: cf[k] for k in ("min_unresolved", "choice", "feasible")},
        "science": select["scientific"],
        "minimum": min(d["models"][s]["loss"] for s in select["qualified"]),
        "count": {
            name: len(select[name])
            for name in ("qualified", "band", "supported", "checklist_in_band")
        },
        "result": d["models"][slot]["cases"]["effects"],
    }


def cases(
    items,
    readings,
    scored,
    hypothetical,
    curves,
    reports,
    names,
    secondary,
    other_readings,
):
    """Join reviewed fits after grading. Keep the supplement roster private."""
    if not items.keys() == curves.keys() == reports.keys() == names.keys():
        raise ValueError("Different set of systems")
    output = []
    for k, label in names.items():
        initial = {
            slot: r
            for slot, r in scored["roster"][k].items()
            if r["group"] == "initial"
        }
        rep, c, studyrow = reports[k], curves[k], items[k]
        if initial.keys() != c["models"].keys() or studyrow["original"] not in initial:
            raise ValueError("Training plots and review roster differ")
        events = training(c)
        part = k.split("/")[0]
        originals = {
            s: panel_model(
                s,
                rep["models"][s],
                r,
                hypothetical[k][s],
                studyrow["models"][s],
                c["models"][s],
                events,
                secondary[k]["models"][s] if secondary else None,
            )
            for s, r in initial.items()
        }
        output.append(
            {
                "name": label,
                "main": describe(studyrow, readings["arms"]["main"][part]),
                "second": describe(secondary[k], other_readings["rules"][part])
                if secondary
                else None,
                "models": originals,
                "original": studyrow["original"],
                "aliases": rep["names"],
                "statements": rep["claims"],
                "events": events,
            }
        )
    return output


def questions_by_kind(data: dict) -> dict:
    """Count binding checks on each fitted model separately from exploratory probes."""
    grouped = defaultdict(Counter)
    for task in data.values():
        for row in task["models"].values():
            for check in row["cases"]["effects"]["checks"]:
                if check["role"] not in {"required", "forbidden"}:
                    raise ValueError("Nonbinding question in the scientific totals")
                group = grouped[check["kind"]]
                group["total"] += 1
                group[check["status"]] += 1
                if check.get("positive", {}).get("effect"):
                    group["intervention"] += 1
                    if check["basis"] in ("analytic", "training_grid"):
                        group[check["basis"]] += 1
    return {k: dict(v) for k, v in sorted(grouped.items())}


def agreement(votes: dict, repeat: dict, names: dict) -> list[dict]:
    """Compare verbatim sets of roles and properties without rescoring a ballot."""

    def summarize(receipt: dict):
        rows = {}
        for row in receipt["rows"]:
            if row["arm"] != "main":
                continue
            key = (row["key"], row["line"])
            if key in rows:
                raise ValueError("Duplicate statement")
            ballots = row["ballots"]
            valid = [b["answer"] for b in ballots if b["status"] == "parsed"]
            lists = Counter(
                tuple(sorted((r["role"], r["property"]) for r in a["items"]))
                for a in valid
                if a["items"]
            )
            rows[key] = (
                row["statement"],
                len(ballots),
                sum(a["coverage"] == "complete" for a in valid),
                lists,
            )
        return rows

    main, second = summarize(votes), summarize(repeat)
    if main.keys() != second.keys():
        raise ValueError("Unmatched statements")
    rows = []
    for key, (text, n, complete, lists) in main.items():
        phrase, count, other, choices = second[key]
        if (text, n) != (phrase, count) or not n:
            raise ValueError("Different statement or number of attempts")
        same = [k for k in lists if lists[k] == choices[k] == n]
        rows.append(
            {
                "system": names[key[0] + "/full"],
                "line": key[1],
                "n": n,
                "main": complete,
                "repeat": other,
                "identical": list(same[0]) if same else [],
            }
        )
    return rows


def view(s):
    return {
        "stats": {k: v for k, v in s["stats"].items() if k not in {"tasks", "changes"}},
        "classes": s["panel"]["classes"],
        "roles": {k: v for k, v in s["controls"].items() if k != "rows"},
        "usage": s["usage"],
        "changes": len(s["changed"]),
    }


def sensitivity(folder: Path, pin: str, assessment: str, manifest: str, data: dict):
    """Authenticate the post-decision sign audit without feeding it into selection."""
    root = folder / "axes"
    ref = ids.read(root / "manifest.json", pin)
    tag = ref["method"]
    run = ids.read(root / "method.json", tag)
    if (
        run["assessment"] != assessment
        or run["probes"] != manifest
        or ids.content_hash(axis_audit.method(assessment, manifest)) != tag
    ):
        raise ValueError("Unmatched orientation analysis")
    results = {}
    for k, g in ref["runs"].items():
        results[k] = {}
        for s, token in g.items():
            ticket = {"method": tag, "key": k, "slot": s}
            path = root / "runs" / (ids.content_hash(ticket) + ".json")
            r = ids.read(path, token)
            if ticket != r["ticket"]:
                raise ValueError("Switched fit in sign diagnostic")
            results[k][s] = r["computed"]
    if axis_audit.summarize(data, results) != ref["summary"]:
        raise ValueError("Axis totals changed")
    return ref["summary"], results


def gather(
    folder: Path,
    effects: Path,
    score: str,
    contrasts: str,
    neutral: str,
    extra: str | None,
    axes: str | None = None,
):
    s = ids.read(folder / "score.json", score)
    q = ids.read(folder / "sweep" / "score.json", contrasts)
    if q["assessment"] != s["assessment"]:
        raise ValueError("Mismatched verification runs")
    data, readings, votes = study.restore(folder, s["assessment"])
    independent = study.validate_witnesses(folder / "neutral", data, neutral)
    if metrics.summarize(data) != s["stats"]:
        raise ValueError("Inconsistent primary totals")
    probes = sweep.read(folder, s["assessment"], q["manifest"], data)
    extra_score = second = answers = None
    if extra:
        extra_score = ids.read(folder / "sentence" / "score.json", extra)
        second, answers, second_votes = supplement.read(
            folder, s["assessment"], extra_score["assessment"], data
        )
        if metrics.summarize(second) != extra_score["stats"]:
            raise ValueError("Inconsistent supplementary totals")
    names = json.loads(NAMES.read_bytes())["names"]
    sheet = cases(
        data,
        readings,
        s,
        probes,
        archive(effects / "curves.json", CURVES),
        archive(effects / "evidence.json", MODELS)["cases"],
        names,
        second,
        answers,
    )
    sign = None
    if axes:
        sign, rows = sensitivity(folder, axes, s["assessment"], q["manifest"], data)
        for k, system in zip(names, sheet, strict=True):
            for slot, reviewed in system["models"].items():
                answers = rows[k][slot].get("responses", {})
                reviewed["sensitive"] = [
                    c["kind"]
                    for c in reviewed["original"]["checks"]
                    if answers.get(
                        "/".join(c[x] for x in ("source", "target", "kind")), {}
                    ).get("sensitive")
                ]
    return (
        {
            "systems": sheet,
            "orientation": sign,
            "primary": view(s),
            "applied": questions_by_kind(data),
            "secondary": view(extra_score) if extra_score else None,
            "agreement": agreement(votes, second_votes, names) if extra else [],
            "sweep": q["counts"],
            "neutral": independent,
            "vocabulary": language.KINDS,
            "seals": {
                "primary": score,
                "questions": contrasts,
                "orientation": axes,
                "replay": neutral,
                "secondary": extra,
            },
        },
        data,
        second,
        names,
    )
