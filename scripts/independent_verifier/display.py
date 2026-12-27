"""Compact report records, assembled downstream of independent selection."""

from __future__ import annotations

from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.process_evidence import review

from . import figures, link, outcomes, sources, training


def records(entry: dict) -> dict:
    """Keep the grading display separate from the numerical evidence files."""
    models = entry["models"]
    report = entry["selection"]["effects"]["declared"]
    eligible = set(report["qualified"])
    return {
        n: {
            "loss": m["loss"],
            "cost": m["cost"],
            "per_mode": {k: r["grade"] for k, r in m["cases"].items()},
            "grade": m["cases"]["effects"]["grade"],
            "binding": [
                {
                    k: v
                    for k, v in c.items()
                    if k
                    in {
                        "kind",
                        "source",
                        "target",
                        "citation",
                        "quote",
                        "basis",
                        "status",
                        "role",
                    }
                }
                for c in m["cases"]["effects"]["checks"]
            ],
            "eligible": n in eligible,
            "near": n in report["band"],
        }
        for n, m in models.items()
    }


def indexes(item: dict) -> dict:
    ret = {k: outcomes.view(item, k) for k in outcomes.VIEWS}
    return ret | {
        k: item[k]
        for k in ("pool", "models", "dropped", "band", "incomplete", "executable")
    }


def checked_program(s: sources.Records, key: str) -> dict:
    record = s.specs[key]
    return {k: record[k] for k in ("aliases", "bullets", "formal", "coverage")}


def old_task(s: sources.Records, k: str, x: dict) -> dict:
    v = s.panel[k]
    models = records(v)
    for slot, item in models.items():
        old = s.earlier[k]["models"][slot]["cases"]["effects"]
        item.update(
            {
                "eq": s.catalog[k][slot],
                "open": x["role"][slot]["scope"],
                "behavior": s.behavior[k]["models"][slot]["entries"],
                "prior": outcomes.reading_grades(
                    old, v["models"][slot]["cases"]["effects"], not x["incomplete"]
                ),
            }
        )
    return {
        "name": s.names[k],
        "system": s.design[s.curves[k]["token"]]["system"],
        "program": k,
        "models": models,
        "contrasts": s.behavior[k]["contrasts"],
        "curves": figures.pool(s, k),
        "result": indexes(x),
        "original": v["primary"],
    }


def fresh_task(
    s: sources.Records,
    k: str,
    graded: dict,
    picks: dict,
    receipts: dict,
    alternate: dict,
) -> dict:
    """Simulate actual decisions and any unmatched alternate from the scale audit."""
    t = training.receive(s.root / "packets" / k)
    slots = set()
    for scope in outcomes.VIEWS:
        view = outcomes.view(picks, scope)
        slots.update(
            view[member]
            for member in ("forecast", "reference", "choice", "original_science")
        )
    suggestions = alternate.get(k)
    if suggestions:
        slots.add(suggestions["alternative"])
    required = sorted(slots - {None})
    entries = records(graded)
    traces = {}
    details = {}
    for n in required:
        f = receipts[n]
        entry = entries[n]
        entry.update(
            {
                "open": picks["role"][n]["scope"],
                "eq": review.render(t.brief, t.data.info, f),
            }
        )
        traces[n] = figures.packed(figures.fitted(t, f))
        details[n] = entry
    return {
        "program": graded["code"],
        "models": details,
        "curves": figures.schedules(t) | {"predicted": traces},
        "alternate": suggestions,
        "result": indexes(picks),
    }


def inspection(
    s: sources.Records,
    p: dict,
    graded: dict,
    summary: dict,
    fits: dict,
    stable: list,
    cache: Path,
):
    """Write inspections independently. Refuse charts from another program."""
    pins = [
        sources.CURVES,
        sources.CATALOG,
        sources.EXTERNAL,
        link.ORIGINAL,
        ids.sha(Path(figures.__file__)),
        ids.sha(Path(__file__)),
        ids.sha(Path(review.__file__)),
        ids.sha(Path(outcomes.__file__)),
    ]
    alternate = {r["key"]: r for r in stable}
    archived, transfer = {}, {}
    folder = cache / ids.content_hash(pins)
    folder.mkdir(exist_ok=True, parents=True)
    for k, row in p["rows"].items():
        stamp = ids.content_hash([k, row, s.names[k]])
        archived[k] = locks.stage(
            folder,
            "fixed_" + k,
            stamp,
            lambda q=k, a=row: {"content": figures.payload(old_task(s, q, a))},
        )["content"]
    for k, row in summary["rows"].items():
        stamp = ids.content_hash([graded[k][ids.DIGEST], k, row, alternate.get(k)])
        transfer[k] = locks.stage(
            folder,
            k,
            stamp,
            lambda q=k, a=row: {
                "content": figures.payload(
                    fresh_task(s, q, graded[q], a, fits[q], alternate)
                )
            },
        )["content"]
    return {"primary": archived, "fresh": transfer}
