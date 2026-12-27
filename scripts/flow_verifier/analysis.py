"""Analysis of the sealed training receipts. This module never chooses a model."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.independent_verifier import figures

from . import audit, corpus, display, fresh, observable, precision, tables, tradeoff

PRESENTATION = "f23d2d86c15f54dd03507fc3c5a6a5607656fc936c1485c144f56542cf7e80aa"

PLOTS = "da55456789b3e90f7d5232ef32b688605bc7f85af7eff7430122ec391899ae0b"
FIRST = "b9c57e44fd1e1aca49e59924dc3dce3d821668de7f392c58db38dd0f06bd63df"
SECOND = "0b955761c7f516639c4513039d3a47569ae289cb047b4f1aaab6fbdaec315964"
SIMULATED = "0003c3d564a6b260901d484639bb971b26d26e4f3d6ac7bcc18ccdf6243ff566"


def controls(folder: Path, base: Path, panels: dict):
    """The first attempt, follow-up, and final control checks are separate."""
    first = ids.read(folder / "controls-first/index.json", FIRST)["results"]
    paired = ids.read(folder / "paired/matched.json", SECOND)["panels"]
    prior = {r["id"]: r["result"]["status"] for r in first}
    rows = []
    for k, h in zip(("controls", "followup"), audit.method()["challenge"], strict=True):
        file = base / corpus.READING / k / "controls.json"
        if ids.sha(file) != h:
            raise ValueError("Unexpected control readings")
        cases = json.loads(file.read_bytes())["cases"]
        for source, old, new in zip(cases, paired[k], panels[k], strict=True):
            if (
                len({r["id"] for r in (source, old, new)}) != 1
                or len({r["expected"] for r in (source, old, new)}) != 1
            ):
                raise ValueError("Unpaired expectations")
            label = source["id"]
            status = new["observed"]["status"]
            rows.append(
                {
                    "panel": k,
                    "id": label,
                    "kind": old["kind"],
                    "expected": source["expected"],
                    "first": prior.get(label),
                    "paired": old["result"]["status"],
                    "final": status,
                    "match": source["expected"] == status,
                    "explanation": source["explanation"],
                    "input": tables.packed(source["test"]),
                    "evidence": tables.packed(new["observed"]),
                }
            )
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Ambiguous control ID")
    return rows


def individual(p: dict, figures_by_slot: dict, checks: dict, extra: str | None):
    """Keep detailed proofs available next to the model that was assessed."""
    slots = fresh.slate(p)
    named = set(p["models"] if p["panel"] == "archive" else slots)
    if extra:
        named.add(extra)
    if set(checks) != set(slots):
        raise ValueError("Unpaired interface roster")
    return {
        "equations_shown": sorted(named),
        "candidates": {
            k: {
                col: m[col]
                for col in (
                    "checks",
                    "optional",
                    "eligible",
                    "loss",
                    "grade",
                    "previous",
                    "both",
                    "initial",
                    "before_audit",
                    "penalties",
                    "cost",
                )
            }
            | (
                {"features": m["features"], "returns": m["returns"]}
                if k in named
                else {}
            )
            for k, m in p["models"].items()
        },
        "observations": p["observations"],
        "program": p["program"],
        "charts": {
            k: v for k, v in figures_by_slot.items() if k in slots or k == extra
        },
        "separate": {k: v["same"] for k, v in checks.items()},
    }


def precision_table(rows: list[dict]):
    result = []
    for row in rows:
        for p in row.get("points", []):
            result.append(
                {
                    "pool": row["pool"],
                    "candidate": row["slot"],
                    "actor": row["actor"],
                    "check": row["index"],
                    "original_status": row["baseline"],
                    "every_step": row["all"],
                    "substeps": row["steps"],
                    **{
                        k: v
                        for k, v in p.items()
                        if k not in {"chart", "rk", "adaptive", "radius"}
                    },
                    "radius": tables.packed(p.get("radius")),
                    **{
                        mode + "_" + k: v
                        for mode in ("rk", "adaptive")
                        for k, v in p.get(mode, {}).items()
                    },
                }
            )
    return result


def answers(pools, tests):
    """Disclose any mismatch, without changing decisions on this account."""
    return [
        {
            "pool": key,
            "candidate": name,
            "kind": row["kind"],
            "same": row["same"],
            "recomputed": tables.packed(row["fresh"]),
            "recorded": tables.packed(
                {
                    r: fresh.marks(pools[key]["models"][name][r])
                    for r in ("checks", "optional")
                }
            ),
        }
        for key, rows in tests.items()
        for name, row in rows.items()
    ]


def description(inputs, pools, rows, config):
    """Aggregate by disjoint roles. Repeated observations never count as new tasks."""
    readings = rows["public_statements"]
    modes = Counter(
        q["actor"] if q["actor"] in ("internal", "none") else "measured"
        for lines in inputs.programs.values()
        for line in lines.values()
        for q in line["claims"]
        if q["role"] != "optional"
    )
    baseline = {}
    richer = {}
    for p in pools.values():
        code = p["code"]
        if (
            baseline.setdefault(code, p["old_complete"]) != p["old_complete"]
            or richer.setdefault(code, p["complete"]) != p["complete"]
        ):
            raise ValueError("Inconsistent interpretation of a repeated prompt")
    if baseline.keys() != inputs.programs.keys():
        raise ValueError("Incomplete interpretation roster")
    return {
        "comparison": tables.summary(rows["decisions"]),
        "readings": {
            "statements": len(readings),
            "tasks": len(richer),
            "prior_complete": sum(baseline.values()),
            "complete": sum(richer.values()),
            "gained": sum(v and not baseline[k] for k, v in richer.items()),
            "lost": sum(v and not richer[k] for k, v in baseline.items()),
            "actors": dict(modes),
            "claims": sum(modes.values()),
        },
        "calibration": config["calibration"],
        "rows": {k: len(v) for k, v in rows.items()},
        "interface": dict(
            Counter("agrees" if t["same"] else "different" for t in rows["public_api"])
        ),
        "counts": {
            k: dict(Counter(r["grade"] for r in rows["candidates"] if r["panel"] == k))
            for k in corpus.PANELS
        },
    }


def prepare(root: Path, base: Path, interface: str):
    info, pools, charts, examples = audit.load(root, display.ASSESSMENT)
    solvers = precision.load(root, pools, audit.OBSERVATIONS, display.SENSITIVITY)
    replay = fresh.load(root, display.ASSESSMENT, interface, pools)
    decisions = observable.load(root, display.ASSESSMENT, PRESENTATION, pools)
    inp = corpus.Inputs.load(base)
    if pools.keys() != inp.jobs.keys():
        raise ValueError("Different cases")
    sheets = tables.produce(inp, pools, replay)
    comparison = tradeoff.attach(pools, decisions, sheets)
    extra = {
        r["pool"]: r["new_lead"]
        for r in sheets["decisions"]
        if r["presentation"] == "replaced"
    }
    series = display.load(root, PLOTS, pools.keys())
    tradeoff.add_curves(inp, extra, series)
    sheets["solver"] = precision_table(solvers)
    sheets["public_api"] = answers(pools, replay)
    sheets["controls"] = controls(root, base, examples)
    simulated = ids.read(root / "calibration/results.json", SIMULATED)["results"]
    sheets["calibration"] = [{"method": k, **v} for k, v in simulated.items()]
    receipts = {
        "assessment": display.ASSESSMENT,
        "initial_controls": FIRST,
        "paired_controls": SECOND,
        "readouts": audit.OBSERVATIONS,
        "precision": display.SENSITIVITY,
        "coverage": SIMULATED,
        "interface": interface,
        "plots": PLOTS,
        "presentation": PRESENTATION,
        "participant_source": corpus.SUPPLIED,
        "cohorts": corpus.provenance(),
    }
    summary = description(inp, pools, sheets, info) | {
        "receipts": receipts,
        "presentation": comparison,
    }
    content = {
        "summary": summary,
        "conditions": sheets["decisions"],
        "statements": sheets["public_statements"],
        "controls": sheets["controls"],
        "calibration": simulated,
        "features": sheets["event_summary"],
        "series": series,
        "details": {
            k: figures.payload(
                individual(p, charts.get(k, {}), replay[k], extra.get(k))
            )
            for k, p in pools.items()
        },
        "solvers": figures.payload(solvers),
    }
    return summary, sheets, content
