"""Join immutable training diagnostics to earlier reviews after computation.

The input digests select the archived study. They never occur in any scientific
test, differentiation, simulation, candidate selection or numerical tolerance.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.formal_evaluation import identity as ids
from scripts.mechanism_scope import paired
from scripts.process_evidence import clauses

from . import (
    cohort,
    controls,
    measure,
    partition,
    portable,
    questions,
    stability,
    traces,
)

# Separate post-study regression. The experiment itself pins review.json.
LABEL_CHECK = "a583f28240b82249b96937995ef4b2b301e48d15612c33017aff3abe68f52083"


def pins():
    return json.loads(Path(__file__).with_name("review.json").read_text())


def _pairs(records):
    return {(k, t) for k, entries in records.items() for t in entries}


def assert_scope(blocks, expected):
    if any(_pairs(r) != expected for r in blocks):
        raise ValueError("Wrong review cohort")


def challenges(folder: Path, external: Path, pin: dict):
    packets = ids.read(external / "inputs.json", pin["inputs"])
    key = ids.read(external / "key.json", pin["key"])
    choices = ids.read(folder / "predictions.json", pin["predictions"])
    results = ids.read(folder / "controls.json", pin["control"])
    if (
        results["predictions"] != pin["predictions"]
        or results["key"] != pin["key"]
        or choices["inputs"] != pin["inputs"]
    ):
        raise ValueError("Misaligned comparisons")
    selected, answers = choices["choices"], key["answers"]
    if any(results[k] != v for k, v in controls.evaluate(selected, answers).items()):
        raise ValueError("Control reports differ")
    return results, [
        {"input": p, "estimate": selected[p["id"]], "answer": answers[p["id"]]}
        for p in packets["cases"]
    ]


def _strip(row):
    return {k: v for k, v in row.items() if k != "series"}


def join(item, part):
    """Keep the original proportions and precision flags on each comparison."""
    routes = {(v["source"], v["target"]): v for v in part.get("rows", [])}
    results = []
    for row in item["pairs"]:
        split = routes.pop((row["source"], row["target"]), None)
        if part["status"] == "computed" and (split is not None) != (
            "free" in row["measurements"]
        ):
            raise ValueError("Missing or mislabeled path")
        p = row | {
            "decomposition": _strip(split) if split else None,
            "bounds": {
                k: {"bound": v.bound, "onset": v.onset}
                for k, v in questions.bounds(row, split, item["endpoint"]).items()
            },
        }
        results.append(p)
    if routes:
        raise ValueError("Extra input path")
    return results


def _attach(row, part, events):
    """Preparation is stored separately by the sensitivity integrator."""
    trace = row["trace"]
    widths = [len(e["time"]) for e in events]
    if widths != trace["sizes"]:
        raise ValueError("Inconsistent time grids")
    for path in part.get("rows", []):
        (target,) = [
            r
            for r in trace["rows"]
            if (r["source"], r["target"]) == (path["source"], path["target"])
        ]
        for k, v in path["series"].items():
            arrays = np.split(np.asarray(v), np.cumsum(np.asarray(widths) - 1)[:-1])
            if [len(a) + 1 for a in arrays] != widths:
                raise ValueError("Wrong response length")
            target["series"][k] = np.concatenate(
                [np.r_[0.0, a] for a in arrays]
            ).tolist()
    return trace


def check_evidence(rows):
    """Reject a mismatch between analytic guarantees and resolved sampled signs."""
    for r in rows:
        e = r.get("effect")
        if not e:
            continue
        if (
            e["analytic"] in {"weak_bound", "proved"}
            and e["grid"] in {"opposite", "both_signs", "counterexample"}
        ) or (e["analytic"] == "ruled_out" and e["grid"] in {"one_sign", "witnessed"}):
            raise ValueError(
                "Investigate conflicting mathematical and numerical results"
            )


def _scope(g, key, study, part):
    old = g.old["models"][key]
    prior = paired.checks(
        old["process"], g.old["reading"]["coverage"]["cited_all_bullets"]
    )
    related = questions.companions(old, study, part)
    check_evidence(related)
    focus = g.old["choices"]["combined/primary"]
    if key == focus["key"] and prior["supported"] != focus["supported"]:
        raise ValueError("Prior grade changed")
    return {
        **study,
        "pairs": join(study, part),
        "companions": related,
        "old": prior,
        "slot": key,
        "selected": key == focus["key"],
        "paths": {k: v for k, v in part.items() if k != "rows"},
    }


def compile_data(base, archive, folder, external, earlier):
    """Verify every experiment roster before joining the independent judgments."""
    pin = pins()
    roster = cohort.load(base, archive)
    main = cohort.read(folder / "study", pin["all"], roster)
    parts = partition.load(folder / "routes", pin["all"], pin["paths"], roster)
    exact = stability.read(folder / "stability", pin["paths"], pin["precise"], parts)

    def tasks(where, k):
        return ids.read(folder / where / "manifest.json", pin[k])["tasks"]

    panel = tasks("traces", "traces")
    checks = tasks("refinement", "refined")
    change = tasks("change", "relabel")
    alternate = tasks("balanced", "stable")
    grid = tasks("resolution", "grid")
    selected = {(k, t) for k, g in roster.items() for t in g.labels}
    assert_scope([panel, checks, change], selected)
    assert_scope([alternate], set(exact))
    assert_scope(
        [grid],
        {
            (k, t)
            for k, c in main.items()
            for t, r in c.items()
            if r["max_discrepancy"] > measure.MESH
        },
    )
    panel_ids = ids.read(folder / "study/panel.json", pin["panel"])["tasks"]
    original = ids.read(folder / "study/all.json", pin["all"])["tasks"]
    assert_scope([panel_ids], selected)
    if any(panel_ids[k][t] != original[k][t] for k, t in selected):
        raise ValueError("Panel and full census differ")
    # Open earlier assessments and the independent controls only in the reporting layer.
    _, doc, curves = paired.index(archive / "review", paired.ORIGINAL)
    reviewed = ids.read(earlier, pin["review"])["tasks"]
    assert_scope(
        [reviewed], {(k, g.labels[t]) for k, g in roster.items() for t in g.labels}
    )
    scores, examples = challenges(folder, external, pin)
    cases = {}
    traces_by_case = {}
    for k, g in sorted(roster.items()):
        b = g.case.brief
        case = {
            "names": b.keys,
            "y": b.y,
            "u": b.u,
            "units": g.case.data.info,
            "claims": clauses.statements(b),
            "models": {},
        }
        events = [
            {j: r[j] for j in ("time", "inputs", "targets", "trajectory_id")}
            for r in g.case.rows
        ]
        series = {"events": events, "models": {}}
        for slot, study in main[k].items():
            row = parts[k][slot]
            split = exact.get((k, slot), row)
            fit = _scope(g, slot, study, split)
            deployed, _, signature = g.build(slot)
            if study["signature"] != signature["signature"]:
                raise ValueError("Equation identity differs")
            fit["equation"] = portable.record(deployed)
            fit["original_split"] = row["status"]
            if (k, slot) in exact:
                fit["precision_check"] = alternate[k][slot]
            if slot in grid.get(k, {}):
                fit["grid_check"] = grid[k][slot]
            if slot in g.labels:
                code = g.labels[slot]
                raw = traces.item(folder / "traces", panel[k][slot])
                if raw["check"]["outcome"] != checks[k][slot]["primary"] or len(
                    curves[k][code]
                ) != len(events):
                    raise ValueError("Incompatible review data")
                series["models"][slot] = {
                    "predicted": curves[k][code],
                    "trace": _attach(raw, split, events),
                }
                ref = reviewed[k][code]
                fit["review"] = {
                    "code": code,
                    "render": doc[k]["equations"][code]["render"],
                    "verdict": ref["verdict"],
                    "reason": ref["reason"],
                    "limitations": ref["limitations"],
                    "first": raw["check"],
                    "second": checks[k][slot]["secondary"],
                    "transformed": change[k][slot],
                }
            case["models"][slot] = fit
        cases[k] = case
        traces_by_case[k] = series
    return {
        "sources": pin,
        "label_check": ids.read(folder / "anonymous/manifest.json", LABEL_CHECK),
        "scores": scores,
        "controls": examples,
        "cases": cases,
    }, traces_by_case
