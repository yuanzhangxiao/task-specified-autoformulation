"""Rescore the same proposals under two explicitly labelled notation policies."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.equal_expansion import study
from scripts.graph_release import locks

from . import assess, experiment, notation, novelty, search, simulator

METHODS = ("20b", "combined")
MODES = ("definition", "coefficient_assumption")
PLAN = experiment.PLAN.with_name("PHASE_C_OPEN_EXPANSION_NOTATION.md")


def audit(forms: list[str]) -> list[dict]:
    out = []
    for text in forms:
        try:
            try:
                reading = notation.read(text)
            except ValueError:
                reading = notation.read(text, free_capitals=True)
            out.append({"mode": reading.mode, "normalized": reading.text})
        except ValueError:
            out.append({"mode": "unresolved", "normalized": text})
    return out


def _rerun(row: dict) -> dict:
    decisions = {**row["decisions"], "requested": row["extra"]}
    cache = {}
    train = None
    result = {}
    for k, decision in decisions.items():
        original = decision["call"]["forms"]
        interpretations = audit(original)
        entry = {"notation": interpretations}
        for i, mode in enumerate(MODES):
            forms = [
                r["normalized"] if r["mode"] in MODES[: i + 1] else text
                for r, text in zip(interpretations, original, strict=True)
            ]
            if forms == original:
                continue
            key = tuple(forms)
            if key not in cache:
                if train is None:
                    train = search.Training.make(row)
                cache[key] = {m: search.run_block(train, m, forms) for m in METHODS}
            entry[mode] = cache[key]
        result[k] = entry
    return result


def _setting(root: Path):
    plan, records = experiment.load(root)
    alt = novelty.load(root, records)
    setting = {
        "primary": plan["artifact_sha256"],
        "extra": alt["artifact_sha256"],
        "code": content_hash(
            [p.read_text() for p in (Path(__file__), Path(notation.__file__), PLAN)]
        ),
    }
    return setting, records


def train(root: Path) -> dict:
    cfg, rows = _setting(root)
    folder = root / "notation"
    with _lock(folder):
        pin = sealed_write(folder / "plan.json", cfg)["artifact_sha256"]
        items = {}
        for key, row in rows.items():
            result = locks.stage(
                folder, key, content_hash([pin, key]), lambda r=row: _rerun(r)
            )
            items[key] = content_hash(result)
        return sealed_write(folder / "choices.json", {"plan": pin, "items": items})


def _read(root: Path) -> tuple[dict, dict]:
    cfg, records = _setting(root)
    folder = root / "notation"
    saved = sealed_read(folder / "choices.json")
    if saved["plan"] != content_hash(cfg) or set(saved["items"]) != set(records):
        raise ValueError("Notation plan differs")
    all_choices = {}
    for key in records:
        d = sealed_read(folder / (key + ".json"))
        if d["plan"] != content_hash([saved["plan"], key]) or saved["items"][
            key
        ] != content_hash(d["value"]):
            raise ValueError("Notation fit changed")
        all_choices[key] = d["value"]
    return saved, all_choices


def score(root: Path) -> dict:
    saved, changes = _read(root)
    main, records = assess.load(root)
    data = []
    for i in range(len(records)):
        key = study.case(i)
        row = records[key]
        item = row["score"]
        any_replay = any(set(MODES).intersection(v) for v in changes[key].values())
        if any_replay:
            box = row["box"]
            law = simulator.draw()[i]
            p = search.Training.make(row).problem
            fresh = simulator.simulate(i, forecast=True)
            grids = tuple(assess._layout(box, fresh, k) for k in (32, 64))
            obs = np.array([r["targets"]["y"] for r in fresh])
        for j, v in changes[key].items():
            base = item["extra"] if j == "requested" else item["draws"][j]
            entry = {
                "case": key,
                "group": item["law"]["group"],
                "draw": j,
                "notation": v["notation"],
                "main": {m: base["scores"][m]["nmse"] for m in METHODS},
            }
            for mode in MODES:
                if mode not in v:
                    entry[mode] = entry["main"]
                    continue
                entry[mode] = {}
                for method in METHODS:
                    result = assess._score(
                        v[mode][method]["winner"], law, p, grids, obs, box["scale"]
                    )
                    entry[mode][method] = result["nmse"]
            data.append(entry)
    summary = {}
    for name, extra in (("open", False), ("requested", True)):
        rows = [r for r in data if (r["draw"] == "requested") == extra]
        outcome = {
            "syntax": dict(Counter(e["mode"] for r in rows for e in r["notation"]))
        }
        for mode in ("main", *MODES):
            for method in METHODS:
                pairs = [(r["main"][method], r[mode][method]) for r in rows]
                fails = sum(a is None or b is None for a, b in pairs)
                outcome[method + "_" + mode] = {"failed": fails}
                if not fails:
                    outcome[method + "_" + mode].update(
                        mean=mean(b for a, b in pairs),
                        improved=sum(b < a - 1e-10 for a, b in pairs),
                        worse=sum(a < b - 1e-10 for a, b in pairs),
                    )
        summary[name] = outcome
    return sealed_write(
        root / "notation" / "audit.json",
        {
            "plan": saved["artifact_sha256"],
            "scores": main["artifact_sha256"],
            "summary": summary,
            "details": data,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("fit", "score"))
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    print((train if args.action == "fit" else score)(args.root)["artifact_sha256"])
