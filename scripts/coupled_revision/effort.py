"""Sensitivity under a stricter callback budget with distinct coefficient blocks."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import orion_coupled_fit
from scripts.graph_release import locks
from scripts.shape_screen import assemble

from . import ledger, numeric, placement, protocol, records, review, run, system, trial

PLAN = Path("docs/PHASE_C_COUPLED_REVISION_CONTROL.md")


def _code():
    return records.sources("effort", "ledger", "records") | {
        "control": content_hash(PLAN.read_text())
    }


def split(used: int, n=3) -> list[int]:
    if type(used) is not int or not 0 <= used <= n * trial.LIMIT or n < 1:
        raise ValueError("Invalid objective call count")
    q, r = divmod(used, n)
    return [q + int(i < r) for i in range(n)]


def fingerprint(model, slot: int, coords):
    return content_hash([model, trial.SLOTS[slot], sorted(coords)])


def next_block(seen, order, model, slot):
    """Avoid a repeated start, even when the column order changes."""
    for n in range(min(len(order), placement.BLOCK + 1), 0, -1):
        for subset in combinations(order, n):
            if fingerprint(model, slot, subset) not in seen:
                return list(subset)
    return []


def coordinates(team, model, order, slot, term, history):
    n = len(model["point"])
    old = list(range(len(team.law.point), n))
    if term is None and history is not None:
        return model, next_block(history, order, model, slot)
    extra = None
    if term is not None:
        extra = n
        model = {"point": [*model["point"], 0.0], "terms": [*model["terms"], term]}
    return model, placement.block(order, old, slot, extra)


def _attempt(study, grid, base, inc, model, coord, slot, cap, tag):
    """Reuse the primary numerical engine with a possibly smaller call allowance."""
    record = {
        "tag": tag,
        "slot": slot,
        "cap": cap,
        "mode": trial.SLOTS[slot],
        "coords": coord,
        "calls": 0,
        "derivative_replays": 0,
        "integrations": 0,
        "audits": [],
        "status": "exhausted" if not coord else "no_budget",
    }
    if not coord or not cap:
        return {"slot": record, "admitted": []}
    radius = study.team.ranges(model)[coord]
    for i, k in enumerate(coord):
        if len(study.team.law.point) <= k < len(inc["model"]["point"]):
            radius[i] = min(radius[i], 0.35 * abs(model["point"][k]))
    if max(len(coord), 1) > placement.BLOCK + 1 or np.any(radius <= 0):
        raise ValueError("Bad control coordinates")
    law = numeric.bundle(study.team, model)
    engine = numeric.Engine(law, grid["fit"], coord, radius)
    r = orion_coupled_fit.solve(
        study.rows, law.targets, engine, limit=cap, slot=trial.SLOTS[slot]
    )
    if (
        not engine.calls == r["calls"] <= cap <= trial.LIMIT
        or len(r["checkpoints"]) > 3
    ):
        raise ValueError("Control exceeded its budget")
    record.update(
        calls=r["calls"],
        status=r["diagnostics"]["stop"],
        derivative_replays=engine.forward.calls if engine.forward else 0,
    )
    admitted = []
    for i, z in enumerate(r["checkpoints"]):
        candidate = system.shift(model, coord, radius, z)
        check = study.review(candidate, grid)
        issues = review.compare(check, base["review"], inc["review"])
        record["integrations"] += check["integrations"]
        label = f"{tag}-audit{i}"
        record["audits"].append(
            {
                "id": label,
                "violations": issues,
                "nmse": check.get("report", {}).get("nmse"),
                "z": z,
            }
        )
        if not issues:
            admitted.append({"id": label, "model": candidate, "review": check})
    return {"slot": record, "admitted": admitted}


def _round(study, folder, key, parent, inc, group, screen, slots, budgets, seen):
    winners = [inc]
    first = parent["base"]
    grid = parent["grid"]
    offers = [None] * 3 if seen is not None else protocol.cards(screen, "bank")
    logs = []
    for index, item, limit in zip(slots, offers, budgets, strict=True):
        term = item["term"] if item else None
        model, coords = coordinates(
            study.team, inc["model"], screen["refit"], index, term, seen
        )
        if seen is not None and coords:
            seen.add(fingerprint(model, index, coords))
        marker = content_hash([key, inc["model"], model, index, limit, coords])
        tag = f"{group}-{index}"

        def calculate(m=model, c=coords, j=index, cap=limit, name=tag):
            return _attempt(study, grid, first, inc, m, c, j, cap, name)

        result = trial.save(folder, tag, marker, calculate)
        logs.append(result["slot"] | {"term": term})
        winners.extend(result["admitted"])
    best = min(
        winners,
        key=lambda r: (
            round(r["review"]["report"]["nmse"], 12),
            len(r["model"]["terms"]),
        ),
    )
    return best, logs


def control(study, original, source_key, folder, key, parent):
    shared = trial.source(original, "common", source_key)
    before = trial.source(original, "initial_profile", source_key)
    seen = set()
    for s in shared["slots"]:
        coords = placement.block(before["refit"], [], s["slot"], None)
        raw = trial.source(original, s["tag"], s["key"])
        if raw.get("coords", []) != coords:
            raise ValueError("Changed original coordinate block")
        if coords:
            seen.add(fingerprint(parent["base"]["model"], s["slot"], coords))
    first = trial.source(original, "round_one", source_key)
    old = [q["term"] for q in first["bank"]]
    summary = {}
    caps = [trial.LIMIT] * 3
    for group in ("refit", "expand"):
        bank = group == "expand"
        history = None if bank else seen
        left = split(summary["refit"]["used"][0]) if bank else caps
        mid, a = _round(
            study,
            folder,
            key,
            parent,
            shared["winner"],
            group,
            first,
            protocol.WIDE,
            left,
            history,
        )

        def prepare_middle(inc=mid, expand=bank):
            return protocol.screen(
                study, parent["grid"], inc, expand=expand, old=old if expand else None
            )

        second = trial.save(
            folder, group + "-screen", content_hash([key, group, mid]), prepare_middle
        )
        right = split(summary["refit"]["used"][1]) if bank else caps
        end, b = _round(
            study,
            folder,
            key,
            parent,
            mid,
            group,
            second,
            protocol.FINAL,
            right,
            history,
        )
        summary[group] = {
            "slots": [*shared["slots"], *a, *b],
            "used": [sum(v["calls"] for v in batch) for batch in (a, b)],
            "winner": end,
            "middle": mid["id"],
        }
    for x, y in zip(summary["expand"]["used"], summary["refit"]["used"], strict=True):
        if x > y:
            raise ValueError("Exceeded matching refit calls")
    return summary


def _case(args):
    root, src, public, out, pin, info = args
    name, ref = info["name"], info["ref"]
    original, source_key, parent, _, _ = records.selected(root, info)
    folder, key = protocol.assignment(out, pin, ref)
    with _lock(folder):
        study = review.Study.make(*assemble.load(src, public, name, ref))
        summary = control(study, original, source_key, folder, key, parent)
        saved = sealed_write(folder / "result.json", {"key": key, "data": summary})
    result = {"sha256": saved["artifact_sha256"], "count": ref["count"], "ref": ref}
    for g, d in summary.items():
        w = d["winner"]
        check = study.review(w["model"], parent["grid"])
        records.same(check, w["review"], "Failed to reproduce control model")
        if review.lost(parent["base"]["review"]["report"], check["report"]):
            raise ValueError("Lost an original control safeguard")
        r = check["report"]
        result[g] = {
            "mean": r["nmse"],
            "events": r["events"],
            "calls": [s["calls"] for s in d["slots"]],
            "cost": ledger.cost(d["slots"]),
            "added": len(w["model"]["terms"]),
            "misses": len(r["repeated"]),
        }
    print(name, result["refit"]["mean"], result["expand"]["mean"], flush=True)
    return name, result


def compare(root, src, public, out, workers):
    with _lock(out):
        manifest, info = records.cases(root, src)
        code = _code()
        pin = locks.pin(out, manifest, code)
        cases = [(root, src, public, out, pin, t) for t in info.values()]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = dict(pool.map(_case, cases))
        records.same(code, _code(), "Changed effort analysis")
        saved = sealed_write(
            out / "results.json", {"source": manifest, "plan": pin, "tasks": rows}
        )
        return {
            "hash": saved["artifact_sha256"],
            "n": len(rows),
            **{
                g: {
                    "mean": np.mean([r[g]["mean"] for r in rows.values()]),
                    "calls": sum(r[g]["cost"]["calls"] for r in rows.values()),
                }
                for g in ("refit", "expand")
            },
        }


if __name__ == "__main__":
    cli = run.options(__doc__)
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    print(json.dumps(compare(a.root, a.source, a.public, a.out, a.workers), indent=2))
