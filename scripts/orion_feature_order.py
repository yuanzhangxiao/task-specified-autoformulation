"""Replay sealed PRIMARY refits with only the order of contrast records changed.

No ranking, acceptance or winner is recomputed. Coordinates refer to fixed
training row and output positions, not to an order inferred from their names.
"""

from __future__ import annotations

import argparse
from functools import partial
from hashlib import sha256
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import orion_feature_fit
from scripts.coupled_revision import labels, numeric, protocol, trial
from scripts.feature_revision import experiment, fit, select
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.protected_rehearsal import run
from scripts.shape_screen import assemble


def _keys(rows, targets, refs):
    """Identify each solver record without comparing strings across runs."""
    events = {row["trajectory_id"]: i for i, row in enumerate(rows)}
    cols = {name: j for j, name in enumerate(targets)}
    if len(events) != len(rows) or len(cols) != len(targets):
        raise ValueError("Ambiguous coordinates")
    fields = (
        "informative",
        "adequate",
        "mandatory",
        "sign_ok",
        "observed",
        "predicted",
        "rms",
        "peak_time",
    )
    return [
        [
            (
                events[p["on"]],
                events[p["off"]],
                cols[p["target"]],
                p["start"],
                *(p[k] for k in fields),
            )
            for p in r["contrasts"]["pairs"]
        ]
        for r in refs
    ]


def _reorder(refs, keys, wanted=None):
    """Permute only the pairs within each anchor. Keep ties in supplied order."""
    result = []
    if wanted is None:
        wanted = [sorted(group, key=lambda k: k[:4]) for group in keys]
    for ref, source, order in zip(refs, keys, wanted, strict=True):
        c = ref["contrasts"]
        available = {}
        for key, pair in zip(source, c["pairs"], strict=True):
            available.setdefault(key, []).append(pair)
        if sorted(source) != sorted(order):
            raise ValueError("Different numerical comparison records")
        result.append(
            ref | {"contrasts": c | {"pairs": [available[k].pop(0) for k in order]}}
        )
    return result


def _trace(rows, targets, evaluate, focus, refs):
    """Record each requested displacement, including failed attempts."""
    path = []
    values = sha256()

    def callback(z):
        path.append(None if z is None else z.tolist())
        try:
            y, jac = evaluate(z)
        except ArithmeticError:
            values.update(b"failed")
            raise
        values.update(y.tobytes())
        values.update(jac.tobytes())
        return y, jac

    result = orion_feature_fit.solve(
        rows, targets, callback, focus=focus, references=refs, limit=trial.LIMIT
    )
    if not 1 <= len(path) == result["calls"] <= trial.LIMIT:
        raise ValueError("Callback accounting changed")
    return {"path": path, "values": values.hexdigest(), "result": result}


def _compare(a: dict, b: dict) -> dict:
    """Compare calls by trial index, not accepted step or retained rank."""
    x, y = a["path"], b["path"]
    common = min(len(x), len(y))
    first = next((i for i in range(common) if x[i] != y[i]), common)
    return {
        "calls": [len(x), len(y)],
        "first_different_call": None if x == y else first + 1,
        "first_max_abs_dz": None
        if first == common
        else max(abs(u - v) for u, v in zip(x[first], y[first], strict=True)),
        "same_callback_values": a["values"] == b["values"],
        "same_checkpoints": a["result"]["checkpoints"] == b["result"]["checkpoints"],
        "same_receipt": a["result"] == b["result"],
    }


def _setup(study, proof, saved, anchors, source, rename):
    folder, d = source
    _, local, _, parent, refs, _ = experiment.restore(
        study, proof, saved, anchors, rename
    )
    scope = [parent["model"], parent["route"], content_hash(locks.plain(refs))]

    def get(tag, group=None):
        key = content_hash(
            [d["key"], d["grid"], tag, scope if group is None else [scope, group]]
        )
        return trial.source(folder, tag, key)

    groups = get("ranking")["groups"]
    keys = _keys(local.rows, local.team.law.targets, refs)

    def slot(tag):
        _, index, mode = tag.split("-")
        if tag != select.tag(int(index), "refit", "shape"):
            raise ValueError("Expected a shape refit")
        group = groups[int(index)]
        stored = get(tag, group)
        bound, start, _, coords, steps = fit.coordinates(local, parent, group, mode)
        if not coords or (coords, steps.tolist()) != (
            stored["coords"],
            stored["steps"],
        ):
            raise ValueError("Different or empty refit block")
        law = numeric.bundle(bound.team, start)

        def replay(records):
            engine = numeric.Engine(law, d["grid"]["fit"], coords, steps)
            trace = _trace(bound.rows, law.targets, engine, group["focus"], records)
            trace["extra"] = engine.forward.calls if engine.forward else 0
            return trace

        trace = replay(refs)
        if trace["extra"] != stored["extra"] or trace["result"] != {
            "calls": stored["calls"],
            "diagnostics": stored["diagnostics"],
            "checkpoints": [q["z"] for q in stored["audits"]],
        }:
            raise ValueError("Failed to reproduce original solver receipt")
        return (coords, steps.tolist(), group["focus"]), trace, replay

    return refs, keys, slot


def _packet(root, name, ref, prior, sources):
    saved, _, proof, study, anchors = experiment.baseline(
        root, root / "inputs", name, ref, prior["plan"], prior["tasks"][name]
    )
    original, blind = [d["decisions"][select.PRIMARY] for _, d in sources]
    if original["slots"] != blind["slots"] or any(
        d["source"] != saved["artifact_sha256"] or d["grid"] != saved["prefix"]["grid"]
        for _, d in sources
    ):
        raise ValueError("Unmatched primary comparison")
    (a, ka, left), (b, kb, right) = [
        _setup(study, proof, saved, anchors, src, bool(i))
        for i, src in enumerate(sources)
    ]
    swapped = _reorder(a, ka, kb)
    slots = {}
    for tag in original["slots"]:
        if not tag.endswith("-refit"):
            continue
        box, x, run_x = left(tag)
        other, y, run_y = right(tag)
        if box != other:
            raise ValueError("Changed coordinates or focus")
        z = run_x(swapped)
        u = run_x(_reorder(a, ka))
        v = run_y(_reorder(b, kb))
        slots[tag] = {
            "original_vs_renamed": _compare(x, y),
            "order_only_vs_renamed": _compare(z, y),
            "numeric_original_vs_numeric_renamed": _compare(u, v),
            "trace_digests": [content_hash(t) for t in (x, y, z, u, v)],
        }
    if not slots:
        raise ValueError("No primary refits")
    return {
        "pairs_by_anchor": list(map(len, ka)),
        "moved_by_anchor": [
            sum(i != j for i, j in zip(g, h, strict=True))
            for g, h in zip(ka, kb, strict=True)
        ],
        "original_decisions": [
            None if not (s := d["selected"]) else [s["rule"]["choice"], s["nmse"]]
            for d in (original, blind)
        ],
        "slots": slots,
    }


def diagnose(
    root: Path, full: Path, blind: Path, dest: Path, packets: list[str]
) -> dict:
    """Read completed packets even if unrelated comparison tasks are pending."""
    cold.separate(dest, [root, full, blind])
    parent = sealed_read(root / "source/parents.json")
    previous = sealed_read(root / "connected/plan.json")
    prior = sealed_read(root / "connected/manifest.json")
    verified = sealed_read(root / "connected/verified.json")
    code = experiment.identity()
    if (
        previous["config"]["inputs"] != parent["artifact_sha256"]
        or previous["code"] != code["connected"]
        or previous["artifact_sha256"] != prior["plan"]
        or verified["manifest"] != prior["artifact_sha256"]
        or verified["plan"] != prior["plan"]
    ):
        raise ValueError("Unverified source")
    plans = [
        cold.check_plan(
            p, experiment.config(verified["artifact_sha256"], i == 0, bool(i)), code
        )
        for i, p in enumerate((full, blind))
    ]
    names = {r["public"]: n for n, r in parent["tasks"].items()}
    if (
        not packets
        or len(set(packets)) != len(packets)
        or not set(packets) <= names.keys()
    ):
        raise ValueError("Expected distinct public packet digests")
    with _lock(dest):
        pin = locks.pin(
            dest,
            {"plans": plans, "packets": sorted(packets)},
            {
                m: content_hash(Path(p).read_text())
                for m, p in [
                    ("diagnostic", __file__),
                    ("labels", labels.__file__),
                    ("locks", locks.__file__),
                ]
            },
        )
        tasks = {}
        for tag in sorted(packets):
            name = names[tag]
            ref = parent["tasks"][name]
            _, rows = assemble.read_public(root / "inputs" / name, tag)
            sources = []
            for path, plan in zip((full, blind), plans, strict=True):
                folder, key = protocol.assignment(path, plan, ref)
                d = run.check_folder(folder, key)
                if (
                    d["public"] != tag
                    or d["events"] != len(rows)
                    or len(rows) != ref["count"]
                ):
                    raise ValueError("Packet changed")
                sources.append((folder, d))
            seal = content_hash([pin, tag, [d["artifact_sha256"] for _, d in sources]])
            tasks[tag] = locks.stage(
                dest, tag, seal, partial(_packet, root, name, ref, prior, sources)
            )
        return sealed_write(dest / "summary.json", {"plan": pin, "tasks": tasks})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "full", "blind", "dest"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--packet", action="append", required=True)
    a = parser.parse_args()
    result = diagnose(a.root, a.full, a.blind, a.dest, a.packet)
    print("order diagnostic", result["artifact_sha256"])


if __name__ == "__main__":
    main()
