"""Compare neutral edits on the full training locks using level losses alone.

Only the nominated edit and its unchanged control take one replay step. There
is no fit, step adjustment, admission, or change to the locked decisions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import conditional_edits, equation_scopes, neutral_edits
from autoformalism.research import equation_sensitivity as es
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts import locked_sensitivities as reader
from scripts import screen_locked_equations as levels
from scripts.run_public_cstr_discovery import checkpoint


def _column(packet: dict, edit: dict, names: list[str], rows: list) -> np.ndarray:
    """Check exact neutral replay, then differentiate just the new gain.

    All original equations are unchanged for every parent vector when the
    extra gain is zero. Reuse the locked parent derivatives at that point.
    """
    fit, spec, gain = packet["fit"], edit["spec"], edit["gain"]
    _, finer = solver.replay_grid(fit["rk4_substeps"])
    model = solver._Rollout(spec["graph"], spec["formula"], names, finer)
    if model.parameters != [*sorted(fit["parameters"]), gain] or edit[
        "parameters"
    ] != fit["parameters"] | {gain: 0.0}:
        raise ValueError("Changed parameter layout")
    p = [edit["parameters"][k] for k in model.parameters]
    records = [model.record(row) for row in rows]
    ca = model.ca
    direction = np.zeros((len(p), 1))
    direction[-1] = 0.1  # max(0.1, abs(gain)) at zero
    gradients, columns = {}, []
    for (flow, args), (y, _), curve in zip(
        records, model.run(records, p), packet["curves"], strict=True
    ):
        if not np.array_equal(y, [curve["predicted"][name] for name in names]):
            raise ValueError("Zero gain changed the locked predictions")
        size = y.shape[1]
        if size not in gradients:
            symbols = [ca.MX.sym(f"x{i}", *flow.size_in(i)) for i in range(flow.n_in())]
            slope = ca.jtimes(flow(*symbols)[0], symbols[0], direction)
            gradients[size] = ca.Function("gain_slope", symbols, [slope])
        columns.append(np.asarray(gradients[size](p, *args)))
    scale = np.array([fit["scales"][name] for name in names])[:, None]
    return np.concatenate(columns, axis=1) / scale


def _replay(packet: dict, edit: dict, keys: list, study: dict, metrics: list) -> dict:
    """Use the same full-graph replay and per-event tolerance as the parent."""
    before = [
        {"name": m.name, "target": m.target, "loss": float(m.gram()[0, 0])}
        for m in metrics
    ]
    child = packet | {
        "spec": edit["spec"],
        "fit": packet["fit"] | {"parameters": edit["parameters"]},
    }
    result = {}
    for arm, model, active in (
        ("parent", packet, keys),
        ("child", child, [*keys, edit["gain"]]),
    ):
        request = {
            "chosen": study[arm] | {"keys": active},
            "metrics": before,
            "loss": study["loss"],
        }
        result[arm] = levels.replay(model, request)
    if all("loss" in row for row in result.values()):
        result["increment"] = result["parent"]["loss"] - result["child"]["loss"]
    return result


def screen(packet: dict) -> dict:
    """Screen every eligible edit of the worst measured output, freezing initials."""
    if packet["status"] != "ready":
        return {
            "status": "withheld",
            "reason": packet.get("reason") or packet["status"],
        }
    audit = {}
    try:
        free, errors, names, events, lo, hi = reader.extract(packet, audit=audit)
        scope = equation_scopes.describe(packet["spec"], packet["fit"], free)
        if scope["status"] != "ready":
            raise ValueError(scope["reason"])
        indices = [j for j, k in enumerate(free) if k not in scope["initial"]]
        keys = [free[j] for j in indices]
        parent = errors[..., [0, *(j + 1 for j in indices)]]
        lower, upper = np.r_[lo[indices], -np.inf], np.r_[hi[indices], np.inf]
        focus, ids, baseline = es.levels(parent, names, events)
        edits = neutral_edits.menu(packet, receiver=focus)
    except (ArithmeticError, ValueError, RuntimeError) as exc:
        return {"status": "withheld", "reason": str(exc), "audit": audit}
    rows = sorted(solver._rows(packet["train"], "train"), key=lambda r: r.trajectory_id)
    if [r.trajectory_id for r in rows] != list(events):
        raise ValueError("Changed event order")
    scores = []
    for edit in edits:
        score = {"id": edit["id"], "edit_sha256": content_hash(edit), "neutral": False}
        try:
            column = _column(packet, edit, names, rows)
            score["neutral"] = True
            extended = np.concatenate((parent, column[..., None]), axis=2)
            _, _, metrics = es.levels(
                extended, names, events, focus=focus, selected=ids
            )
            score.update(conditional_edits.incremental(metrics, lower, upper))
        except (ArithmeticError, ValueError, RuntimeError) as exc:
            score.update(status="unresolved", reason=str(exc))
        scores.append(score)
    result = conditional_edits.choose(scores)
    if result["edit"]:
        i = next(i for i, s in enumerate(scores) if s["id"] == result["edit"])
        result["replay"] = _replay(packet, edits[i], keys, scores[i], baseline)
    return result | {
        "focus": focus,
        "events": ids,
        "loss": float(np.mean([m.gram()[0, 0] for m in baseline if m.target])),
        "keys": keys,
        "audit": audit,
        "scores": scores,
        "screened": len(scores),
        "neutral": sum(s["neutral"] for s in scores),
        "unresolved": sum(s["status"] == "unresolved" for s in scores),
    }


def run(root: Path, out: Path) -> dict:
    """Cache immutable per-task screens keyed by implementation and receipts."""
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("Keep the training lock directory immutable")
    plan, lock = reader.receipts._index(root)
    pin = content_hash(
        [
            Path(__file__).read_text(),
            Path(reader.__file__).read_text(),
            Path(levels.__file__).read_text(),
            levels.paired.implementation(),
            lock["artifact_sha256"],
        ]
    )
    results = {}
    with _lock(out):
        for task in sorted(plan["construction"]["cases"]):
            packet = reader.load(root, task)
            key = content_hash([pin, task, packet])
            record = checkpoint(out, task, key, lambda p=packet: screen(p))
            row = {k: v for k, v in record.items() if k not in ("scores", "audit")}
            results[task] = row | {"screen": content_hash(record)}
            print(task, row["status"], row.get("edit"), flush=True)
        return sealed_write(
            out / "summary.json",
            {
                "training_only": True,
                "changes_decisions": False,
                "scope": "levels_only",
                "pin": pin,
                "results": results,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.source, args.out)["artifact_sha256"])
