"""One bounded round of automatic repair. Select on the fitting subset alone.

All proposals face the original incumbent. An optimizer that passes its own
checks can still fail here. The immutable registered forecast remains intact.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import orion_crossfit, orion_training
from scripts.graph_release import frozen, guard_replay, locks, release

from . import audit, design, measure, parents, projection, runtime, structure

VERSION = "one-round-response-2"
LIMIT = 60
SOURCES = (
    "__init__",
    "audit",
    "design",
    "measure",
    "parents",
    "policy",
    "projection",
    "structure",
    "runtime",
)
NUMERICAL = (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError)


def implementation() -> dict:
    """Seal both the parent and revision methods, including solver dependencies."""
    here = Path(__file__).parent
    paths = [here / (name + ".py") for name in SOURCES]
    paths += list(here.parent.glob("orion_crossfit*.py"))
    paths += [here.parent / "conditional_coefficients.py"]
    return {
        "frozen": frozen.implementation(),
        "protocol": VERSION,
        "signed": runtime.orion_signed.implementation(),
        "scripts": {p.name: content_hash(p.read_text()) for p in sorted(paths)},
    }


def _recheck(model, origin, slot, arm, rows, parent, ref, pair):
    result = audit.assess(model, rows, parent, ref, pair)
    return {
        "origin": origin,
        "arm": arm,
        "slot": slot,
        "model": model,
        "id": f"{arm}/{slot}/{origin}",
        "complexity": list(structure.complexity(model)),
        "audit": result,
    }


def _attempt(start: dict, origin: str, fun: Callable) -> dict:
    """Never promote a seed or silently retry an exhausted allocation."""
    try:
        return fun()
    except NUMERICAL as error:
        return {
            "status": "failed",
            "reason": f"{type(error).__name__}/{str(error)[:240]}",
            "seed": start["artifact_sha256"],
            "operation": origin,
        }


def _project(start, rows, curves, ref, pair):
    candidate, info = projection.profile(start, rows, curves, ref, pair)
    if not info["keys"]:
        return {"status": "ineligible", "diagnostics": info}
    return {"status": "profiled", "model": candidate, "diagnostics": info}


def slot(
    parent,
    rows,
    ref,
    curves,
    pair,
    plan,
    arm,
    index,
    solve=orion_crossfit.solve,
    reuse=None,
):
    """Single shared projection allowance and single local continuation allowance.

    The first two slots start local fitting at the nested parent. The other two
    can continue a protected gain projection. Check both checkpoints against
    the original protections. Solver status alone never qualifies a candidate.
    """
    seed = design.start(parent, rows, pair, plan, arm, index)
    records = []
    initial = seed
    if reuse is not None:
        if reuse["nested"] != seed["artifact_sha256"] or reuse["arm"] != arm:
            raise ValueError("Cannot reuse a different projection")
        projected = {"status": "shared", "source_slot": reuse["slot"]}
        for r in reuse["records"]:
            if (
                r["origin"] == "projection"
                and index >= design.SLOTS // 2
                and r["audit"]["protected"]
            ):
                initial = r["model"]
        projected_model = None
    else:
        projected = _attempt(
            seed, "profile", lambda: _project(seed, rows, curves, ref, pair)
        )
        projected_model = projected.pop("model", None)
    if projected_model:
        test = _recheck(
            projected_model, "projection", index, arm, rows, parent, ref, pair
        )
        records.append(test)
        if index >= design.SLOTS // 2 and test["audit"]["protected"]:
            initial = projected_model
    local = _attempt(
        initial,
        "local",
        lambda: solve(initial, rows, slot=index, max_evaluations=LIMIT),
    )
    final = local.pop("model", None)
    if (local["status"] == "fitted") != (final is not None) or not 0 <= local.get(
        "evaluations", 0
    ) <= LIMIT:
        raise ValueError("Malformed local fit receipt")
    if final:
        if final["spec"] != seed["spec"]:
            raise ValueError("Fitter changed the supplied equations")
        records.append(_recheck(final, "local", index, arm, rows, parent, ref, pair))
    return {
        "arm": arm,
        "slot": index,
        "nested": seed["artifact_sha256"],
        "local_start": initial["artifact_sha256"],
        "profile": projected,
        "local": local,
        "records": records,
    }


def rank(record: dict):
    result = record["audit"]
    return (
        record["complexity"],
        result["primary"]["relative_rmse"],
        result["nmse"],
        record["id"],
    )


def choose(entries: list[dict]) -> dict:
    """Simplicity, contrast error, total error, then stable label. No vote."""
    qualified = [
        r for trial in entries for r in trial["records"] if r["audit"]["eligible"]
    ]

    def winner(items):
        return min(items, key=rank)["id"] if items else None

    return {k: winner([r for r in qualified if r["arm"] == k]) for k in design.ARMS} | {
        "selected": winner(qualified)
    }


def experiment(
    root: Path, pin: str, model: dict, rows: list[dict], *, solve=orion_crossfit.solve
) -> dict:
    """Use only a single training complement. Each optimizer slot resumes separately."""
    summary = locks.stage(root, "diagnostic", pin, lambda: audit.finding(model, rows))
    pair = summary["primary"]
    if pair is None:
        return {"decision": "no_clean_reversal", "diagnostic": summary}
    ref, curves = audit.baseline(model, rows)
    ref["curves"] = list(curves.values())
    if (
        content_hash(ref["contrasts"]) != summary["responses_sha256"]
        or measure.priorities(ref)[0] != pair
    ):
        raise ValueError("Response diagnostic changed")
    choices = locks.stage(
        root, "menu", pin, lambda: design.nominations(model, rows, ref, curves, pair)
    )
    entries = []
    for arm in design.ARMS:
        for i in range(len(choices["order"][arm])):
            entry = locks.stage(
                root,
                f"{arm}-{i}",
                pin,
                lambda arm=arm, i=i: slot(
                    model,
                    rows,
                    ref,
                    curves,
                    pair,
                    choices,
                    arm,
                    i,
                    solve,
                    reuse=next((t for t in entries if t["arm"] == arm), None)
                    if arm == "coefficients"
                    else None,
                ),
            )
            if entry["slot"] != i or entry["arm"] != arm:
                raise ValueError("Wrong trial checkpoint")
            entries.append(entry)
    winners = choose(entries)
    return {
        "decision": "qualified_repair" if winners["selected"] else "retain_unresolved",
        "diagnostic": summary,
        "menu": choices,
        "winners": winners,
        "slots": entries,
    }


def fit(
    root: Path, prompt: str, rows: list[dict], *, export: dict | None = None
) -> dict:
    """Automatic public-task entry point, with optional verified frozen checkpoint."""
    train = orion_training.public_rows(prompt, rows)
    data = content_hash([prompt, train])
    method = implementation()
    if export is None:
        export = frozen.fit(root / "parent", prompt, train)
    parents.check(export, data, content_hash(method["frozen"]))
    receipt = export["artifact_sha256"]
    with _lock(root):
        pin = locks.pin(root, {"public": data, "export": receipt}, method)
        if export["route"] == "abstain":
            result = {"decision": "abstained"}
        elif export["engine"] not in guard_replay.LEGACY:
            result = {"decision": "no_compatible_editor"}
        else:
            _, models = guard_replay.issued(export["payload"])
            (parent,) = models
            result = experiment(root, pin, parent, train)
        return sealed_write(
            root / "decision.json",
            {
                "plan": pin,
                "protocol": VERSION,
                "method": content_hash(method),
                "public": data,
                "parent": receipt,
                "route": export["route"],
                "original_warning": export["reason"],
                "training_only": True,
                "experiment": locks.plain(result),
            },
        )


def candidate(result: dict, arm="selected") -> dict | None:
    if arm == "original":
        return None
    if arm not in (*design.ARMS, "selected"):
        raise ValueError("Unknown policy")
    name = result.get("winners", {}).get(arm)
    if name is None:
        return None
    (item,) = [r for t in result["slots"] for r in t["records"] if r["id"] == name]
    if not item["audit"]["eligible"] or choose(result["slots"]) != result["winners"]:
        raise ValueError("Unqualified intervention revision")
    return item


def deploy(parent: dict, decision: dict, arm: str = "selected") -> Callable:
    """Bind a training decision once. The returned function accepts no later labels."""
    method = implementation()
    if (
        not release._verified(decision)
        or decision["protocol"] != VERSION
        or decision["method"] != content_hash(method)
        or decision["parent"] != parent["artifact_sha256"]
        or decision["route"] != parent["route"]
        or decision["training_only"] is not True
    ):
        raise ValueError("Invalid trial binding")
    parents.check(parent, decision["public"], content_hash(method["frozen"]))
    if parent["route"] == "abstain":
        raise ValueError("No approved parent")
    item = candidate(decision["experiment"], arm)
    if not item:
        return lambda events: frozen.predict(parent, events)
    model = item["model"]
    structure.verify(model)

    def predict(events):
        forecasts = runtime.predict(model, events)
        audit._reported_domain(model, forecasts)
        return forecasts

    return predict
