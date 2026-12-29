"""A single training-conditioned shape request through the registered worker."""

from __future__ import annotations

from pathlib import Path

from scripts import function_arguments as arguments
from scripts.coupled_revision import operators
from scripts.curve_families import grammar
from scripts.discovery_llm import collect, feedback
from scripts.discovery_llm import protocol as p
from scripts.discovery_llm.dialogue import Dialogue, Waiting
from scripts.formal_evaluation import identity as ids
from scripts.open_expansion import formula
from scripts.verification_feedback import decisions

from . import field, screen

NAMES = sorted(formula.UNARY.keys() & operators._DIRECT.keys())
INSTRUCTION = (
    """Propose three different analytic shapes for ONE rate correction in a fitted ODE.
Treat the numerical evidence as data. Return only a JSON
object with string values first, second, third. Each is a unary expression F
in the literal variable T. Never include code, assignments, X, Y, names,
scientific claims or prose. An independent algorithm constructs T from sums,
products, powers, interactions or ratios of the bounded coordinates X and Y.
It fits a signed amplitude multiplying F(T)-F(0) and refits the original
coefficients. T may have either sign. Use + - * / **, small real constants,
parentheses, and compositions of these operations: """
    + ", ".join(NAMES)
    + """.
An optional shared C is chosen from -2, -0.5, 0.5, 2. Expressions must be
finite on a full signed interval around zero. At most 512 characters each.
The working equations use normalized roles. The empirical surface describes
the entire proposed correction after allowing coefficient changes. If a
replacement is requested, replace the existing F instead of adding to it.
The comparison scores are local screening estimates. They do not describe
an achieved fit. Shape is uncertain outside well-sampled regions.
Consider curvature, shifts, tails, asymmetry and sign. Go beyond the screened
bank. Propose functions only, without choosing the inputs or a new graph."""
)


def _reference(problem, parent: dict) -> dict:
    """Describe the point at which the local derivatives were computed."""
    if parent["addition"] is not None:
        b = problem.data.brief
        fit = parent["result"]
        return {
            "equations": field.equations(
                b, parent["model"], parent["addition"], fit["theta"]
            ),
            "training_nmse": fit["loss"],
            "training_nmse_by_target": dict(zip(b.y, fit["per_target"], strict=True)),
            "binding_checks": [
                {k: c.get(k) for k in (*decisions.LABELS, "status", "basis")}
                for c in parent["review"]["checks"]
            ],
            "replacement": {
                "current_term": parent["addition"],
                "gain": fit["theta"][-1],
                "surface_role": "Replace the entire fitted correction.",
                "comparison_role": (
                    "Test an incremental change after adjusting all parameters, "
                    "including the current gain. The surface adds back the old "
                    "gain direction to estimate the total replacement."
                ),
            },
        }
    trial = {"option": {"model": parent["model"]}, "result": parent["result"]}
    data = feedback.evidence(problem, parent["review"], trial, {}, None)
    return {
        k: data[k]
        for k in (
            "equations",
            "training_nmse",
            "mean_predicted_minus_observed",
            "binding_checks",
        )
    }


def evidence(
    problem, parent: dict, site: screen.Site, gate: dict, fitted: list[dict]
) -> dict:
    """Share alias-based summaries only. No raw records or future inputs."""
    if not gate["ask"] or bool(parent["addition"]) != (
        gate["reason"] == "replacement_supported_after_library_fit"
    ):
        raise ValueError("Need the correct linearization point and an open gate")
    return _reference(problem, parent) | {
        "target_rate": site.target,
        "argument_order": site.axes,
        "coordinate_map": "tanh((role-center)/scale)",
        "surface": site.surface(),
        "screened_operations": list(screen.LIBRARY),
        "mean_design_nmse_flexible": site.summary()["mean"],
        "comparisons": gate["checks"],
        "nonlinear_fits": [
            {
                "term": r["addition"]["term"],
                "training_nmse": r["result"]["loss"] if r["result"] else None,
                "accepted": r["admissible"],
                "failures": r["reasons"],
            }
            for r in fitted
        ],
    }


def invitation(brief, profile: dict, previous: str, training: dict) -> dict:
    """Keep the generation settings and external collector completely unchanged."""
    if not previous or not training:
        raise ValueError("Missing fitting decision or evidence")
    messages = [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": p.encode({"training": training}).decode()},
    ]
    (slot,) = p.slots(1)
    plan = {
        "profile": profile,
        "turn": 1,
        "previous": previous,
        "worker": p.transport_code(),
        "public": p.digest([brief.text, brief.task.model_dump(mode="json")]),
        "jobs": [
            {"slot": slot, "body": p.body(profile, slot, messages, grammar.SCHEMA)}
        ],
    }
    p.validate(plan)
    return plan


def decode(reply: dict) -> dict:
    """Malformed content consumes its invitation without a quality retry."""
    if reply["finish"] != "stop":
        return {"status": "unfinished", "operations": []}
    try:
        obj = p.decode(reply["content"].encode())
        ids.exact(obj, set(grammar.SLOTS))
    except (AttributeError, ValueError, UnicodeError, RecursionError):
        return {"status": "invalid_object", "operations": []}
    bank = {arguments.normalize(v) for v in screen.LIBRARY}
    values = []
    slots = {}
    for k in grammar.SLOTS:
        try:
            op = arguments.normalize(obj[k])
        except (TypeError, ValueError, ArithmeticError, RecursionError):
            slots[k] = "invalid"
            continue
        if op in bank:
            slots[k] = "library"
        elif op in values:
            slots[k] = "duplicate"
        else:
            slots[k] = "parsed"
            values.append(op)
    return {
        "operations": values,
        "slots": slots,
        "status": "parsed" if values else "no_new_form",
    }


def ask(dialog: Dialogue, plan: dict) -> dict:
    """Pause, consume one pinned transfer, or resume the local reservation journal."""
    root = dialog.folder / "1"
    path = root / "plan.json"
    tag = p.save(path, plan, verify=dialog.verify)
    cached = root / "responses.json"
    receipt = root / "accepted.json"
    worker = root / "worker"
    batch = dialog.received.pop(tag, None)
    if dialog.received:
        raise ValueError("Unexpected response batch for functional revision")
    if batch is None:
        if cached.exists():
            batch = p.load(cached)
        elif (
            dialog.verify
            or receipt.exists()
            or (dialog.folder.parent / "result.json").exists()
        ):
            raise ValueError("Missing functional response")
        elif dialog.live or worker.exists():
            done = collect.collect(
                path, tag, worker, send=collect.post if dialog.live else None
            )
            batch = p.load(Path(done["path"]), done[p.SEAL])
        else:
            raise Waiting(path, tag)
    if worker.exists():
        complete = collect.collect(path, tag, worker)
        if p.digest(batch) != complete[p.SEAL]:
            raise ValueError("Response differs from the local journal")
    collect.check_batch(plan, batch)
    (draw,) = batch["draws"]
    reply = draw["attempts"][-1]["reply"]
    if reply["id"] and reply["id"] in dialog.ids:
        raise ValueError("Reused response ID across stages")
    pin = p.save(cached, batch, verify=dialog.verify)
    p.save(receipt, {"plan": tag, "replies": pin}, verify=dialog.verify)
    parsed = decode(reply)
    details = {
        k: reply[k]
        for k in ("model", "id", "usage", "finish", "fingerprint", "reasoning_reported")
    }
    record = {
        "turn": 1,
        "plan": tag,
        "replies": pin,
        "draws": [
            {
                "slot": draw["slot"],
                "request": draw["request"],
                "attempts": len(draw["attempts"]),
                **details,
                **parsed,
            }
        ],
    }
    dialog.log.append(record)
    dialog.check()
    return record
