"""Compose the staged reader with exact assignment and bounded clarification."""

from __future__ import annotations

from copy import deepcopy

from autoformalism.research import (
    constraint_policies,
    grounded_reader,
    role_completion,
    role_evidence,
)
from autoformalism.research import (
    interpretation_constraints as solver,
)

clauses = solver.clauses


def document(text: str, rows: list[dict], base: dict, review: dict) -> dict:
    """Keep complete prior bindings together, including independent alternatives."""
    data = clauses._context(text, rows)
    requests = role_evidence.questions(data, base["answers"])
    if requests.keys() != review.keys():
        raise ValueError("Incomplete or surplus review")
    corrected, changes = {}, []
    for name, reply in review.items():
        if "relation" in requests[name]["schema"]["properties"]:
            reply, field = role_completion.complete(requests[name], reply)
            if field:
                changes.append(f"{name}.{field} forced by distinct roles.")
        corrected[name] = reply
    answers, bindings, notes, checks = grounded_reader.repair(
        text, rows, base, corrected
    )
    answers, policy = constraint_policies.refine(text, rows, answers, prior=base)
    forbidden = {
        name
        for name, row in (answers["inputs"] or {}).items()
        if row["value"] == "forbidden"
    }
    # Bind by cited span because merging fragments can renumber later slots.
    alternatives = {}
    original = (base["answers"]["mechanisms"] or {}).get("obligations", [])
    for i, item in enumerate(original, 1):
        observed = checks[f"m{i}"]
        role = observed["reading"]
        if not observed["problems"] and role["kind"] != "unresolved":
            alternatives.setdefault(tuple(item["evidence"]), []).append(role)

    plans, spans = {}, {}
    for i, item in enumerate((answers["mechanisms"] or {}).get("obligations", []), 1):
        key = f"m{i}"
        prior = bindings[key]["relation"]
        ids = item["evidence"]
        spans[key] = ids
        candidates = [(prior, None)]
        # An earlier safety veto cannot be undone by reusing the same evidence.
        if prior["kind"] != "unresolved":
            for other in alternatives.get(tuple(ids), []):
                if other != prior:
                    candidates.append((other, None))
        plans[key] = solver.solve(data, candidates, forbidden)
    return {
        "data": data,
        "answers": answers,
        "previous": bindings,
        "spans": spans,
        "plans": solver.distinct(plans),
        "notes": changes + notes + policy,
    }


def direct(text: str, rows: list[dict], base: dict, sign: dict | None = None) -> dict:
    """Build domains straight from staged extraction and individual role citations.

    No second, blanket relationship classification is used here. Request the
    existing sign clarification only if the runtime found a disputed constraint.
    """
    data = clauses._context(text, rows)
    answers, bindings, notes, _ = grounded_reader.repair(text, rows, base)
    answers, policy = constraint_policies.refine(text, rows, answers, prior=base)
    forbidden = {
        n for n, v in (answers["inputs"] or {}).items() if v["value"] == "forbidden"
    }
    spans = {
        f"m{i}": g["evidence"]
        for i, g in enumerate((answers["mechanisms"] or {}).get("obligations", []), 1)
    }
    signed = False
    if sign and any(
        v["value"] == "unresolved"
        for v in (answers["conditions"] or {}).get("nonnegative", {}).values()
    ):
        packet = role_evidence.questions(data, base["answers"]).get("sign")
        if packet:
            clauses.prior._check(packet, sign)
            signed = True
            # Re-evaluate this one claim from its original state, retaining
            # upstream vetoes. Other fields cannot change in this step.
            candidate = deepcopy(base["answers"])
            linked = [(bindings[k]["relation"], ids) for k, ids in spans.items()]
            grounded_reader._storage_sign(data, linked, candidate, sign, notes)
            for n, v in candidate["conditions"]["nonnegative"].items():
                if (
                    v["value"] == "explicit"
                    and answers["conditions"]["nonnegative"][n]["value"] == "unresolved"
                ):
                    answers["conditions"]["nonnegative"][n] = v
    original = (base["answers"]["mechanisms"] or {}).get("obligations", [])
    plans = {}
    for slot, ids in spans.items():
        # Merged claims have no one-to-one correspondence with earlier slots.
        refs = [f"m{i}" for i, g in enumerate(original, 1) if g["evidence"] == ids]
        role = bindings[slot]["relation"]
        sources = {}
        for field in role.keys() - {"kind"}:
            if len(refs) == 1:
                answer = base["followups"].get(refs[0] + "." + field) or {}
                sources[field] = answer.get("support")
        # A suspended classification leaves the type open. A missing
        # response or a veto of a concrete named role stays unresolved.
        unbound = role["kind"] == "unresolved" and len(refs) == 1
        if unbound:
            before = base["bindings"].get(refs[0])
            role_question = any(
                key.startswith(refs[0] + ".") for key in base["followups"]
            )
            if before and (
                before["relation"]["kind"] != "unresolved" or not role_question
            ):
                plans[slot] = solver.solve(data, [], forbidden, open_type=True)
                continue
        plans[slot] = solver.solve(data, [(role, sources)], forbidden)
    return {
        "data": data,
        "answers": answers,
        "previous": bindings,
        "spans": spans,
        "plans": solver.distinct(plans),
        "notes": notes + policy,
        "sign_review": signed,
    }


def questions(doc: dict) -> dict:
    """Produce only the questions still left after the global check."""
    result = {}
    for slot, plan in doc["plans"].items():
        packet = solver.question(doc["data"], doc["spans"][slot], plan)
        if packet:
            result[slot] = packet
    return result


def resolve(
    text: str, rows: list[dict], doc: dict, replies: dict
) -> tuple[dict, dict, list[str]]:
    """A missing answer is an abstention. Never reinstate a contradicted binding."""
    if (
        doc["data"] != clauses._context(text, rows)
        or replies.keys() - questions(doc).keys()
    ):
        raise ValueError("Unmatched public text or extra answer")
    bindings = {}
    notes = doc["notes"].copy()
    for slot, plan in doc["plans"].items():
        choice, status = solver.select(
            doc["data"], doc["spans"][slot], plan, replies.get(slot)
        )
        bindings[slot] = {"relation": choice}
        if bindings[slot] != doc["previous"][slot] or status != "unique":
            notes.append(
                f"{slot} {status} among {len(plan['options'])} options. "
                f"Selected {choice['kind']}."
            )
    clauses.assemble(text, rows, doc["answers"], bindings)
    return doc["answers"], bindings, notes
