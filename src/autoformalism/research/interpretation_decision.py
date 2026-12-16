"""Conservative admission after matching and independent clarification."""

from __future__ import annotations

from copy import deepcopy

from autoformalism.research import constraint_reader as reader

solver = reader.solver


def conflict(data: dict, ids: list[str], relation: dict) -> str | None:
    """A unique assignment cannot silently replace the only named quantity.

    Ignore role positions shared by quantities of the same type. An expression
    mentioning just one of several possible stocks cannot tell us which is the
    regulator. This veto never infers a different binding.
    """
    fields = reader.clauses._choices(data["channels"])[relation["kind"]]
    for field, options in fields.items():
        names = set(options) - solver.SPECIAL
        if not names or any(
            names.intersection(others)
            for other, others in fields.items()
            if other != field
        ):
            continue
        cited = {
            name
            for name in names
            if any(reader.role_evidence.mentions(data["lines"][i], name) for i in ids)
        }
        if len(cited) == 1 and relation[field] not in cited:
            return f"{field} conflicts with the sole named choice ({next(iter(cited))})"
    return None


def _recheck_claims(doc: dict, answers: dict, bindings: dict, notes: list[str]) -> None:
    """Suspend policies whose sole supporting relationship was retracted."""
    links = {"path", "delayed_path", "nonlinear_feedback_memory"}
    for slot, old in doc["previous"].items():
        before, after = old["relation"], bindings[slot]["relation"]
        ids = doc["spans"][slot]
        if before == after:
            continue
        if before["kind"] in links:
            name = before["driver"]
            item = (answers["inputs"] or {}).get(name)
            if (
                item
                and item["value"] == "required"
                and item["evidence"] in ids
                and not (after["kind"] in links and after["driver"] == name)
            ):
                item["value"] = "unresolved"
                notes.append(f"{slot} no longer establishes use of {name}.")
        if before["kind"] == "isolated_storage" and answers["conditions"]:
            target = before["endpoint"]
            sign = answers["conditions"]["nonnegative"][target]
            if (
                sign["value"] == "explicit"
                and (after["kind"] != "isolated_storage" or after["endpoint"] != target)
                and (
                    sign["evidence"] in ids
                    or doc.get("sign_review")
                    or "storage"
                    in doc["data"]["lines"].get(sign["evidence"], "").lower()
                )
            ):
                sign["value"] = "unresolved"
                notes.append(f"{slot} no longer establishes the sign of {target}.")


def resolve(text: str, rows: list[dict], doc: dict, replies: dict) -> tuple:
    """Revalidate the final joint decision before passing it to the constructor."""
    answers, bindings, notes = reader.resolve(text, rows, doc, replies)
    answers = deepcopy(answers)
    for slot, selected in bindings.items():
        issue = conflict(doc["data"], doc["spans"][slot], selected["relation"])
        # Reject unsupported external drivers even after a reclassification.
        if (
            doc["previous"][slot]["relation"] == solver.UNKNOWN
            and selected["relation"] != solver.UNKNOWN
            and reader.grounded_reader._adjudicate(
                slot,
                doc["spans"][slot],
                selected["relation"],
                solver.UNKNOWN,
                doc["data"],
                notes,
                None,
            )
            == solver.UNKNOWN
        ):
            issue = "external driver still lacks independent support"
        if issue:
            notes.append(f"{slot} suspended. {issue}.")
            bindings[slot] = {"relation": solver.UNKNOWN}
    _recheck_claims(doc, answers, bindings, notes)
    # An individually extendible option may collide with a different answer.
    # Preserve all faults for the existing constructor's mandatory preflight.
    reader.clauses.assemble(text, rows, answers, bindings)
    return answers, bindings, notes
