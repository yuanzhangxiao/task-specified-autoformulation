"""Keep literal public mechanisms and declared equation ownership in repair receipts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from autoformalism.judging.hybrid import extract_public_requirements


def public_obligations(prompt: str) -> dict:
    """Read the explicit mechanism list in Section A of a public Phase C prompt.

    Preserve the literal wording and reuse the judging module's requirement IDs.
    Stop on unrecognized list structure rather than inferring a mechanism from a
    channel name, subsequent section or free-form scientific description.
    """
    if not isinstance(prompt, str):
        raise ValueError("Expected public prompt text")
    lines = [s.strip() for s in prompt.splitlines()]
    start, end = "A. Task specification", "B. Available data"
    unknown = {"status": "unparsed", "requirements": []}
    if lines.count(start) != 1 or lines.count(end) != 1:
        return {**unknown, "reason": "missing_or_ambiguous_public_sections"}
    section = lines[lines.index(start) + 1 : lines.index(end)]
    intro = "The primary objective is to recover the following task-required mechanism"
    markers = [i for i, s in enumerate(section) if s in {intro + ":", intro + "s:"}]
    if len(markers) != 1:
        return {**unknown, "reason": "missing_or_ambiguous_mechanism_list"}
    first = markers[0] + 1
    last = first
    while last < len(section) and section[last].startswith("- "):
        last += 1
    # A wrapped clause, a bullet separated by an empty line or stray bullets
    # outside the marked list could change which requirements are registered.
    if (
        first == last
        or (last < len(section) and section[last])
        or any(s.startswith("-") for s in section[:first] + section[last:])
    ):
        return {**unknown, "reason": "unrecognized_mechanism_list_structure"}
    literal = [s[2:].strip() for s in section[first:last]]
    try:
        registry = extract_public_requirements("\n".join(section[first - 1 : last]))
    except ValueError:
        return {**unknown, "reason": "invalid_or_duplicate_public_requirements"}
    return {
        "status": "parsed",
        "reason": "public_section_A_mechanism_list",
        "requirements": [
            {"id": item.requirement_id, "text": text}
            for item, text in zip(registry.requirements, literal, strict=True)
        ],
    }


def mechanism_status(
    obligations: dict,
    *,
    component_ids: Sequence[str] = (),
    owners: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
) -> dict:
    """Link candidate-authored role declarations only to existing terms/processes.

    A link certifies that the named component exists. Whether its equation
    realizes the role requires a mechanism assessment outside this scalar
    search. Unparsed or unlabeled cases therefore remain scientifically open.
    """
    if obligations.get("status") not in {"parsed", "unparsed"}:
        raise ValueError("Expected a public obligations receipt")
    if isinstance(component_ids, str) or any(
        not isinstance(i, str) or not i for i in component_ids
    ):
        raise ValueError("Expected named components")
    available = set(component_ids)
    if len(available) != len(component_ids):
        raise ValueError("Component identifiers must be unique")
    registered = {r["id"] for r in obligations["requirements"]}
    if (obligations["status"] == "parsed") != bool(registered):
        raise ValueError("Inconsistent public obligations receipt")
    claims = {} if owners is None else owners
    if not isinstance(claims, Mapping) or not claims.keys() <= registered:
        raise ValueError(
            "Role declarations must refer to registered public requirements"
        )
    rows = []
    for requirement in obligations["requirements"]:
        roles = claims.get(requirement["id"], {})
        if not isinstance(roles, Mapping):
            raise ValueError("Expected declared role and component assignments")
        assignments = {}
        for role, ids in roles.items():
            if (
                not isinstance(role, str)
                or not role.strip()
                or not isinstance(ids, Sequence)
                or isinstance(ids, str)
                or not ids
                or any(not isinstance(i, str) or i not in available for i in ids)
                or len(set(ids)) != len(ids)
            ):
                raise ValueError(
                    "Each declared role needs existing, distinct components"
                )
            assignments[role] = sorted(ids)
        rows.append({**requirement, "declared_roles": assignments})
    if not rows:
        reason = "unparsed_requirements"
    elif any(not row["declared_roles"] for row in rows):
        reason = "missing_role_declarations"
    else:
        reason = "declared_roles_unverified"
    return {
        "status": "unresolved",
        "scientifically_certified": False,
        "reason": reason,
        "requirements": rows,
    }
