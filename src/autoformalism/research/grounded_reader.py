"""Apply only supported repairs to a staged language reading."""

from __future__ import annotations

import json
import re
from copy import deepcopy

from autoformalism.research import clause_reader as clauses
from autoformalism.research import role_evidence as audit
from autoformalism.research import role_reader

QUALIFIED = re.compile(
    r"\b(?:if|unless|except|excluding|when|sometimes|optional|might|may|could"
    r"|perhaps|either|instead|provided|example|or|no|cannot|not|never|without|previously"
    r"|formerly|signed|deviation|offset|difference)\b|[?\"“”]",
    re.I,
)
COMPOSITE = "transport_source_exchange"
UNRESOLVED = {"kind": "unresolved"}


def unpack(packet: dict, response: dict | None) -> tuple[dict, list[str]]:
    """Check each symbol in its own citation. This cannot certify meaning."""
    if response is None:
        return UNRESOLVED, ["No valid independent reply"]
    clauses.prior._check(packet, response)
    lines = json.loads(packet["messages"][1]["content"])["lines"]
    raw = response["relation"]
    result = {"kind": raw["kind"]}
    problems = []
    for field, pair in raw.items():
        if field == "kind":
            continue
        name, source = pair["channel"], pair["source"]
        result[field] = name
        if name in {"latent", "none"}:
            if source != "none":
                problems.append(f"{field} cites a line for an absent channel")
        elif source == "none" or not audit.mentions(lines[source], name):
            problems.append(f"{source} does not name {name} for {field}")
    if role_reader._invalid_roles(result):
        problems.append("Incompatible roles")
    return result, problems


def _collective(lines: dict, names: set, confirmation: dict | None) -> str | None:
    """Require a complete antecedent, a directive and no conflicting exception."""
    # The antecedent is the complete declared set. A subset, competing set
    # or a conflicting directive defeats this narrow inference.
    if not names:
        return None
    scope = re.compile(
        r"\b(?:unless|except|exclude|exclude[ds]|omit|ignore|optional|only one"
        r"|subset|choose|either|never|forbid\w*|instead|disallow\w*|prohibit\w*)\b"
        r"|\b(?:use|apply|select|include|feed) (?:only |the )*selected\b"
        r"|\b(?:do|must|shall) not (?:use|include|apply|drive|feed)\b"
        r"|\b(?:use|apply|select|include|feed)\b[^.]*\bonly\b",
        re.I,
    )
    for line in lines.values():
        if scope.search(line) and (
            re.search(r"\b(?:inputs?|signals?|them|either|both)\b", line, re.I)
            or any(audit.mentions(line, n) for n in names)
        ):
            return None
    antecedent = None
    for key, line in lines.items():
        mentioned = {n for n in names if audit.mentions(line, n)}
        if mentioned:
            antecedent = (
                key
                if (
                    mentioned == names
                    and re.search(r"\bexternal inputs?\b", line, re.I)
                    and not QUALIFIED.search(line)
                )
                else None
            )
            continue
        if scope.search(line) or re.search(
            r"\b(?:auxiliaries|covariates|other inputs|outputs|targets|readings)\b",
            line,
            re.I,
        ):
            antecedent = None
        if not antecedent:
            continue
        command, *tail = re.split(
            r" without ", line.rstrip("."), maxsplit=1, flags=re.I
        )
        if tail and re.search(
            r"\b(?:use|using|include|including|apply|applying|omit\w*|if|unless"
            r"|input\w*|signal\w*)\b",
            tail[0],
            re.I,
        ):
            continue
        if not re.fullmatch(
            r"(?:use|incorporate|include|feed|apply) (?:these|all|the resulting) "
            r"(?:(?:supplied|external|declared) )*(?:inputs|signals) "
            r"(?:into|in|to) (?:the )?(?:continuous-time )?(?:equations?|model)",
            command,
            re.I,
        ):
            continue
        if confirmation is None or confirmation == {
            "scope": "all",
            "source": antecedent,
            "rule": key,
        }:
            return key
    return None


def _requires_path(lines: dict, key: str) -> bool:
    """An affirmative directive must govern the effect, not just name it."""
    text = lines[key]
    if QUALIFIED.search(text) or not re.search(
        r"\b(?:path\w*|effect|impact|response|drive\w*|coupling)\b", text, re.I
    ):
        return False
    if re.match(r"^[-*] ", text):
        lead = lines.get(f"L{int(key[1:]) - 1}", "")
        return bool(
            not QUALIFIED.search(lead)
            and re.search(r"\brequired (?:mechanisms?|relationships?):$", lead, re.I)
        )
    return bool(
        re.match(
            r"(?:for [^,]+, )?(?:recover|explain|model|represent) "
            r"(?:(?:a|an|the|how) )?(?:causal |internal |delayed )*"
            r"(?:path\w*|effect|impact|response|coupling)\b",
            text,
            re.I,
        )
    )


def _inputs(lines, answers, initial, rows, use, notes, followups=None):
    """A required external path implies use. Never reverse that implication."""
    inputs = answers["inputs"] or {}
    directive = _collective(lines, set(inputs), use)
    earlier = initial["inputs"] or {}
    for name, claim in inputs.items():
        old = earlier.get(name, {}).get("value")
        now = claim["value"]
        key = "inputs." + name
        if {old, now} == {"forbidden", "required"}:
            role_reader._change(
                answers,
                key,
                claim | {"value": "unresolved"},
                notes,
                "conflicting input readings",
            )
        elif directive:
            # The only reopenable abstention cited the complete list instead
            # of its instruction. Never undo an upstream conflict veto.
            if now == "unresolved" and not (
                old == "unspecified"
                and use
                and claim["evidence"] == use["source"]
                and (followups or {}).get(key) == claim
            ):
                continue
            value = (
                "unresolved"
                if ("forbidden" in (old, now) or old == "unresolved")
                else "required"
            )
            role_reader._change(
                answers,
                key,
                {"value": value, "evidence": directive},
                notes,
                "complete input list and explicit directive",
            )
        elif "unresolved" not in (old, now):
            for role, ids in rows:
                if (
                    role["kind"]
                    not in {"path", "delayed_path", "nonlinear_feedback_memory"}
                    or role["driver"] != name
                    or len(ids) != 1
                ):
                    continue
                src = lines[ids[0]]
                sole = len(inputs) == 1 and re.search(r"\binput\b", src, re.I)
                if not (sole or audit.mentions(src, name)) or QUALIFIED.search(src):
                    continue
                if not _requires_path(lines, ids[0]):
                    continue
                if now == "required" and re.search(
                    r"\b(?:use|feed|incorporate|supply|apply|drive)\b",
                    lines.get(claim["evidence"], ""),
                    re.I,
                ):
                    continue
                value = "unresolved" if "forbidden" in (old, now) else "required"
                role_reader._change(
                    answers,
                    key,
                    {"value": value, "evidence": ids[0]},
                    notes,
                    "required external driver",
                )
                break


def _baseline(data: dict, cited: str | None) -> str | None:
    """Restore only a unique literal declaration cited in the disputed answer."""
    matches = []
    for name in data["channels"]["auxiliaries"]:
        pattern = (
            rf"(?:[-*] )?(?-i:{re.escape(name)})(?:\(t\))?\s*:\s*"
            r"(?:supplied )?baseline[ -](?:loss|removal)(?:[ -]like)? rate\.?"
        )
        for key, line in data["lines"].items():
            if re.fullmatch(pattern, line.replace("\x60", ""), re.I):
                matches.append((name, key))
    return matches[0][0] if len(matches) == 1 and matches[0][1] == cited else None


def _storage_sign(data, rows, answers, sign, notes):
    """Require an explicit constraint on an already assigned storage level."""
    stores = [(r, ids) for r, ids in rows if r["kind"].endswith("_storage")]
    if (
        not answers["conditions"]
        or len(stores) != 1
        or len(data["channels"]["targets"]) != 1
    ):
        return
    ((relation, ids),) = stores
    level = relation["endpoint"]
    claim = answers["conditions"]["nonnegative"][level]
    if claim["value"] != "unspecified" or relation["kind"] != "isolated_storage":
        return
    lines = data["lines"]
    if any(
        re.search(r"\b(?:deviation|signed|offset|difference|anomaly)\b", s, re.I)
        for s in lines.values()
        if audit.mentions(s, level)
    ):
        return
    for key, line in lines.items():
        if QUALIFIED.search(line):
            continue
        scoped = (
            key in ids
            and re.search(
                r"(?:^\w+ |,\s*|\band )non-?negative storage(?:[,.]| and |$)",
                line,
                re.I,
            )
            and re.match(r"(?:represent|model|require|include|maintain)\b", line, re.I)
        )
        linked = (
            re.fullmatch(r"(?:keep|maintain) storage non-?negative\.?", line, re.I)
            and f"L{int(key[1:]) - 1}" in ids
        )
        if scoped or linked:
            confirmed = (
                sign
                and sign["target"] == level
                and sign["rule"] == key
                and audit.mentions(lines.get(sign["source"], ""), level)
            )
            disputed = (linked or sign is not None) and not confirmed
            role_reader._change(
                answers,
                "nonnegative." + level,
                {"value": "unresolved" if disputed else "explicit", "evidence": key},
                notes,
                "disputed storage constraint"
                if disputed
                else "explicit constraint on the bound storage level",
            )
            return


def _merge_facets(lines: dict, rows: list, notes: list) -> list:
    """Combine adjacent facets only within an explicitly enumerated balance."""
    facets = set(COMPOSITE.split("_"))
    indices = [i for i, (r, _) in enumerate(rows) if r["kind"] == COMPOSITE]
    if len(indices) != len(facets) or any(
        rows[i][0] != rows[indices[0]][0] for i in indices
    ):
        return rows
    ids = [s for i in indices for s in rows[i][1]]
    if len(ids) != len(facets):
        return rows
    first = int(ids[0][1:])
    lead = f"L{first - 1}"
    if ids != [f"L{first + j}" for j in range(len(ids))] or not re.search(
        r"\bbalance\b.*\b(?:three|3)\b", lines.get(lead, ""), re.I
    ):
        return rows
    parts = [facets & set(re.findall(r"\w+", lines[key].lower())) for key in ids]
    if (
        any(len(part) != 1 for part in parts)
        or set.union(*parts) != facets
        or any(QUALIFIED.search(lines[k]) for k in [lead, *ids])
    ):
        return rows
    notes.append(f"Merged {ids} under one explicit balance ({lead}).")
    rows[indices[0]] = (rows[indices[0]][0], [lead, *ids])
    return [row for i, row in enumerate(rows) if i not in indices[1:]]


def _regulator(excerpt: str, data: dict, review: dict, source: str) -> bool:
    """A citation listing two quantities cannot on its own assign their roles."""
    actors = re.findall(
        r"\b(\w+)\s+(?:regulates?|modulates?|inhibits?|controls?)\b", excerpt, re.I
    )
    if len(actors) != 1 or len(data["channels"]["targets"]) != 2:
        return False
    actor = actors[0]
    if actor in data["channels"]["targets"]:
        return actor == review["driver"]
    # Accept a descriptor immediately before exactly one target in the cited
    # declaration, including a short modifier like "speed reading m".
    if len(actor) < 3 or actor.lower() in {"itself", "which", "that", "this", "they"}:
        return False
    line = data["lines"].get(source, "").replace("`", "")
    choices = {
        name
        for name in data["channels"]["targets"]
        if re.search(
            rf"(?i:\b{re.escape(actor)}) (?!and\b|or\b)(?:\w+ )?"
            rf"{re.escape(name)}(?!\w)",
            line,
        )
    }
    return choices == {review["driver"]}


def _adjudicate(slot, ids, prior, review, data, notes, source):
    """Only reopen a disputed kind. A new answer alone cannot override a reading."""
    lines = data["lines"]
    excerpt = " ".join(lines[i] for i in ids)
    kind = prior["kind"]
    # A generic external path needs independent support when a clause describes
    # regulation and never names the claimed external signal.
    doubtful = (
        kind in {"path", "delayed_path"}
        and not audit.mentions(excerpt, prior["driver"])
        and re.search(
            r"\b(?:regulat\w*|modulat\w*|inhibit\w*|control\w*)\b", excerpt, re.I
        )
    )
    if doubtful:
        if (
            review["kind"] == "delayed_removal"
            and not QUALIFIED.search(excerpt)
            and _regulator(excerpt, data, review, source)
            and re.search(r"\b(?:delay\w*|lag\w*|memory)\b", excerpt, re.I)
            and re.search(
                r"\b(?:remov\w*|loss|deplet\w*|eliminat\w*|disposal|clearance)\b",
                excerpt,
                re.I,
            )
            and not any(
                audit.mentions(excerpt, n) for n in data["channels"]["external_inputs"]
            )
        ):
            notes.append(f"{slot} reclassified by independent reading of {ids}.")
            return review
        notes.append(f"{slot} regulator vs external driver unresolved at {ids}.")
        return UNRESOLVED
    # Require a second no-obligation judgment before setting aside an apparent
    # balance with no named facet, or an unresolved descriptive statement.
    facet = any(re.search(rf"\b{w}\b", excerpt, re.I) for w in COMPOSITE.split("_"))
    if (
        review["kind"] == "no_requirement"
        and (kind == "unresolved" or (kind == COMPOSITE and not facet))
        and re.fullmatch(
            r"(?:the )?(?:unknown )?(?:\w+ ){0,2}(?:parameters|coefficients|constants) "
            r"are (?:common|shared|identical) across (?:all )?"
            r"(?:events|experiments|trials|runs|trajectories)\.?",
            excerpt,
            re.I,
        )
    ):
        notes.append(f"{slot} independent review found a condition at {ids}.")
        return review
    return prior


def repair(text: str, rows: list, base: dict, reviews: dict | None = None) -> tuple:
    """Keep upstream receipts intact, audit decisions and rerun schema checks."""
    answers, parts = deepcopy((base["answers"], base["bindings"]))
    clauses.assemble(text, rows, answers, parts)
    data = clauses._context(text, rows)
    packets = audit.questions(data, answers)
    if reviews is not None:
        if packets.keys() != reviews.keys():
            raise ValueError("Incomplete or surplus independent reviews")
        for key, reply in reviews.items():
            if reply is not None:
                clauses.prior._check(packets[key], reply)
    replies = reviews or {}
    notes = []
    evidence = {}
    roles = []
    for i, group in enumerate((answers["mechanisms"] or {}).get("obligations", []), 1):
        slot = f"m{i}"
        ids = group["evidence"]
        prior = (parts[slot] or {"relation": UNRESOLVED})["relation"]
        fresh = UNRESOLVED
        if reviews is not None:
            candidate, problems = unpack(packets[slot], reviews[slot])
            evidence[slot] = {"reading": candidate, "problems": problems}
            if not problems:
                fresh = candidate
        if prior.get("baseline") == "none" and prior["kind"] == "delayed_removal":
            cite = (base["followups"].get(slot + ".baseline") or {}).get("support")
            unique = _baseline(data, cite)
            if unique:
                prior = prior | {"baseline": unique}
                notes.append(f"{slot} restored declared baseline {unique} ({cite}).")
        reading = (replies.get(slot) or {}).get("relation", {})
        source = reading.get("driver", {}).get("source")
        roles.append((_adjudicate(slot, ids, prior, fresh, data, notes, source), ids))
    merged = _merge_facets(data["lines"], roles, notes)
    _storage_sign(data, merged, answers, replies.get("sign"), notes)
    _inputs(
        data["lines"],
        answers,
        base["initial"],
        merged,
        replies.get("use"),
        notes,
        base["followups"],
    )
    if answers["mechanisms"] is not None:
        answers["mechanisms"] = {
            "obligations": [{"evidence": ids} for _, ids in merged]
        }
    bindings = {f"m{i}": {"relation": r} for i, (r, _) in enumerate(merged, 1)}
    clauses.assemble(text, rows, answers, bindings)
    return answers, bindings, notes, evidence
