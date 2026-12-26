"""Measure extraction errors separately from the scientific grade of a frozen model.

No module in construction, fitting or selection imports this audit.
"""

from __future__ import annotations

from collections import Counter

from scripts.joint_construction import requirements

from . import entailment, interpret

TYPES = {
    "a": "shared_loss",
    "b": "accumulation",
    "c": "adaptation",
    "d": "opposition",
    "e": "upstream",
}
KNOWN = ("allowed", "required", "unclear")


def outcomes(items: list[dict], method: str):
    """Unclear is a distinct outcome regardless of the reference polarity."""
    counts = dict.fromkeys(
        ("tp", "fp", "tn", "fn", "unclear_positive", "unclear_negative"), 0
    )
    for item in items:
        x, y = item[method], item["expected"]
        if x not in KNOWN or type(y) is not bool:
            raise ValueError("Unsupported answer or label")
        col = (
            {
                "unclear": "unclear_positive" if y else "unclear_negative",
                "required": "tp" if y else "fp",
                "allowed": "fn" if y else "tn",
            }
        )[x]
        counts[col] += 1
    return {**counts, "total": len(items), "correct": counts["tp"] + counts["tn"]}


def extract(vote: dict, second: dict, gold: dict, line: str):
    """An independent reader judged existence in a bullet, not attachment to a role."""
    if not vote["quote"] == second["quote"] == gold["quote"]:
        raise ValueError("Reading refers to a different statement")
    checks = []
    for letter, k in TYPES.items():
        expected = gold["claims"][letter]["status"]
        if expected not in {"required", "optional", "unsupported"}:
            raise ValueError("Unexpected reference interpretation")
        first = entailment.baseline(vote, k)
        critique = {d["verdict"] for d in second["tests"] if d["kind"] == k}
        tested = (
            "required"
            if "required" in critique
            else "allowed"
            if critique == {"allowed"}
            else "unclear"
        )
        checks.append(
            {
                "line": line,
                "kind": k,
                "original": first,
                "critique": tested,
                "reading": expected,
                "expected": expected == "required",
            }
        )
    return checks


def support(brief, prior: dict, bound: dict, details: list[dict], second: dict):
    """Conditional diagnostic only. Earlier formal obligations are never altered.

    Supplementary suggestions need a necessity vote to become an obligation.
    An explicit omission allowance can separate a conjectured upstream relay
    from a confirmed return or opposing response. Keep unknowns visible.
    """
    rows = {interpret.identity(g): g for g in details}
    if len(rows) != len(details) or set(rows) != {
        interpret.identity(g) for g in bound["strict"]
    }:
        raise ValueError("Incomplete or duplicated check")
    votes = {
        (line, r["source"], r["target"], r["kind"]): r["verdict"]
        for line, v in second.items()
        for r in v["tests"]
    }
    if len(votes) != sum(len(v["tests"]) for v in second.values()) or set(
        votes.values()
    ) - set(KNOWN):
        raise ValueError("Duplicate or unknown verdict")
    hard = {interpret.identity(r) for r in bound["prior"]}
    exclusive = {(s, t) for _, s, t, k in hard if k == "exclusive_relay"}
    keep = []
    optional = []
    unclear = []
    for key, detail in rows.items():
        line, s, t, k = key
        decision = votes.get(key, "unclear")
        action = "retained"
        if key not in hard:
            if decision == "allowed":
                action = "optional proposal"
            elif decision == "unclear":
                unclear.append(key)
        elif (
            k in interpret.RELAY
            and (s, t) not in exclusive
            and any(
                (line, s, t, prop) in rows
                and votes.get((line, s, t, prop)) == "required"
                for prop in interpret.RESPONSE
            )
        ):
            if votes.get((line, s, t, "upstream")) == "allowed":
                action = "optional upstream route"
            elif votes.get((line, s, t, "upstream"), "unclear") == "unclear":
                unclear.append(key)
        if action == "retained":
            keep.append(detail)
        else:
            optional.append({"claim": key, "reason": action, "test": detail["status"]})
    retained = prior | {
        "claims": keep,
        "missing": [*prior["missing"], *bound["unparsed"]],
    }
    covered = requirements.coverage(brief, retained)["cited_all_bullets"]
    grades = Counter(g["status"] for g in keep)
    status = (
        "conflict"
        if grades["conflict"]
        else "unresolved"
        if not keep or not covered or unclear or grades["unresolved"]
        else "consistent"
    )
    return {
        "retained": [interpret.identity(d) for d in keep],
        "counts": dict(grades),
        "conditional": status,
        "covered": covered,
        "unclear": unclear,
        "optional": optional,
    }


def tasks(
    brief: object,
    record: dict,
    prior: dict,
    qwen: dict,
    additional: dict,
    reviewer: dict,
):
    """No post hoc model swap. Audit the same primary using each interpretation."""
    bound = record["reading"]
    if (
        prior["claims"] != bound["prior"]
        or not qwen.keys() == additional.keys() == reviewer.keys()
    ):
        raise ValueError("Different or incomplete statements")
    votes = []
    for line, v in qwen.items():
        votes += extract(v, additional[line], reviewer[line], line)
    cases = {}
    for name, model in record["models"].items():
        tests = model["strict"]["findings"]
        cases[name] = support(brief, prior, bound, tests, additional)
    return {"comparisons": votes, "conditions": cases}
