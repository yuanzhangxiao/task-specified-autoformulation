"""Turn binding findings into typed actions. Preserve uncertainty and provenance."""

from __future__ import annotations

from dataclasses import dataclass

from scripts.flow_verifier import language, observable
from scripts.hypothesis_selection import policy
from scripts.independent_verifier import selection

NUMERIC = frozenset({"changed_response", "mesh_uncertain"})
MISSING = frozenset(
    {
        "measurement_or_matching",
        "no_matched_steps",
        "unavailable_variation",
        "absence_not_proved",
        "missing_observations",
        "no_measurements",
    }
)
LABELS = ("kind", "source", "target", "actor", "role")
FAILURES = ("conflicting", "unresolved")


def claim(f: dict) -> language.Claim:
    return language.Claim(*(f[k] for k in LABELS))


def identity(f: dict):
    """Compare the same bound subject, modality and citation, including repeats."""
    return tuple(f.get(k) for k in ("citation", *LABELS))


def precision_actors(f: dict) -> tuple[str, ...]:
    """Refine ONLY incomplete numerics, never a missing or contrary response."""
    if (
        f["kind"] != "opposing_recovery"
        or f["role"] != "required"
        or f["status"] != "unresolved"
    ):
        return ()
    e = f["evidence"]
    expected = e.get("expected", [])
    if (
        not expected
        or not all(expected)
        or expected != e.get("fitted")
        or e.get("missing_controls", True)
    ):
        return ()
    if not observable.response(f)["demonstrated"]:
        return ()
    out = []
    for a, items in sorted(e.get("attribution", {}).items()):
        if len(items) != len(expected):
            raise ValueError("Missing intervention")
        errors = [p["reason"] for p in items if not p["pass"]]
        if errors and set(errors) <= NUMERIC:
            out.append(a)
    return tuple(out)


@dataclass(frozen=True)
class Request:
    key: int
    q: language.Claim
    status: str
    reason: str
    action: str


def route(f: dict) -> str:
    """This is a choice of experiment. A missing witness alone proves no defect."""
    if f["role"] == "optional":
        return "optional"
    if f["status"] == "consistent":
        return "protect"
    if f["kind"] not in language.PROPERTIES:
        return "outside_language"
    if f["status"] == "conflict":
        return "edit_conflict"
    if (
        precision_actors(f)
        or f.get("refinement")
        or f["basis"]
        in {
            "scope_or_resolution",
            "integration",
            "mesh_uncertain",
            "changed_response",
        }
    ):
        return "numerical_uncertainty"
    if f["basis"] in {"needs_proof", "undefined_intervention", "no_clamp_for_readout"}:
        return "need_proof"
    if f["basis"] in MISSING:
        return (
            "need_observations" if f["basis"] != "absence_not_proved" else "need_proof"
        )
    if f["kind"] == "opposing_recovery":
        measured = observable.response(f)
        if not measured["informative"]:
            return "need_observations"
        if measured["failed_steps"]:
            return "edit_response"
        return "test_attribution"
    return "test_alternative"


def requests(hard: list[dict]) -> tuple[Request, ...]:
    return tuple(
        Request(i, claim(f), f["status"], f["basis"], a)
        for i, f in enumerate(hard)
        if (a := route(f))
        in {"edit_conflict", "edit_response", "test_attribution", "test_alternative"}
    )


def candidate(key: str, row: dict) -> policy.Candidate:
    c = policy.Candidate(
        key,
        row["loss"],
        tuple(row["cost"]),
        row.get("pattern", "fixed"),
        tuple(row["checks"]),
        (),
    )
    if "grade" in row and c.grade("protected") != row["grade"]:
        raise ValueError("Inconsistent grade")
    return c


def select(rows: dict, covered: bool) -> dict:
    """Partial checklists are reported separately from full endorsements."""
    pool = [candidate(k, v) for k, v in sorted(rows.items())]
    if not pool:
        raise ValueError("Missing initial pool")
    projected = selection.recommend(pool, True)
    complete = projected if covered else selection.recommend(pool, False)
    display = observable.present(pool, covered)
    return {
        "declared": projected,
        "complete": complete,
        "provisional": {k: display[k] for k in ("status", "choice")},
    }


def ceiling(loss: float) -> float:
    return loss + max(1e-4, 0.05 * loss)


def differences(before: list[dict], after: list[dict]) -> dict:
    """Keep formerly supported claims. Regressions cannot be offset by other wins."""
    wins, lost, added, softened = [], [], [], []
    for i, (p, c) in enumerate(zip(before, after, strict=True)):
        if identity(p) != identity(c) or p["role"] == "optional":
            raise ValueError("Changed binding predicate")
        a, b = p["status"], c["status"]
        if a == b:
            continue
        if b == "consistent":
            wins.append(i)
        if a == "consistent":
            lost.append(i)
        if b == "conflict":
            added.append(i)
        if a == "conflict" and b == "unresolved":
            softened.append(i)
    return {
        "passed": wins,
        "lost": lost,
        "new_conflicts": added,
        "softened": softened,
        "protected": not lost and not added,
    }


def launches(rows: dict, primary: str, editable: set[str], *, challenge: bool) -> dict:
    """Enroll a forecast intervention and fixed failure strata before any new fit."""
    if not editable <= rows.keys() or primary not in rows:
        raise ValueError("Unknown parent")
    jobs = {}

    def include(k, goal):
        jobs.setdefault(k, []).append(goal)

    if rows[primary]["grade"] in FAILURES:
        include(primary, "primary")
    if challenge:
        for grade in FAILURES:
            options = [k for k in editable if rows[k]["grade"] == grade]
            if options:
                key = min(
                    options, key=lambda k: (rows[k]["loss"], tuple(rows[k]["cost"]), k)
                )
                include(key, grade)
    return jobs
