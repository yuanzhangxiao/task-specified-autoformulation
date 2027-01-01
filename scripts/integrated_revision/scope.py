"""Complete disposition of the earlier audit questions, separate from run counts."""

from __future__ import annotations

import argparse
import csv
import io
from collections import Counter
from pathlib import Path

from scripts.formal_evaluation.identity import PROJECT
from scripts.integration_audit import index, inventory

REGISTER = PROJECT / "docs/PHASE_C_INTEGRATION_AUDIT_REGISTER.md"

# These keys identify audit questions, never tasks or observations.
CATEGORIES = {
    "inherited": "Retain the previous consumer and its exact documented limits.",
    "extended": "Use in a new decision where applicable. See the specified limit.",
    "report": "Disclose the evidence without letting it alter the estimator.",
    "assessment": "Keep downstream. Does not supply fit or selection evidence.",
    "specialist": "Needs additional data, a different contract or a narrower model.",
    "alternative": "Changes a policy or objective. Needs a separate comparison.",
}

RULES = (
    (
        "extended",
        "C10 C11 C26 C30 C34 C35 C36 C37 C94 C95",
        "Information screen, clean dense ODEs with fixed preparation. "
        "Reject or route a contradiction, never infer an individual edge from ties.",
    ),
    (
        "extended",
        "C31 C32 C33 C38 C39 C71 C96",
        "Bounded placement and fixed-point ablation. A sampled path can cancel "
        "elsewhere. No structural-necessity claim.",
    ),
    (
        "extended",
        "F21 F22 F23 F25 F29 F33 F34 F35 F49",
        "Sensitivity ranking and recovery on eligible repairs. Private coordinates "
        "only when structurally isolated. Exact vetoes remain external.",
    ),
    ("extended", "F42", "Mesh-only retry in a separate sensitivity arm."),
    (
        "report",
        "C05 C53 C109 C110 C81 C85 F53 F59",
        "Disclose residual scope, dependence, solver spread or replay differences. "
        "Do not promote a model from a plot, a removal or start agreement.",
    ),
    (
        "report",
        "C54 C97",
        "Pointwise simultaneous envelope for known error "
        "laws only. No noisy optimizer or automatic rejection from noisy responses.",
    ),
    (
        "assessment",
        "C55 C56 C57 C58 C59 C60 C93 C99 C105 C106 C107 F56",
        "Requires independent design evidence or separate interpretation. "
        "Do not select on later outcomes or infer a physical identity.",
    ),
    (
        "specialist",
        "C09 C21 C22 C23 C24 C25 C77 C78 C79 C80 C98 C101 C102 C108",
        "Separate contracts for sparse data, admissible initializers, restricted "
        "rates, readouts, discontinuities or release engines. Assumptions not generic.",
    ),
    (
        "specialist",
        "F37 F38 F39 F43 F44 F45 F46 F47 F52 F58 F60 F62 F63 F64 F65",
        "Specific noise, coordinate or transcription assumptions would change "
        "the deployment or fitting contract. Keep the existing independent tests.",
    ),
    (
        "alternative",
        "C27 C64 C65 C82 C83 C84 C86 C87 C100 C103 C104",
        "A different trigger, feature test, study budget or graph policy. "
        "The pointwise part of C27 is reported separately. No LLM graph revision.",
    ),
    (
        "alternative",
        "F17 F28 F30 F31 F32 F36 F48 F51 F55 F57 F61 F66 F67 F68",
        "Avoid cross-branch sharing, different weightings, extra starts and new "
        "families in this comparison. Local ablations address a narrower question.",
    ),
)


def decisions(entries: list[dict]) -> list[dict]:
    """Fail on a forgotten inactive item or a stale exception."""
    outputs = {r["id"]: r for r in entries}
    if len(outputs) != len(entries):
        raise ValueError("Duplicate audit question")
    schedule = {}
    for category, keys, reason in RULES:
        for key in keys.split():
            if key in schedule or key not in outputs:
                raise ValueError("Stale or ambiguous disposition " + key)
            schedule[key] = (category, reason)
    results = []
    for question in entries:
        key = question["id"]
        category, why = schedule.get(key, ("inherited", CATEGORIES["inherited"]))
        if category == "inherited" and question["combined"] not in {"On", "If", "Part"}:
            raise ValueError("Unassigned inactive item " + key)
        results.append(
            {
                **{k: question[k] for k in ("id", "kind", "topic", "name", "combined")},
                "disposition": category,
                "limit": why,
                "previous_scope": question["reading"],
            }
        )
    return results


def audit() -> list[dict]:
    text = REGISTER.read_text()
    files = {v for _, v, _ in inventory.LINK.findall(text)}
    sources = {name: index.parse(name, (PROJECT / name).read_text()) for name in files}
    return decisions(inventory.parse_register(text, sources))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    dest = parser.parse_args().csv
    rows = audit()
    for kind in sorted({r["kind"] for r in rows}):
        group = [r for r in rows if r["kind"] == kind]
        print(kind, len(group), dict(Counter(r["disposition"] for r in group)))
    if dest:
        data = io.StringIO()
        writer = csv.DictWriter(data, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        if not dest.exists():
            with dest.open("x", newline="") as f:
                f.write(data.getvalue())
        if dest.read_bytes() != data.getvalue().encode():
            raise ValueError("Different audit already exists")


if __name__ == "__main__":
    main()
