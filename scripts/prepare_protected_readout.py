"""Freeze term-removal evidence, protected events and compact single-edit prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from autoformalism.research import readout_protection as policy
from scripts import readout_transfer_prompts as previous
from scripts import readout_transfer_screen as s

ROOT = Path("output/orion-protected-readout-20261214")
PROTOCOL = Path("docs/PHASE_C_PROTECTED_READOUT.md")
SCREEN = "37636607ff2af8a26b266931a1284b402bb2ac103f2b418b24e82c397eca01b3"
SUMMARY = "b602272edbf27d14932008275a5e38de701f95a7ab7ea0e9e4993c600448b7a5"
api = previous.api
f = s.f

SYSTEM = (
    "Revise one term in glucose disposal U. Return exactly three different "
    "nonlinear expressions, one expression per field, no commentary. The "
    "runtime retains the fixed terms and Uii and refits the shared delay "
    "and all nonnegative coefficients including the intercept. Each replacement "
    "must contain the editable signal. Do not repeat the linear or square "
    "controls. Do not return a list of terms, an equation or coefficients. "
    "Respect the protected events on both starts. The square reduced mean "
    "error but increased error on the largest meal. Aim to keep the benefits "
    "of curvature while limiting this overshoot. Signals are normalized "
    "and nonnegative. Use only the allowed signal names and the following "
    "grammar. Allowed forms are a signal, x*y, x**2, x/(1+y), log(1+x), "
    "tanh(x), and compositions. x and y stand for expressions. No H in a "
    "denominator, no implicit multiplication or other numbers or sums. Limit "
    "each expression to 4 signal occurrences after expanding squares, "
    "2 nested functions and 128 characters."
)


def source():
    """Authenticate the accepted training-only rosters and historical controls."""
    cases, shots, screen, results = s.load(s.ROOT)
    previous_run = f.sealed_read(s.ROOT / "summary.json")
    if (
        screen["artifact_sha256"] != SCREEN
        or previous_run["artifact_sha256"] != SUMMARY
    ):
        raise ValueError("Wrong training transfer results")
    return cases, shots, screen["parents"], results, previous_run["parents"]


def _square(name: str, prior: dict) -> dict:
    """Bind both historical reviews to the hash of their exact fitted profiles."""
    selected = prior["parents"][name]["arms"]["deterministic"]["selected"]
    responses = {}
    for start in f.STARTS:
        label = f"{name}-{start}-deterministic"
        rows = f.sealed_read(s.ROOT / "profiles" / f"{label}.json")["result"]
        for key, trial in rows.items():
            if trial["best"] is not None:
                path = s.ROOT / "reviews" / f"{label}-{key}.json"
                trial["review"] = f.sealed_read(path)["result"]
        if f.content_hash(rows) != prior["profiles_with_reviews"][label]:
            raise ValueError("Changed historical fits")
        responses[start] = rows[selected]["review"]
    return responses


def _packet(case, shots, parent, tables, recipe, square):
    """Show matched errors and bounds. Never supply a preferred replacement."""
    common = parent["common"]
    context = {
        "roles": {
            k: case[0][0]["descriptions"][k]
            for k in [*recipe["signals"], "U", "I", "Uii"]
        },
        "requirements": [r["text"] for r in case[0][0]["requirements"]],
        "model": "Uii + intercept + one gain per fixed term and one on the edit. "
        "H is delayed insulin with common initial level. Gp is simulated. "
        "Other signals are supplied. The remaining signals are RMS normalized.",
        "allowed_signals": ["H", *recipe["signals"]],
        "editable": recipe["editable"],
        "fixed": recipe["fixed"],
        "support": recipe["support"],
        "definitions": "without_over_reference is the NMSE ratio after removing "
        "each term and reselecting. High means valuable. omission_frequency "
        "is its frequency in grouped omission searches. Each event must fit "
        "under its disposal NMSE cap. Preserve at least half each observed "
        "initial gap in the correct direction. Both starts use the same form.",
        "event_columns": ["id", "meal_g", "linear_U_nmse", "square_U_nmse", "cap"],
        "starts": [],
    }
    for start, table in zip(f.STARTS, tables, strict=True):
        limits = recipe["limits"][start]
        original = common["starts"][start]
        evidence = previous._discrepancies(
            case, shots[start], table, common["key"], original
        )
        errors = square[start]["event_targets"]
        # Include the full event budget table but focus samples on the guard
        # and the event most helped by the previous square.
        helped = max(table["ids"], key=lambda i: limits["nmse"][i] - errors[i]["U"])
        examples = [
            e for e in evidence["events"] if e["id"] in {*limits["hard"], helped}
        ]
        context["starts"].append(
            {
                "hard_events": limits["hard"],
                "events": [
                    [
                        i,
                        recipe["doses"][i],
                        round(limits["nmse"][i], 8),
                        round(errors[i]["U"], 8),
                        round(limits["caps"][i], 8),
                    ]
                    for i in table["ids"]
                ],
                "linear_samples_columns": evidence["columns"],
                "linear_samples": examples,
            }
        )
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": json.dumps(
                    context, sort_keys=True, separators=(",", ":"), allow_nan=False
                ),
            },
        ],
        "schema": previous._object({s: {"type": "string"} for s in policy.SLOTS}),
    }


def prepare(root: Path) -> dict:
    """Stage one compact request per supported parent with identical arm evidence."""
    cases, shots, parents, results, _ = source()
    prior = f.sealed_read(s.ROOT / "summary.json")
    if prior["artifact_sha256"] != SUMMARY:
        raise ValueError("Changed prior controls")
    requests, recipes = {}, {}
    for i, name in enumerate(s.upstream.PARENTS):
        tables = s.screens(results, name, "common")
        p = parents[name]
        signals = sorted(set(tables[0]["scales"]) - {s.d.LAG})
        amounts = policy.doses(cases[name][0][2])
        if any(
            set(t["scales"]) != {s.d.LAG, *signals} or set(t["ids"]) != amounts.keys()
            for t in tables
        ):
            raise ValueError("Unmatched start signals or events")
        try:
            edit = policy.bind(p, signals)
        except ValueError as exc:
            recipes[name] = {"abstained": str(exc)}
            continue
        req = f"e{i:02d}"
        recipes[name] = edit | {
            "request": req,
            "doses": amounts,
            "diagnostic_only": not p["triggered"],
            "limits": {
                k: policy.limits(v, amounts) for k, v in p["common"]["starts"].items()
            },
        }
        requests[req] = _packet(
            cases[name], shots[name], p, tables, recipes[name], _square(name, prior)
        )
    manifest = (
        api.prepare(root / "gpu", requests, keep_order=True) if requests else None
    )
    files = (
        PROTOCOL,
        Path(__file__),
        *(Path(m.__file__) for m in (policy, previous, previous.grammar, api)),
    )
    with f._lock(root):
        return f.sealed_write(
            root / "plan.json",
            {
                "screen": SCREEN,
                "summary": SUMMARY,
                "parents": recipes,
                "manifest": f.content_hash(manifest),
                "code": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files
                },
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    plan = prepare(parser.parse_args().root)
    print(
        plan["artifact_sha256"],
        {k: r.get("request") for k, r in plan["parents"].items()},
    )
