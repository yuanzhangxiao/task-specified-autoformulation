"""Offline comparison with embedded curves, equations, scientific roles and grades."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.joint_construction.report import encode
from scripts.process_evidence import report as publish
from scripts.process_evidence import verify_package

from . import figure, ledger

README = """Which mechanisms does the public task require?

Open REPORT.html in a browser. Everything needed for the plots is in that file.
Each table row opens an example with the public mechanism statement, proposed
roles, fitted equations, and the training and development validation trajectories.
The upper-right reader control changes which reading is used for the comparison.
Independent judgments are by an AI agent and require expert confirmation.

This study begins at the previously retained training candidates. Each extra
revision attempt has a paired refitting attempt. "Required only" replaces an
edit with its paired refit if none of its motivating predicates was judged
required. This includes disputed readings. The report separates the effects.
All readers use the same proposal slate. A scientific grade can be withheld
even when the equation still supplies a numerical forecast.

Each CSV is UTF-8. Use the policy before the slash for the experimental arm.
The suffix /primary is the reported selection, /reference the numerical one,
and /scientific the fully supported alternative if one exists. The prefix
direct_ denotes the second reader, an exploratory follow-up on these systems.
The absence of that prefix denotes the two-question reader, except for the
historical previous_control, previous_revision and strict arms.
- choices.csv contains forecasts, selection slots, grades and scores.
- events.csv records event and output errors. Average outputs within event,
  then average whole events per system, then average the systems uniformly.
- requirements.csv contains automatic findings for both readers on every
  displayed model. Check role and coverage before interpreting support.
- interpretation.csv compares scoped propositions and independent labels,
  including the blind wording controls. Overlapping panels must not be pooled.
- evidence.json contains the remaining report data, including blinded grades,
  decoded votes, complete terms, initializations, scales and coefficients.
  Numeric curves appear once in the HTML to keep the package small.
  The independent text review distinguishes a required effect from specific
  ways of realizing it. A reviewer uncertainty is left undecided. The sign
  convention diagnostic is conditional on free hidden coordinates. It can
  flag sensitivity of a check without implying that a physical definition
  permits a change of sign.

Run the trusted verify_package.py from the repository under python -I -S
with the archive path and its independently supplied SHA-256 as arguments.
It checks the archive membership and file digests, matches the HTML to the
tables, and recomputes the training and validation scores from their curves.
It does not call a solver, execute browser code or certify scientific truth.
The evaluation used no official test measurements. No credentials or raw
response logs are included in this report.
"""


def render(data: dict):
    here = Path(__file__).parent
    template = (here / "reader.html").read_text(encoding="utf-8")
    js = (here / "reader.js").read_text(encoding="utf-8")
    if template.count("/*DATA*/") != 1 or template.count("/*READER*/") != 1:
        raise ValueError("Ambiguous report template")
    return template.replace("/*READER*/", js).replace("/*DATA*/", encode(data))


def model_rows(s: dict):
    for policy, v in s["table"].items():
        key = v["key"]
        model = s["trials"][key]
        yield {
            "system": s["system"],
            "choice": policy,
            "id": model["label"],
            "slot": key,
            "training_nmse": v["loss"],
            "validation_nmse": v["validation"],
            "automatic": v["grade"],
            "supported": v["supported"],
            "independent_equation_review": model["review"]["verdict"],
            "fallbacks": v["fallbacks"],
            "solver_count": v["solver_count"],
            "max_solver_sd": v["solver_max"],
        }


def evidence_rows(s: dict):
    for k, t in s["trials"].items():
        for name in ledger.MODES:
            for c in t[name]["evidence"]:
                yield {
                    "system": s["system"],
                    "reader": name,
                    "id": t["label"],
                    "slot": k,
                    "coverage": s["analysis"][name]["scope"]["coverage"][
                        "cited_all_bullets"
                    ],
                    "endorsement": t[name]["grade"]["supported"],
                    "citation": c.get("citation"),
                    "source": c["source"],
                    "target": c["target"],
                    "property": c["kind"],
                    "quote": c.get("quote"),
                    "role": c["role"],
                    "votes": c.get("votes"),
                    "presence": c.get("presence", c["status"]),
                    "obligation_result": c["status"]
                    if c["role"] in {"required", "forbidden"}
                    else None,
                }


def text_rows(data: dict):
    for panel in ("claims", "grid"):
        for row in data["clauses"][panel]["rows"]:
            yield {
                "panel": panel,
                "id": row["key"],
                "citation": row["citation"],
                "statement": row["statement"],
                "source": row["source"],
                "target": row["target"],
                "property": row["kind"],
                "reference": row["reference"],
                "two_questions": row["paired"],
                "direct": row["direct"],
                "reason": row["reason"],
                "effect": row["effect"],
                "omission": row["omission"],
                "scope": row["scope"],
            }
    rows = [data["readers"][name]["language"]["blind"]["rows"] for name in ledger.MODES]
    for a, b in zip(*rows, strict=True):
        if a["id"] != b["id"] or a["reference"] != b["reference"]:
            raise ValueError("Wording control mismatch")
        p = a["probe"]
        yield {
            "panel": "blind",
            "id": a["id"],
            "citation": a["pair"],
            "statement": a["statement"],
            "source": p["source"],
            "target": p["target"],
            "property": p["kind"],
            "reference": a["reference"],
            "two_questions": a["read"],
            "direct": b["read"],
            "reason": a["why"],
            "effect": None,
            "omission": None,
            "scope": None,
        }


def tables(data: dict):
    out = {}
    for file, fn in (("choices", model_rows), ("requirements", evidence_rows)):
        out[file + ".csv"] = publish.tabular(
            [r for s in data["systems"] for r in fn(s)]
        )
    out["interpretation.csv"] = publish.tabular(list(text_rows(data)))
    out["events.csv"] = publish.tabular(
        [
            {k: v for k, v in row.items() if k != "per_output"}
            | {"output": t, "output_nmse": value}
            for s in data["systems"]
            for row in s["events"]
            for t, value in row["per_output"].items()
        ]
    )
    return out


def files(data: dict):
    compact = data | {
        "systems": [
            {
                k: v
                for k, v in s.items()
                if k not in ("events", "training", "validation")
            }
            for s in data["systems"]
        ]
    }
    body = {
        "REPORT.html": render(data).encode(),
        "evidence.json": (
            json.dumps(
                compact, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2
            )
            + "\n"
        ).encode(),
        "README.txt": README.encode(),
        "verify_package.py": Path(verify_package.__file__).read_bytes(),
        **tables(data),
    }
    png = figure.draw(data)
    if png is not None:
        body["comparison.png"] = png
    body["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in sorted(body.items())
    ).encode()
    return body


def deliver(folder: Path, data: dict):
    docs = files(data)
    blob = publish.archive(docs)
    target = folder / "mechanism-scope.zip"
    pin = hashlib.sha256(blob).hexdigest()
    publish.save(target, blob)
    result = verify_package.verify(target, pin)
    for name, v in docs.items():
        publish.save(folder / name, v)
    return result, pin


def attach_orientation(data: dict, certificate: dict) -> dict:
    """Do not mix an interpretive diagnostic with the selection procedure."""
    if certificate["review"] != data[ids.DIGEST]:
        raise ValueError("Changed orientation review")
    for name in ledger.MODES:
        tasks = certificate["results"][name]["tasks"]
        if tasks.keys() != {s["key"] for s in data["systems"]}:
            raise ValueError("Different orientation panel")
        prefix = "direct_" if name == "direct" else ""
        for s in data["systems"]:
            key = s["table"][prefix + "combined/primary"]["key"]
            if key != tasks[s["key"]]["selected"]:
                raise ValueError("Different equation in the diagnostic")
    return {
        **{k: v for k, v in data.items() if k != ids.DIGEST},
        "audit_seal": data[ids.DIGEST],
        "orientation": certificate,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("seal")
    p.add_argument("--orientation")
    args = p.parse_args()
    report = ids.read(args.folder / "audit.json", args.seal)
    if args.orientation:
        report = attach_orientation(
            report, ids.read(args.folder / "orientation.json", args.orientation)
        )
    verification, pin = deliver(args.folder, report)
    print(verification)
    print(pin)
