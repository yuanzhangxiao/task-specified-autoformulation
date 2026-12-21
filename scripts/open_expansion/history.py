"""Read the previous sealed replies. Never refit or resend a request."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import prompt_20b_transport as api
from scripts.curve_families import grammar
from scripts.equal_expansion import panel, study

from .formula import compile_form

INVERSE = re.compile(r"\b(?:atan|arctan|asinh|arcsinh)\s*\(")


def check_slot(text: str, status: str) -> dict:
    """Compare literal operation availability on completed slots."""
    try:
        shape = compile_form(text)
        parsed = True
        unfamiliar = not shape.old_operations()
    except ValueError:
        parsed = False
        unfamiliar = False
    return {
        "slots": 1,
        "originally_accepted": int(status == "valid"),
        "now_readable": int(parsed),
        "newly_readable": int(parsed and status != "valid"),
        "uses_extended_ops": int(unfamiliar),
        "literal_inverse": int(bool(INVERSE.search(text))),
    }


def audit(path: Path) -> dict:
    saved, _ = study.read(path)
    totals = {"all": Counter(), "outside": Counter()}
    for slug, labels in study.batches():
        parsed, log = api._collect(path / slug / "20b")
        for label, item in labels.items():
            group = panel.draw()[int(item["case"].split("-")[-1])].group
            for bucket in ("all", "outside") if group == "outside" else ("all",):
                counter = totals[bucket]
                counter["requests"] += 1
                counter[log[label]["status"]] += 1
                if label not in parsed:
                    continue
                _, checks = grammar.read(parsed[label])
                for slot, reason in checks.items():
                    counter.update(check_slot(parsed[label][slot], reason))
    return {
        "previous": saved["artifact_sha256"],
        **{k: dict(v) for k, v in totals.items()},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path)
    cli.add_argument("target", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            sealed_write(
                args.target / "history.json", audit(args.previous / "prompts")
            ),
            indent=2,
        )
    )
