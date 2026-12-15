"""Post-hoc bookkeeping sensitivity analysis, preserving the original receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from autoformalism.llm.staged_topology import atomic_json
from autoformalism.research import public_age_ode as ode
from autoformalism.staged_topology import content_hash
from scripts import fit_public_age_proposals as trial
from scripts import prompt_20b_transport as api
from scripts import public_age_proposals as study

# Only an output label in the separate readout field can be redundant.
LABEL = re.compile(
    r"^(?:[ri]|(?:instantaneous\s+)?(?:incidence|rate|output)(?:\s+shape)?)"
    r"\s*(?:\(t\))?\s*[:=]\s*",
    re.I,
)
ANNOTATION = re.compile(
    r"(?:\s*;\s*\([\w\s,\-\u2011]+\)|\s+\(per\s+[\w\s\-\u2011]+\))\s*$",
    re.I,
)


def clean(reply: dict) -> dict:
    """Keep every scientific term, remove only redundant declarations or notation."""
    rows = {}
    for s in reply["states"]:
        key = s["name"], s["initial"], s["rhs"]
        if key in rows:
            if s["meaning"] != rows[key]["meaning"]:
                rows[key]["meaning"] += " / " + s["meaning"]
        else:
            rows[key] = s.copy()
    out = LABEL.sub("", reply["output"].strip())
    match = ANNOTATION.search(out)
    if match and match.start() > 0 and out[match.start() - 1] not in "+-/*":
        out = out[: match.start()]
    return reply | {"states": list(rows.values()), "output": out}


def replay(table: Path, batch: Path, original: Path, root: Path) -> dict:
    """Hold design fixed. Reassess only candidates whose syntax failed."""
    baseline = trial.experiment(table, batch, original)
    data = study.counts(table)
    replies = api.responses(batch)
    records = baseline["records"].copy()
    policy = {
        "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "original": content_hash(json.loads((original / "policy.json").read_text())),
    }
    trial._save_once(root / "policy.json", policy)
    changes = {}
    for label, reply in replies.items():
        if records[label]["status"] != "invalid":
            continue
        corrected = clean(reply)
        if corrected == reply:
            continue
        records[label] = trial._checkpoint(
            root / f"{label}.json",
            content_hash([label, policy, corrected]),
            lambda corrected=corrected: trial.screen(
                corrected, data.subset(0, 8), data.subset(8, 10)
            ),
        )
        changes[label] = {
            "output": corrected["output"],
            "states": len(corrected["states"]),
            "status": records[label]["status"],
            "reason": records[label].get("reason"),
        }
    chosen = trial.choose(records)
    trial._save_once(
        root / "selection.json", {"chosen": chosen, "records": content_hash(records)}
    )
    locked = {}
    for label in chosen.values():
        if label:
            locked[label] = trial._checkpoint(
                root / f"refit-{label}.json",
                content_hash([label, policy]),
                lambda label=label: trial.refit(records[label], data.subset(0, 10)),
            )
    trial._save_once(root / "locked.json", locked)
    for result in locked.values():
        if result["status"] == "forecast":
            result["evaluation"] = ode.score(data.subset(10, 12), result["forecast"])
    report = {
        "changes": changes,
        "records": records,
        "winner": chosen,
        "forecasts": locked,
    }
    atomic_json(root / "summary.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    r = cli.parse_args().root
    result = replay(r / "counts.tsv", r / "batch", r / "analysis", r / "replay")
    print(
        json.dumps({"changes": result["changes"], "chosen": result["winner"]}, indent=2)
    )
