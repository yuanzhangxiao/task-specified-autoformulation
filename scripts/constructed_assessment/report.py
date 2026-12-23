"""Build the standalone interactive report and tidy tables for the blind study."""

from __future__ import annotations

import argparse
import csv
import json
from io import StringIO
from pathlib import Path

from scripts.ordered_assessment import storage
from scripts.orion_assessment import records

from . import audit, exhibits, outcomes, task

HERE = Path(__file__).resolve().parent
SUMMARY = "485a7da9a3fee883322616a74d487ec01299ac952c47df979b3194a6634e6c4e"


def dashboard(summary: dict, cases: list[dict]) -> bytes:
    content = json.dumps(
        {
            "summary": {k: v for k, v in summary.items() if k != "supplement"},
            "cases": cases,
        },
        allow_nan=False,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    )
    protected = (
        content.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    )
    document = (HERE / "report.html").read_text()
    return (
        document.replace("__INTERFACE__", (HERE / "interface.js").read_text())
        .replace("__DATA__", protected)
        .encode()
    )


def csv_bytes(rows: list[dict]) -> bytes:
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode()


def tables(rows: list[dict], report: dict, cfg: dict):
    outcomes = []
    votes = []
    cases = []
    for arm in cfg["methods"]:
        a = report["methods"][arm]
        p = report["probabilities"].get(arm, {})
        outcomes.append(
            {
                "method": arm,
                "cases": a["count"],
                "detected": a["ban_power"]["k"],
                "identified_history": a["memory_power"]["k"],
                "wrong_N": a["false_n"]["k"],
                "wrong_C": a["false_c"]["k"],
                "no_exclusion": a["silent"]["k"],
                "influence_only": a["only_influence"]["k"],
                "only_history": a["single"]["k"],
                "score": a["units"],
                "issued": p.get("issued", 0),
                "brier_issued": p.get("disclosed_ab", {}).get("brier"),
            }
        )
    for r in rows:
        base = {
            k: r[k] for k in ("id", "block", "family", "stratum", "support", "label")
        }
        key = r["id"]
        cases.append(base | report["supplement"]["information"][key] | r["decisions"])
        for arm in cfg["methods"]:
            m = r["submission"][arm]
            probs = m["prob"] or [None] * 3
            votes.append(
                base
                | {
                    "method": arm,
                    "depth": r["decisions"][arm],
                    "keep": "".join(m["keep"]),
                    "reason": m["reason"],
                    "p_N": probs[0],
                    "p_C": probs[1],
                    "p_H": probs[2],
                }
            )
    return {"decisions.csv": votes, "systems.csv": cases, "methods.csv": outcomes}


def run(folder: Path, root: Path, out: Path):
    data = audit.load(root, folder)
    result = storage.read(root / "analysis" / "summary.json", SUMMARY)
    cfg = task.settings()
    audit.reconcile(result, data.rows, data.scores)
    fresh = outcomes.compare(data.rows, cfg)
    audit.check(
        all(result[k] == v for k, v in fresh.items()), "Summary disagrees with raw data"
    )
    cases = exhibits.all_cases(data)
    parts = {k: csv_bytes(v) for k, v in tables(data.rows, result, cfg).items()}
    parts["REPORT.html"] = dashboard(result, cases)
    return {k: records.save(out / k, body) for k, body in parts.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "root", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
