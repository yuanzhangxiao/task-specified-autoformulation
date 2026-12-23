"""Offline report generator for the locked assessments. Only reads scored tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import storage, tabulate
from .brief import EVIDENCE


def view(record):
    result = {}
    for k, v in record.items():
        if k == "primary":
            result[k] = v
        elif k == "controls":
            result[k] = {
                name: {
                    "matrix": c["outcome"]["matrix"],
                    "pair": c["pair"],
                    "reward": c["outcome"]["utility"],
                }
                for name, c in v.items()
            }
        elif k == "diagnostics":
            result[k] = {
                tag: v[tag]
                for tag in ("raw", "disclosed", "disclosure", "warn", "either")
            }
    return result


def read(folder: Path):
    data = ids.read(folder / "summary.json", EVIDENCE)
    for name, h in data["exports"].items():
        if ids.sha(folder / name) != h:
            raise ValueError("Different export")
    return data, storage.read(
        folder / "examples.json", data["exports"]["examples.json"]
    )


def clause_rows(path: Path, seal: str, examples: dict) -> dict:
    """Use the exact pre-unblinding log odds, including underflowed masses."""
    rows = ids.read(path, seal)["rows"]
    if rows.keys() != examples.keys() or any(
        row["submission"] != examples[k]["submission"] for k, row in rows.items()
    ):
        raise ValueError("Clauses and plots refer to different cases")
    return {k: row["clauses"] for k, row in rows.items()}


def payload(report, examples, assessed: Path):
    return {
        "blind": view(report["blind"]["overall"]),
        "examples": examples,
        "clauses": clause_rows(
            assessed, report["receipts"]["blind"]["assessed"], examples
        ),
        "laws": {k: view(v) for k, v in report["exchange"]["noise"].items()},
        "strength": {
            k: view(v) for k, v in report["exchange"]["noise_stratum"].items()
        },
        "conditions": {
            k: {m: view(v) for m, v in z.items()}
            for k, z in report["simulation"].items()
        },
        "ceilings": report["arithmetic"]["ceilings"],
        "priors": {
            k: {
                m: {
                    j: v[m][j]
                    for j in ("excluded", "narrow", "singleton", "err_single", "size")
                }
                for m in ("unit", "mixture", "robust", "oracle")
            }
            for k, v in report["prior"].items()
        },
        "design": report["design"],
        "digest": EVIDENCE,
    }


def generate(folder: Path, out: Path):
    data = payload(*read(folder), folder.parent / "blind" / "assessed.json")
    text = Path(__file__).with_suffix(".html").read_text()
    if text.count("__EVIDENCE__") != 1:
        raise ValueError("Missing report slot")
    safe = json.dumps(
        data, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    out.parent.mkdir(parents=True, exist_ok=True)
    return tabulate.write_once(out, text.replace("__EVIDENCE__", safe).encode())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(generate(args.folder, args.out))


if __name__ == "__main__":
    main()
