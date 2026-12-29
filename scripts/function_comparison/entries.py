"""Prepare offline benchmark rosters without seeing any forecast requests or answers."""

from __future__ import annotations

import argparse
import csv
import io
import re
import time
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import forecast

from . import graph, plans, submission


def program(commit: str, entry: str) -> str:
    if not re.fullmatch("[0-9a-f]{40}", commit) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", entry
    ):
        raise ValueError("Expected a full forecast commit and a plain entry name")
    return (
        f'test "$(git rev-parse HEAD)" = {commit} && '
        "python -m scripts.function_comparison.submission "
        f'--roster "$ROSTER" --models "$MODELS" --handout "$HANDOUT" '
        f'--entry {entry} --output "$FORECASTS"'
    )


def csv_file(path: Path, rows: list[dict]) -> None:
    text = io.StringIO(newline="")
    writer = csv.DictWriter(
        text, fieldnames=["entry", "packet", "sha256", "program"], lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda row: (row["entry"], row["packet"])))
    if not path.exists():
        with path.open("x", encoding="utf-8") as f:
            f.write(text.getvalue())
    if path.is_symlink() or path.read_bytes() != text.getvalue().encode():
        raise ValueError("Conflicting roster")


def emit(
    output: Path,
    commit: str,
    entry: str,
    packet: Path,
    record: dict,
    *,
    eligible: bool = True,
):
    """Even if no model qualifies, publish a checkable failure."""
    text = program(commit, entry)
    if record["packet"] != packet.name:
        raise ValueError("Different public contract")
    data = submission.compact(record, eligible=eligible)
    pin = ids.content_hash(data)
    ids.write(output / "models" / (pin + ".json"), data)
    return {"entry": entry, "packet": packet.name, "sha256": pin, "program": text}


def _finalize(
    output: Path, name: str, commit: str, rows: list, ancestry: dict, source: str
):
    by_method = {}
    for row in rows:
        group = by_method.setdefault(row["entry"], set())
        if row["packet"] in group:
            raise ValueError("Duplicate packet")
        group.add(row["packet"])
    if not by_method or len({frozenset(x) for x in by_method.values()}) != 1:
        raise ValueError("Incomplete coverage")
    roster = output / (name + ".csv")
    csv_file(roster, rows)
    item = {
        "source": source,
        "code": ids.sha(Path(__file__)),
        "adapter": ids.sha(Path(submission.__file__)),
        "commit": commit,
        "roster": ids.sha(roster),
        "ancestry": ancestry,
    }
    tag = ids.write(output / (name + ".json"), item)[ids.DIGEST]
    return {
        "name": name,
        "rows": len(rows),
        "methods": len(by_method),
        "roster": item["roster"],
        "seal": tag,
    }


def history(root: Path, output: Path, commit: str) -> dict:
    lock = ids.read(root / "training/lock.json", plans.HISTORY)
    rows = []
    provenance = {}
    for method in ("algorithm", "hybrid"):
        entry = f"orion_{method}_static"
        refs = {}
        for packet, pin in sorted(lock["cases"][method].items()):
            src = root / "entry/inputs" / packet
            case = root / "training/cases" / method / packet
            _, record = forecast.model(src, case, pin)
            row = emit(output, commit, entry, src, record)
            refs[packet] = {"result": pin, "model": row["sha256"]}
            rows.append(row)
        provenance[entry] = refs
    return _finalize(output, "history", commit, rows, provenance, plans.HISTORY)


def current(root: Path, archive: Path, output: Path, commit: str, pin: str) -> dict:
    static = root / "static"
    study = p.load(static / "manifest.json", pin)
    enrolled = plans.register(archive, root)
    names = p.load(root / "transfers/initial/bundle.json", study["batch"])["roster"]
    if study["batch"] != enrolled["bundle"] or set(study["records"]) != set(names):
        raise ValueError("Incomplete comparison or changed method")
    rows = []
    provenance = {}
    for label, tag in sorted(study["records"].items()):
        here = static / label
        packet, service, rep = label.split("/")
        receipt = p.load(here / "done.json", tag)
        cost = receipt["cost"]
        if cost["interrupted"] or receipt["common"] != graph.common(cost):
            raise ValueError("Interrupted fit or different accounting")
        src = archive / "entry/inputs" / packet
        result = receipt["result"][p.SEAL]
        start = time.process_time_ns()
        _, record = forecast.model(src, here / "run", result)
        if (
            record["language"]["profile"] != graph._name(label)[1]
            or result != cost["result"]
        ):
            raise ValueError("Incorrect provider profile or model receipt")
        refs = {"done": tag, "result": result}
        for budget in ("published", "common"):
            name = f"orion_static.{service}.{rep}.{budget}"
            row = emit(
                output,
                commit,
                name,
                src,
                record,
                eligible=budget == "published" or receipt["common"],
            )
            rows.append(row)
            refs[budget] = row["sha256"]
        # Account for the packaging overhead separately. A near-boundary search
        # needs explicit review before a common-budget claim can be made.
        path = output / "overhead" / label / "cpu.json"
        if not path.exists():
            ids.write(path, {"cpu_ns": time.process_time_ns() - start, "parent": tag})
        timing = p.load(path)
        if timing["parent"] != tag:
            raise ValueError("Mismatched packaging ancestry")
        total = (
            cost["process_cpu_ns"] + cost["provider_client_cpu_ns"] + timing["cpu_ns"]
        )
        if receipt["common"] and total > graph.BUDGET * 10**9:
            raise ValueError("Packaging would change the common-budget classification")
        provenance[label] = refs | {
            "total_cpu_ns": total,
            "package_ns": timing["cpu_ns"],
        }
    return _finalize(output, "current", commit, rows, provenance, pin)


def main():
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("archive", type=Path)
    q.add_argument("output", type=Path)
    q.add_argument("commit")
    q.add_argument("--run", type=Path)
    q.add_argument("--pin")
    args = q.parse_args()
    if args.run and args.pin:
        value = current(args.run, args.archive, args.output, args.commit, args.pin)
    elif not args.run and not args.pin:
        value = history(args.archive, args.output, args.commit)
    else:
        q.error("Use both --run and --pin for the new experiment")
    print(p.encode(value).decode())


if __name__ == "__main__":
    main()
