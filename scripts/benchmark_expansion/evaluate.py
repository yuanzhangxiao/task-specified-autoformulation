"""Check submissions, then score forecast error with its coverage.

A method can check its own file with public information only:

    python -m scripts.benchmark_expansion.evaluate check --packet PACKET_FOLDER \
        --request REQUEST.json --submission SUBMISSION.json

The custodian scores all methods of a study folder at once:

    python -m scripts.benchmark_expansion.evaluate score --study STUDY --output OUT

A study holds ``packets/<id>/`` (the learner files), ``requests/<id>.json``,
``submissions/<method>/<id>.json`` and, on the custodian's side only,
``answers/<id>.json`` and ``design.json``. The last one gives the system, its equation
family, the shared outputs and the packet with the clean fitting events of every
packet. A method without a file for a packet has missed all its events. A study holds
one packet per system, since the mean gives systems equal weight; other conditions,
such as a noise level, are studies of their own.
"""

from __future__ import annotations

import argparse
import csv
import json
from math import isinf
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.benchmarks.expansion import accuracy, release
from autoformalism.benchmarks.expansion.submission import (
    Contract,
    Submission,
    check,
    check_file,
)

SCORED = "test_"  # private names of the events that enter the forecast error


def contract(packet: Path, request: dict) -> Contract:
    """What a submission for this packet must contain, from public files only."""
    if request["packet"] != packet.name:
        raise ValueError("the request belongs to another packet")
    return Contract.from_request(request, release.read_learner(packet).task)


def judge(packet: Path, request: dict, path: Path) -> Submission:
    """The verdict on one file; without a file every event is missing."""
    needed = contract(packet, request)
    return check_file(needed, path, packet.name) if path.exists() else check(needed, {})


def study_records(study: Path) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """Scored events of every method over all packets of a study."""
    design = json.loads((study / "design.json").read_text())
    if len({v["system"] for v in design.values()}) != len(design):
        raise ValueError("a study holds one packet per system")
    methods = sorted(p.name for p in (study / "submissions").iterdir() if p.is_dir())
    records: dict[str, list[dict]] = {m: [] for m in methods}
    for name, info in sorted(design.items()):
        packet = study / "packets" / name
        request = read_seal(study / "requests" / f"{name}.json")
        answers = read_seal(study / "answers" / f"{name}.json")["answers"]
        if not any(a["event"].startswith(SCORED) for a in answers):
            raise ValueError(f"{name}: no event to score")
        clean = release.read_learner(study / "packets" / info["clean_packet"])
        if clean.observation["percent"] != 0:
            raise ValueError(f"{name}: scales need the clean fitting events")
        fitting = accuracy.Fitting.from_rows(clean.train["rows"])
        for method in methods:
            path = study / "submissions" / method / f"{name}.json"
            rows = accuracy.system_records(
                info["system"],
                answers,
                request,
                judge(packet, request, path),
                fitting,
                info["primary"],
            )
            records[method] += [r for r in rows if r["event"].startswith(SCORED)]
    return records, {v["system"]: v["family"] for v in design.values()}


def table(scores: dict[str, dict]) -> list[dict]:
    """One row per method and system, then the mean over systems. No row is dropped."""
    rows = []
    for method, found in scores.items():
        parts = [*found["systems"].items(), ("all systems", found["suite"])]
        for system, strata in parts:
            whole = strata["all"]
            row = {"method": method, "system": system}
            row |= {k: whole[k] for k in ("requested", "valid", "fallback")}
            row |= {"nmse": whole["nmse"], "raw_nmse": whole["raw_nmse"]}
            for name in ("start_inside", "start_outside", "command_outside"):
                part = strata[name]
                row[f"{name}_events"] = part["requested"]
                row[f"{name}_nmse"] = part["nmse"]
            rows.append(row)
    return rows


def _plain(value):
    """Standard JSON has no infinity, so an unbounded error is written as text."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return str(value) if isinstance(value, float) and isinf(value) else value


def score(study: Path, output: Path) -> list[dict]:
    """Write every event, mean and paired comparison of a study."""
    records, families = study_records(study)
    scores = {m: accuracy.suite(r, families) for m, r in records.items()}
    names = list(records)
    result = {
        "events": records,
        "scores": scores,
        "paired": {
            f"{a} against {b}": accuracy.paired(records[a], records[b])
            for i, a in enumerate(names)
            for b in names[i + 1 :]
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_plain(result), indent=1, allow_nan=False)
    (output / "scores.json").write_text(text + "\n")
    rows = table(scores)
    with (output / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("check", help="check one submission file")
    one.add_argument("--packet", required=True, type=Path)
    one.add_argument("--request", required=True, type=Path)
    one.add_argument("--submission", required=True, type=Path)
    many = commands.add_parser("score", help="score every method of a study")
    many.add_argument("--study", required=True, type=Path)
    many.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "check":
        found = judge(args.packet, read_seal(args.request), args.submission)
        for name, event in found.events.items():
            print(
                name[:12], event.status, event.reason.encode("unicode_escape").decode()
            )
        counts = found.coverage()
        print(f"{counts['valid']} of {counts['requested']} events are valid")
        raise SystemExit(counts["valid"] != counts["requested"])
    for row in score(args.study, args.output):
        value = "withheld" if row["nmse"] is None else f"{row['nmse']:.4g}"
        where = f"{row['method']:20s} {row['system']:12s}"
        print(where, f"{row['valid']}/{row['requested']} valid, NMSE {value}")


if __name__ == "__main__":
    main()
