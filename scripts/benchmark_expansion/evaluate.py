"""Check submissions, then score forecast error and consequences with their coverage.

A method can check its own file with public information only:

    python -m scripts.benchmark_expansion.evaluate check --packet PACKET_FOLDER \
        --request REQUEST.json --submission SUBMISSION.json

The custodian seals what was handed in, and then scores all registered methods at once:

    python -m scripts.benchmark_expansion.evaluate receive --study STUDY \
        --design-sha256 PUBLISHED_DIGEST
    python -m scripts.benchmark_expansion.evaluate score --study STUDY --output OUT \
        --design-sha256 PUBLISHED_DIGEST --published "WHERE AND WHEN"

:mod:`study` describes the folder and refuses it as a whole if any custodian file is
faulty. Every method on the registered roster is scored. One without a file for a packet
has missed all its events, and one whose folder is gone has missed everything; neither
leaves the tables. A folder that was not registered stops the scoring. A study holds one
packet per system, since the mean gives systems equal weight; other conditions, such as
a noise level, are studies of their own.

A formal score needs the digest that was published before the forecasts, the place and
date of that publication, sealed hand-ins, and a clean checkout of the commit that built
the study. The program can compare digests. It cannot check a date, so it records the
publication as the custodian's own statement. ``--development`` scores without these;
the result then says that it is not formal.

The mean error covers the forecast events. Coverage is reported for all requests and
apart for forecast events, challenges and mandatory controls, with a separate error for
each of the three. Claims read a response from the run's own level, so an error of that
level shows only there and in the column ``largest_level_error_sd``. A claim needs both
of its runs: one missing control fails every claim that uses it and leaves the error of
the other events as it is.

``valid_beyond_range`` counts valid events that exceed the largest possible value of an
output, for example a fraction above one. The public task cannot state that bound, so
the count stands beside the score and changes nothing.

The same command on the same files repeats its results exactly. An output folder with
other results is refused and never overwritten.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections.abc import Iterable, Mapping
from math import isfinite
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.benchmarks.expansion import accuracy, release, scoring
from autoformalism.benchmarks.expansion.answer_key import KeyFault
from autoformalism.benchmarks.expansion.submission import (
    Contract,
    Submission,
    check,
    check_file,
)
from autoformalism.fitting.public_fitting import content_sha256
from scripts.benchmark_expansion import provenance, study
from scripts.benchmark_expansion.study import Case, load, publish

KINDS = {  # kind of a consequence component: (withheld, response against yardstick)
    "withheld feature": (True, False),
    "withheld response": (True, True),
    "stated feature": (False, False),
    "stated response": (False, True),
}
EVERY = "all systems"
RECEIVED = "received.json"  # digests of all hand-ins, sealed before any score
Verdicts = Mapping[str, Submission]  # by packet


def contract(packet: Path, request: dict) -> Contract:
    """What a submission for this packet must contain, from public files only."""
    if request["packet"] != packet.name:
        raise ValueError("the request belongs to another packet")
    return Contract.from_request(request, release.read_learner(packet).task)


def judge(packet: Path, request: dict, path: Path) -> Submission:
    """The verdict on one file; without a file every event is missing."""
    needed = contract(packet, request)
    return check_file(needed, path, packet.name) if path.exists() else check(needed, {})


# --------------------------------------------------------------------- one study
def _digest(path: Path) -> str | None:
    """Digest of a hand-in, or None if it is no file that can be read."""
    try:
        return release.file_sha256(path) if path.is_file() else None
    except OSError:
        return None


def hand_ins(root: Path) -> tuple[list[str], list[str]]:
    """The registered methods, and names in the folder that belong to none of them."""
    methods = study.protocol(root)["methods"]
    found = {p.name: p for p in (root / "submissions").glob("[!.]*")}
    for name in sorted(set(found) - set(methods)):
        if found[name].is_dir():
            raise KeyFault(f"submissions/ holds {name!r}, which was not registered")
    return methods, sorted(set(found) - set(methods))


def read_submissions(root: Path, cases: Iterable[Case]) -> tuple[dict, dict]:
    """Verdicts of every registered method on every packet, and what it handed in.

    A file counts under its exact name, also on a disk that ignores upper case. A
    method without a folder is listed with every event missing.
    """
    folder, cases = root / "submissions", list(cases)
    present = {p.name for p in folder.glob("[!.]*")}
    verdicts, files = {}, {}
    for method in hand_ins(root)[0]:
        verdicts[method], digests = {}, {}
        arrived = method in present and (folder / method).is_dir()
        found = {p.name for p in (folder / method).glob("[!.]*")} if arrived else set()
        for case in cases:
            path, needed = folder / method / f"{case.packet}.json", case.key.contract
            there = path.name in found
            verdicts[method][case.packet] = (
                check_file(needed, path, case.packet) if there else check(needed, {})
            )
            digests[case.packet] = _digest(path) if there else None
        extra = sorted(found - {f"{c.packet}.json" for c in cases})
        files[method] = {"folder": arrived, "sha256": digests, "unrecognized": extra}
    if not any(d for f in files.values() for d in f["sha256"].values()):
        raise ValueError("the study holds no submission")
    return verdicts, files


def receive(root: Path, expected: str | None = None) -> str:
    """Seal the digest of every hand-in before any score exists. Returns one digest.

    A later exchange of a file is then found, and a score cannot come before the last
    forecast. A repeat is possible as long as nothing has changed.
    """
    cases, design = load(root, expected)
    _, files = read_submissions(root, cases)
    handed = {method: f["sha256"] for method, f in files.items()}
    sealed = {"design_sha256": design, "files": handed}
    publish(root / RECEIVED, json.dumps(sealed, indent=1) + "\n")
    return content_sha256(sealed)


def _received(root: Path, design: str, files: Mapping[str, dict]) -> str | None:
    """Digest of the sealed hand-ins, or None if nothing was sealed."""
    path = root / RECEIVED
    if not path.exists():
        return None
    try:
        sealed = study.read_json(path)
        before = {(m, k): d for m, v in sealed["files"].items() for k, d in v.items()}
        owner = sealed["design_sha256"]
    except study.FAULTS as error:
        raise KeyFault(f"{RECEIVED} is unreadable: {error}") from error
    now = {(m, k): d for m, f in files.items() for k, d in f["sha256"].items()}
    if owner != design or before.keys() != now.keys():
        raise KeyFault(f"{RECEIVED} belongs to another study")
    for (method, packet), digest in now.items():
        if before[method, packet] != digest:
            raise KeyFault(f"submissions/{method}/{packet}.json changed after receipt")
    return content_sha256(sealed)


def event_records(cases: Iterable[Case], verdicts: Verdicts) -> list[dict]:
    """Error records of one method for every requested event."""
    out = []
    for c in cases:
        out += accuracy.system_records(
            c.system, c.key, verdicts[c.packet], c.fitting, c.primary, c.upper_bounds
        )
    return out


def forecast_records(records: Iterable[Mapping]) -> list[Mapping]:
    """The events that enter the error of a method. Challenges and controls do not."""
    return [r for r in records if r["role"] == "forecast"]


def consequence_records(cases: Iterable[Case], verdicts: Verdicts) -> list[dict]:
    """Every component of every claim. A lost event or control fails its claims."""
    out = []
    for c in cases:
        channels = {k: k for k in c.key.contract.domains}
        named = verdicts[c.packet].renamed(c.key.names, channels)
        for q in c.questions:
            rows = scoring.score(q.claim, q.reference, named, q.yardstick, c.time_scale)
            out += [{"system": c.system} | r for r in rows]
    return out


def study_records(root: Path) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """Scored forecast events of every method, with the equation family of a system."""
    cases, _ = load(root)
    verdicts, _ = read_submissions(root, cases)
    records = {
        m: forecast_records(event_records(cases, v)) for m, v in verdicts.items()
    }
    return records, {c.system: c.family for c in cases}


# --------------------------------------------------------------------- the tables
def coverage_table(
    cases: Iterable[Case],
    verdicts: Mapping[str, Verdicts],
    records: Mapping[str, list[dict]],
) -> list[dict]:
    """Requested and valid events by role, for every system and for all of them.

    Each role has its own mean error, with equal weight per event and then per system.
    Only the one of the forecast events is a score. The others show what the claims do
    not, for example a challenge with the right shape at the wrong level.
    """
    rows, cases = [], list(cases)
    for method, found in verdicts.items():
        counts = {c.system: accuracy.coverage(c.key, found[c.packet]) for c in cases}
        total = {
            group: {k: sum(v[group][k] for v in counts.values()) for k in part}
            for group, part in counts[cases[0].system].items()
        }
        for system, groups in (*counts.items(), (EVERY, total)):
            for group, part in groups.items():
                row = {"method": method, "system": system, "events": group} | part
                chosen = [
                    r
                    for r in records[method]
                    if system in (r["system"], EVERY)
                    and r["role"] in accuracy.GROUPS[group]
                ]
                row["valid_beyond_range"] = sum(map(accuracy.beyond_range, chosen))
                error = {"nmse": None, "raw_nmse": None}
                if group != "all requests" and part["requested"]:
                    families = dict.fromkeys((r["system"] for r in chosen), "")
                    whole = accuracy.suite(chosen, families)["suite"]["all"]
                    error = {k: whole[k] for k in error}
                rows.append(row | error)
    return rows


def table(scores: Mapping[str, dict], coverage: Iterable[Mapping]) -> list[dict]:
    """One row per method and system, then the mean over systems. No row is dropped."""
    everything = {
        (r["method"], r["system"]): r for r in coverage if r["events"] == "all requests"
    }
    rows = []
    for method, found in scores.items():
        parts = [*found["systems"].items(), (EVERY, found["suite"])]
        for system, strata in parts:
            whole, asked = strata["all"], everything[method, system]
            row = {"method": method, "system": system}
            row |= {k: whole[k] for k in ("requested", "valid", "valid_beyond_range")}
            row["fallback"] = whole["fallback"]
            row |= {"all_requests": asked["requested"], "all_valid": asked["valid"]}
            row |= {"nmse": whole["nmse"], "raw_nmse": whole["raw_nmse"]}
            for name in ("start_inside", "start_outside", "command_outside"):
                part = strata[name]
                row[f"{name}_events"] = part["requested"]
                row[f"{name}_nmse"] = part["nmse"]
            rows.append(row)
    return rows


def _largest_level_error(rows: Iterable[Mapping]) -> float | None:
    """Largest error of the level from which a response was read, in training SDs."""
    found = [
        abs(r["forecast_level_error_sd"])
        for r in rows
        if r["forecast_level_error_sd"] is not None
    ]
    return max(found, default=None)


def consequence_table(records: Mapping[str, list[dict]]) -> list[dict]:
    """Outcomes by kind of component. Failures stay in the planned number."""
    rows = []
    for method, found in records.items():
        systems = dict.fromkeys(r["system"] for r in found)
        for system in (*systems, EVERY):
            for kind, (withheld, response) in KINDS.items():
                part = [
                    r
                    for r in found
                    if system in (r["system"], EVERY)
                    and r["withheld"] == withheld
                    and (r["component"] == scoring.RESPONSE) == response
                ]
                if part:
                    row = {"method": method, "system": system, "kind": kind}
                    level = {"largest_level_error_sd": _largest_level_error(part)}
                    rows.append(row | scoring.tally(part) | level)
    return rows


# ------------------------------------------------------------------------- output
def _plain(value):
    """Standard JSON has no infinity, so a number without a value is written as text.

    A forecast of huge numbers can overflow any reading. It fails, and must not stop the
    score of the other methods.
    """
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return str(value) if isinstance(value, float) and not isfinite(value) else value


def _csv(rows: list[dict]) -> str:
    stream = io.StringIO()
    if rows:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return stream.getvalue()


def _publish_all(files: Mapping[Path, str]) -> None:
    """Write several files, or none if one of them exists with another content."""
    for path, text in files.items():
        release.unpublished(path, text)
    for path, text in files.items():
        publish(path, text)


def scorer_identity() -> dict[str, str]:
    """Digests of the files that decide a study and its score, by path."""
    return provenance.files()


def informal(
    root: Path, expected: str | None, published: str, received: bool
) -> list[str]:
    """What a formal score still needs. Empty if nothing is missing."""
    built, now = study.protocol(root)["source"], provenance.record()
    missing = [
        (not expected, "the published digest of the design (--design-sha256)"),
        (not published.strip(), "where and when it was published (--published)"),
        (not received, "sealed hand-ins (evaluate receive)"),
        (bool(provenance.differences(built, now)), "the code that built the study"),
        (built["clean"] is not True, "a study that was built from a clean checkout"),
        (not now["clean"], "a clean checkout of the agreed commit"),
    ]
    return [what for lacking, what in missing if lacking]


def score(
    root: Path,
    output: Path,
    expected: str | None = None,
    published: str = "",
    development: bool = False,
) -> list[dict]:
    """Write every event, mean, paired comparison and consequence of a study.

    With ``development`` a study may come from other code. The differences are listed.
    """
    cases, digest = load(root, expected, same_code=not development)
    verdicts, files = read_submissions(root, cases)
    received, built = _received(root, digest, files), study.protocol(root)["source"]
    lacking = informal(root, expected, published, received is not None)
    families = {c.system: c.family for c in cases}
    records = {m: event_records(cases, v) for m, v in verdicts.items()}
    events = {m: forecast_records(r) for m, r in records.items()}
    claims = {m: consequence_records(cases, v) for m, v in verdicts.items()}
    scores = {m: accuracy.suite(r, families) for m, r in events.items()}
    coverage, names = coverage_table(cases, verdicts, records), list(events)
    outcomes = consequence_table(claims)
    result = {
        "study": {
            "formal": not lacking and not development,
            "missing_for_a_formal_score": lacking,
            "design_sha256": digest,
            "agrees_with_a_given_digest": expected is not None,
            "publication_as_stated_by_the_custodian": published.strip() or None,
            "received_sha256": received,
            "phase": cases[0].key.phase,
            "methods": list(verdicts),
            "submissions": files,
            "unrecognized_in_submissions": hand_ins(root)[1],
            "scored_by": provenance.record(),
            "changes_since_the_study_was_built": provenance.differences(built),
        },
        "coverage": coverage,
        "events": records,
        "scores": scores,
        "paired": {
            f"{a} against {b}": accuracy.paired(events[a], events[b])
            for i, a in enumerate(names)
            for b in names[i + 1 :]
        },
        "consequences": claims,
        "consequence_counts": outcomes,
    }
    rows = table(scores, coverage)
    text = json.dumps(_plain(result), indent=1, allow_nan=False)
    _publish_all(
        {
            output / "scores.json": text + "\n",
            output / "scores.csv": _csv(rows),
            output / "coverage.csv": _csv(coverage),
            output / "consequences.csv": _csv(outcomes),
        }
    )
    return rows


def _command(args: argparse.Namespace) -> list[dict]:
    """The two steps of the custodian. The second needs all formal conditions."""
    if args.command == "receive":
        digest = receive(args.study, args.design_sha256)
        print(f"publish this digest before any score: {digest}")
        return []
    load(args.study, args.design_sha256, same_code=not args.development)
    sealed = (args.study / RECEIVED).exists()
    lacking = informal(args.study, args.design_sha256, args.published, sealed)
    if lacking and not args.development:
        raise ValueError(
            f"a formal score needs {'; '.join(lacking)}. Use --development for a score "
            "that is not formal"
        )
    places = (args.study, args.output, args.design_sha256, args.published)
    return score(*places, args.development)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("check", help="check one submission file")
    one.add_argument("--packet", required=True, type=Path)
    one.add_argument("--request", required=True, type=Path)
    one.add_argument("--submission", required=True, type=Path)
    got = commands.add_parser("receive", help="seal all hand-ins before any score")
    many = commands.add_parser("score", help="score every method of a study")
    for command in (got, many):
        command.add_argument("--study", required=True, type=Path)
        command.add_argument("--design-sha256", help="published before the forecasts")
    many.add_argument("--output", required=True, type=Path)
    many.add_argument("--published", default="", help="where and when, in words")
    many.add_argument(
        "--development", action="store_true", help="score without the formal conditions"
    )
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
    try:
        rows = _command(args)
    except KeyFault as fault:
        raise SystemExit(f"nothing was scored, custodian-side fault: {fault}") from None
    except ValueError as error:
        raise SystemExit(f"nothing was scored: {error}") from None
    for row in rows:
        value = "withheld" if row["nmse"] is None else f"{row['nmse']:.4g}"
        print(
            f"{row['method']:20s} {row['system']:12s}"
            f"{row['valid']}/{row['requested']} forecast events and "
            f"{row['all_valid']}/{row['all_requests']} requests valid, NMSE {value}"
        )


if __name__ == "__main__":
    main()
