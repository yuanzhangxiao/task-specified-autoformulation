"""Check submissions, then score forecast error and consequences with their coverage.

A method can check its own file with public information only:

    python -m scripts.benchmark_expansion.evaluate check --packet PACKET_FOLDER \
        --request REQUEST.json --submission SUBMISSION.json

Whoever runs the study, called the custodian here, seals what was handed in and then
scores all registered methods at once:

    python -m scripts.benchmark_expansion.evaluate receive --study STUDY \
        --design-sha256 PUBLISHED_DIGEST
    python -m scripts.benchmark_expansion.evaluate score --study STUDY --output OUT \
        --design-sha256 PUBLISHED_DIGEST --received-sha256 PUBLISHED_RECEIPT \
        --published "WHERE, AND THE DATES"

:mod:`study` describes the folder and refuses it as a whole if any custodian file is
faulty. Every method on the registered roster is scored. One without a file for a packet
has missed all its events, and one whose folder is gone has missed everything; neither
leaves the tables. A folder that was not registered stops the scoring. A study holds one
packet per system, since the mean gives systems equal weight; other conditions, such as
a noise level, are studies of their own.

``receive`` reports what has arrived. It seals nothing as long as a file is missing,
lies in the wrong place or is refused as a whole, unless the custodian says with
``--final`` that nothing more will come. Nothing can be added afterwards.

``score`` needs both published digests, the place and date of their publication, a
receipt that is older than the first score, and the code that built the study. The
program compares digests. It cannot check a date, so it records the publication as the
custodian's own statement. Only the study of a final test can then be **formal**; a
development comparison or a rehearsal keeps its own name in the result.
``--development`` scores without these conditions, and the result says what was missing.

The mean error covers the forecast events. Coverage is reported for all requests and
apart for forecast events, challenges and mandatory controls, with a separate error for
each of the three. Claims read a response from the run's own level, so an error of that
level shows only there and in the column ``largest_level_error_sd``. A claim needs both
of its runs: one missing control fails every claim that uses it and leaves the error of
the other events as it is.

``valid_beyond_range`` counts valid events that exceed the largest possible value of an
output, for example a fraction above one. The public task cannot state that bound, so
the count stands beside the score and changes nothing. ``valid_but_constant`` counts
valid events in which no output ever leaves its start. For a method that should move
this can be a fallback that nobody marked. The count changes nothing either.

**Means and medians.** A mean is withheld if anything in it is missing. A median, a
lowest and a highest value count what is missing as infinite. This holds for events,
systems and repetitions.

**What decides.** ``decision.csv`` compares the pipeline with every external baseline by
the rule that was announced (see :mod:`decision`), and ``decision_by_system.csv`` shows
the errors behind it. A study without those methods has neither of the two tables.

``scores.json`` names private events. The other files do not: ``result.json`` says what
kind of result this is, which hand-ins could not be used, and holds the digests of the
study and of the tables, so that a table cannot be separated from its standing. The
digests of the tables are those of ``shasum -a 256``. Those of ``commitment.json``,
``design.json`` and ``received.json`` cover the content and not the spaces of a file.
``evaluate digest FILE`` prints them.

The same command on the same files repeats its results exactly. An output folder with
other results is refused and never overwritten.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
from collections.abc import Iterable, Mapping
from hashlib import sha256
from itertools import combinations
from math import comb, isfinite
from pathlib import Path
from statistics import fmean, median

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
from scripts.benchmark_expansion import decision, provenance, study
from scripts.benchmark_expansion.study import Case, load, publish

KINDS = {  # kind of a consequence component: (withheld, response against yardstick)
    "withheld feature": (True, False),
    "withheld response": (True, True),
    "stated feature": (False, False),
    "stated response": (False, True),
}
EVERY = "all systems"
RECEIVED = "received.json"  # digests of all hand-ins, sealed before any score
SCORED = "scored.json"  # the sealed hand-ins of the first score, if any were sealed
DECISION = "decision.csv"  # only if the study holds the methods of the rule
UNREADABLE = "there, but not a readable file"
CHECK = "python -m scripts.benchmark_expansion.evaluate digest FILE"
DATE = re.compile(r"\b20\d\d\b")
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
def _digest(path: Path) -> str:
    """Digest of a hand-in, or a word for one that cannot be read."""
    try:
        return release.file_sha256(path) if path.is_file() else UNREADABLE
    except OSError:
        return UNREADABLE


def hand_ins(root: Path) -> tuple[list[str], list[str]]:
    """The registered methods, and names in the folder that belong to none of them.

    A link could point to the folder of another method, so there may be none.
    """
    methods, folder = study.protocol(root)["methods"], root / "submissions"
    found = {p.name: p for p in folder.glob("[!.]*")}
    for path in (*found.values(), *folder.glob("[!.]*/[!.]*")):
        if path.is_symlink():
            raise KeyFault(f"{path.relative_to(root)} is a link and not a hand-in")
    for name in sorted(set(found) - set(methods)):
        if found[name].is_dir():
            raise KeyFault(f"submissions/ holds {name!r}, which was not registered")
    return methods, sorted(set(found) - set(methods))


def read_submissions(root: Path, cases: Iterable[Case]) -> tuple[dict, dict]:
    """Verdicts of every registered method on every packet, and what it handed in.

    A file counts under its exact name, also on a disk that ignores upper case. A
    method without a folder is listed with every event missing. An empty folder is the
    same as none, because some archives and Git lose it.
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
                check_file(needed, path, case.packet, method)
                if there
                else check(needed, {})
            )
            digests[case.packet] = _digest(path) if there else None
        extra = sorted(found - {f"{c.packet}.json" for c in cases})
        files[method] = {
            "folder": bool(found),
            "sha256": digests,
            "unrecognized": extra,
        }
    if not any(d for f in files.values() for d in f["sha256"].values()):
        raise ValueError("the study holds no submission")
    return verdicts, files


def arrivals(verdicts: Mapping, files: Mapping[str, dict]) -> list[str]:
    """One line per method: which files have arrived, and how much of them is usable."""
    out = []
    for method, f in files.items():
        came = sum(d is not None for d in f["sha256"].values())
        found = [v.coverage() for v in verdicts[method].values()]
        valid, asked = (sum(c[k] for c in found) for k in ("valid", "requested"))
        out.append(
            f"{method}: {came} of {len(found)} files, {valid} of {asked} events valid"
        )
    return out


def unsettled(root: Path, verdicts: Mapping, files: Mapping[str, dict]) -> list[str]:
    """What the custodian has to put right, or to accept, before the sealing.

    A file that is refused as a whole counts, because a broken download and a file under
    the wrong name look like that. So does a file without any event, and one that names
    no method, because nobody would notice if it lay in the wrong folder. A single event
    that fails does not count: that is a matter of the method.
    """
    folder = Path("submissions")
    out = [f"{folder / n} belongs to no method" for n in hand_ins(root)[1]]
    for method, f in files.items():
        if (root / folder / method).is_file():
            out.append(f"{folder / method} is a file and not a folder")
        out += [
            f"{folder / method / n} is no packet of this study"
            for n in f["unrecognized"]
        ]
        for packet, found in verdicts[method].items():
            place = folder / method / f"{packet}.json"
            if found.problems:
                out.append(f"{place}: {'; '.join(found.problems)}")
            elif f["sha256"][packet] and found.method is None:
                out.append(f"{place}: names no method, so nobody would see an exchange")
            elif f["sha256"][packet] and not any(
                e.status != "missing" for e in found.events.values()
            ):
                out.append(f"{place}: holds no event")
        if missing := [k for k, d in f["sha256"].items() if d is None]:
            out.append(f"{folder / method} has no file for {', '.join(missing)}")
    return out


def receive(root: Path, expected: str | None = None, final: bool = False) -> str:
    """Seal the digest of every hand-in before any score exists. Returns one digest.

    A later exchange of a file is then found, and a score cannot come before the last
    forecast. With ``final`` the custodian accepts everything that is still unsettled:
    what is missing or cannot be used counts as failed. A repeat is possible as long as
    nothing has changed.
    """
    cases, design = load(root, expected)
    scored = _first_score(root)
    if scored and scored["received_sha256"] is None:
        raise KeyFault("a score was computed before the hand-ins were sealed")
    verdicts, files = read_submissions(root, cases)
    found = [] if final else unsettled(root, verdicts, files)
    if found:
        raise ValueError(
            "the hand-ins are not settled yet. Put this right:\n- "
            + "\n- ".join(found)
            + "\nIf nothing more will come, repeat the command with --final. What is "
            "missing or cannot be used then counts as failed."
        )
    handed = {method: f["sha256"] for method, f in files.items()}
    sealed = {"design_sha256": design, "files": handed}
    digest = content_sha256(sealed)
    if scored and scored["received_sha256"] != digest:
        raise KeyFault("other hand-ins were scored before")
    publish(root / RECEIVED, json.dumps(sealed, indent=1) + "\n")
    return digest


def as_received(root: Path, design: str, files: Mapping[str, dict]) -> str | None:
    """Digest of the sealed hand-ins, or None if nothing was sealed."""
    path = root / RECEIVED
    if not path.exists():
        return None
    try:
        sealed = study.read_json(path)
        before = {(m, k): d for m, v in sealed["files"].items() for k, d in v.items()}
        owner, digest = sealed["design_sha256"], content_sha256(sealed)
    except study.FAULTS as error:
        raise KeyFault(f"{RECEIVED} is unreadable: {error!r:.200}") from error
    now = {(m, k): d for m, f in files.items() for k, d in f["sha256"].items()}
    if owner != design or before.keys() != now.keys():
        raise KeyFault(f"{RECEIVED} belongs to another study")
    for (method, packet), found in now.items():
        if before[method, packet] != found:
            raise KeyFault(f"submissions/{method}/{packet}.json changed after receipt")
    return digest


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
                row["valid_but_constant"] = sum(map(accuracy.never_moves, chosen))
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
            row |= {"median_event_nmse": whole.get("median_nmse")}
            row |= {"worst_event_nmse": whole["worst_nmse"]}
            row |= {"median_system_nmse": whole.get("nmse_median_system")}
            row |= {"mean_over_families_nmse": whole.get("nmse_by_family")}
            for name in ("start_inside", "start_outside", "command_outside"):
                part = strata[name]
                row[f"{name}_events"] = part["requested"]
                row[f"{name}_nmse"] = part["nmse"]
            rows.append(row)
    return rows


def repetition_table(scores: Mapping[str, dict]) -> list[dict]:
    """One row per method and system over the repetitions of the method.

    ``median_system_nmse`` is the median over the systems of their medians. No
    repetition is chosen, and none is left out.
    """

    def error(name: str, system: str) -> float | None:
        found = scores[name]
        part = found["suite"] if system == EVERY else found["systems"][system]
        return part["all"]["nmse"]

    rows = []
    for method, runs in study.repeated(scores).items():
        medians = []
        for system in (*scores[runs[0]]["systems"], EVERY):
            errors = [error(run, system) for run in runs]
            done = [e for e in errors if e is not None]
            row = {"method": method, "system": system, "repetitions": len(errors)}
            row |= {"complete": len(done), "nmse": None}
            if len(done) == len(errors):
                row["nmse"] = fmean(done)
            for name, kind in (("median", median), ("lowest", min), ("highest", max)):
                row[f"{name}_nmse"] = accuracy.ranked(kind, errors)
            row["median_system_nmse"] = median(medians) if system == EVERY else None
            medians.append(row["median_nmse"])
            rows.append(row)
    return rows


def over_repetitions(records: Mapping[str, list[dict]]) -> dict[str, list[dict]]:
    """The outcomes of all repetitions of a method together, by its name.

    Every repetition was asked for the same components, so the shares of the table are
    then the means over the repetitions.
    """
    return {
        method: [r for run in runs for r in records[run]]
        for method, runs in study.repeated(records).items()
    }


def sign_test(wins: int, losses: int) -> float:
    """How often two equally good methods would split so unevenly, two-sided."""
    size, fewer = wins + losses, min(wins, losses)
    return min(1.0, sum(comb(size, i) for i in range(fewer + 1)) / 2 ** (size - 1))


def paired_table(
    paired: Mapping[tuple[str, str], Mapping], repetitions: Iterable[Mapping]
) -> list[dict]:
    """Two methods event by event and system by system, without event names.

    The first part covers the events that both forecast validly, after averaging the
    repetitions, and can leave out whole systems. The second compares the medians over
    the repetitions on every system, so a method that failed there loses.
    """
    medians: dict[str, list[float]] = {}
    for r in repetitions:
        if r["system"] != EVERY:
            medians.setdefault(r["method"], []).append(r["median_nmse"])
    rows = []
    for (first, second), found in paired.items():
        whole = found["strata"]["all"]
        row = {"first": first, "second": second, "requested": found["requested"]}
        row |= {k: whole[k] for k in ("pairs", "first_better", "ties")}
        row["systems_with_pairs"] = whole["systems"]
        names = ("first_mean_by_system", "second_mean_by_system")
        row |= {f"{k}_nmse": whole[k] for k in names}
        both = zip(medians[first], medians[second], strict=True)
        gains = [accuracy.advantage(a, b) for a, b in both]
        wins, losses = sum(g > 0 for g in gains), sum(g < 0 for g in gains)
        row |= {"systems": len(gains), "first_better_systems": wins}
        row |= {"second_better_systems": losses, "sign_test_p": sign_test(wins, losses)}
        for name, values in (("first", medians[first]), ("second", medians[second])):
            row[f"{name}_median_system_nmse"] = median(values)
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


def _first_score(root: Path) -> dict | None:
    """Which sealed hand-ins the first score of this study had. None: no score yet."""
    path = root / SCORED
    if not path.exists():
        return None
    try:
        return {"received_sha256": study.read_json(path)["received_sha256"]}
    except study.FAULTS as error:
        raise KeyFault(f"{SCORED} is unreadable: {error!r:.200}") from error


def missing_conditions(
    root: Path,
    expected: str | None,
    receipt: str | None,
    published: str,
    development: bool = False,
    same_computer: bool = True,
) -> list[str]:
    """What this score lacks. Empty if every step was kept."""
    built, now = study.protocol(root)["source"], provenance.record()
    scored = _first_score(root)
    first = None if scored is None else scored["received_sha256"]
    late = scored is not None and (first is None or receipt not in (None, first))
    found = [
        (not expected, "the published digest of the design (--design-sha256)"),
        (not (root / RECEIVED).exists(), "sealed hand-ins (evaluate receive)"),
        (not receipt, "the published digest of the hand-ins (--received-sha256)"),
        (late, "a receipt that is older than the first score, with the same files"),
        (
            not DATE.search(published),
            "the place and date of the publications (--published, with the year)",
        ),
        (
            bool(provenance.differences(built, now, same_computer)),
            "the code that built the study",
        ),
        (built["clean"] is not True, "a study that was built from a clean checkout"),
        (
            not now["clean"],
            f"a clean checkout of the agreed commit ({provenance.unfit(now)})",
        ),
        (development, "a score without --development"),
    ]
    return [what for lacking, what in found if lacking]


def score(
    root: Path,
    output: Path,
    expected: str | None = None,
    published: str = "",
    receipt: str | None = None,
    development: bool = False,
    same_computer: bool = True,
) -> list[dict]:
    """Write every event, mean, paired comparison and consequence of a study.

    With ``development`` a study may come from other code. The differences are listed.
    Somebody who repeats a score may do so on another computer (``same_computer``).
    """
    cases, digest = load(root, expected, not development, same_computer)
    verdicts, files = read_submissions(root, cases)
    received, protocol = as_received(root, digest, files), study.protocol(root)
    if receipt is not None and receipt != received:
        raise KeyFault("the sealed hand-ins differ from their published digest")
    if not (root / SCORED).exists():
        publish(root / SCORED, json.dumps({"received_sha256": received}) + "\n")
    words = (root, expected, receipt, published, development, same_computer)
    lacking = missing_conditions(*words)
    families = {c.system: c.family for c in cases}
    records = {m: event_records(cases, v) for m, v in verdicts.items()}
    events = {m: forecast_records(r) for m, r in records.items()}
    claims = {m: consequence_records(cases, v) for m, v in verdicts.items()}
    scores = {m: accuracy.suite(r, families) for m, r in events.items()}
    coverage, names = coverage_table(cases, verdicts, records), list(events)
    outcomes = consequence_table(claims)
    methods = {
        m: accuracy.averaged([events[run] for run in runs])
        for m, runs in study.repeated(names).items()
    }
    paired = {
        (a, b): accuracy.paired(methods[a], methods[b])
        for a, b in combinations(methods, 2)
    }
    repetitions = repetition_table(scores)
    decided, by_system = decision.tables(repetitions, families)
    changed = provenance.differences(protocol["source"], None, same_computer)
    standing = {
        "purpose": protocol["purpose"],
        "formal": protocol["purpose"] == study.FINAL and not lacking,
        "missing_conditions": lacking,
        "drawn_from": protocol["drawn_from"],
        "announcement_sha256": protocol["announcement_sha256"],
        "commitment_sha256": protocol["commitment_sha256"],
        "correction_after_the_announcement": protocol["correction"],
        "design_sha256": digest,
        "received_sha256": received,
        "check_these_digests_with": CHECK,
        "publication_as_stated_by_the_custodian": published.strip() or None,
        "phase": cases[0].key.phase,
        "methods": names,
        "unsettled_hand_ins": unsettled(root, verdicts, files),
        "built_by": protocol["source"],
        "changes_since_the_study_was_built": changed,
        "scored_by": provenance.identity() if changed else "the same code",
    }
    result = {
        "study": standing
        | {"submissions": files, "unrecognized_in_submissions": hand_ins(root)[1]},
        "coverage": coverage,
        "events": records,
        "scores": scores,
        "repetitions": repetitions,
        "decision": {"rule": decision.rule(), "rows": decided, "systems": by_system},
        "paired": {f"{a} against {b}": found for (a, b), found in paired.items()},
        "consequences": claims,
        "consequence_counts": outcomes,
        "consequence_counts_over_repetitions": consequence_table(
            over_repetitions(claims)
        ),
    }
    rows = table(scores, coverage)
    tables = {
        "scores.csv": _csv(rows),
        "repetitions.csv": _csv(repetitions),
        "coverage.csv": _csv(coverage),
        "consequences.csv": _csv(outcomes),
        "consequences_over_repetitions.csv": _csv(
            result["consequence_counts_over_repetitions"]
        ),
        "paired.csv": _csv(paired_table(paired, repetitions)),
    }
    if decided:
        tables |= {DECISION: _csv(decided), "decision_by_system.csv": _csv(by_system)}
    digests = {k: sha256(v.encode()).hexdigest() for k, v in tables.items()}
    texts = tables | {
        "scores.json": json.dumps(_plain(result), indent=1, allow_nan=False) + "\n",
        "result.json": json.dumps(standing | {"tables_sha256": digests}, indent=1)
        + "\n",
    }
    if not output.exists():  # it will name private events
        output.mkdir(parents=True, mode=0o700)
    _publish_all({output / name: text for name, text in texts.items()})
    return rows


def _command(args: argparse.Namespace) -> None:
    """The two steps of the custodian. The second needs every condition."""
    given = {"--design-sha256": args.design_sha256}
    if args.command == "score":
        given["--received-sha256"] = args.received_sha256
    for option, digest in given.items():
        if digest is not None and not study.DIGEST.fullmatch(digest):
            raise ValueError(f"{option} needs the 64 characters that were published")
    if args.command == "receive":
        cases, _ = load(args.study, args.design_sha256)
        verdicts, files = read_submissions(args.study, cases)
        print("\n".join(arrivals(verdicts, files)))
        digest = receive(args.study, args.design_sha256, args.final)
        if left := unsettled(args.study, verdicts, files):
            print("accepted as it is:\n- " + "\n- ".join(left))
        print(f"sealed. Publish this digest before any score: {digest}")
        return
    load(args.study, args.design_sha256, same_code=not args.development)
    wanted = (args.design_sha256, args.received_sha256, args.published)
    lacking = missing_conditions(args.study, *wanted)
    if lacking and not args.development:
        raise ValueError(
            f"this score still needs {'; '.join(lacking)}. Use --development only for "
            "a score that does not count"
        )
    rows = score(
        args.study,
        args.output,
        args.design_sha256,
        args.published,
        args.received_sha256,
        args.development,
    )
    for row in rows:
        value = "withheld" if row["nmse"] is None else f"{row['nmse']:.4g}"
        print(
            f"{row['method']:20s} {row['system']:12s}"
            f"{row['valid']}/{row['requested']} forecast events and "
            f"{row['all_valid']}/{row['all_requests']} requests valid, NMSE {value}"
        )
    if (args.output / DECISION).exists():
        with (args.output / DECISION).open(newline="") as stream:
            print("\n".join(decision.sentences(csv.DictReader(stream))))
    result = json.loads((args.output / "result.json").read_text())
    kind = "formal result" if result["formal"] else "no formal result"
    print(f"{result['purpose']}: {kind}")


def _check(packet: Path, request: Path, path: Path) -> bool:
    """Tell a method what the custodian will find in its file."""
    found = judge(packet, read_seal(request), path)
    for name, event in found.events.items():
        print(name[:12], event.status, event.reason.encode("unicode_escape").decode())
    counts, handout = found.coverage(), packet.parent.parent / "study.json"
    print(f"{counts['valid']} of {counts['requested']} events are valid")
    known = json.loads(handout.read_text())["methods"] if handout.exists() else []
    if found.method is None:
        print('the file names no method; add the field "method"')
    elif known and found.method not in known:
        print(f"{found.method!r} is not registered; use one of {', '.join(known)}")
    named = found.method in known if known else found.method is not None
    return named and counts["valid"] == counts["requested"]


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
    got.add_argument(
        "--final", action="store_true", help="nothing more comes, seal what is there"
    )
    many.add_argument("--output", required=True, type=Path)
    many.add_argument("--received-sha256", help="published before the first score")
    many.add_argument("--published", default="", help="where, and the date")
    many.add_argument(
        "--development", action="store_true", help="a score that does not count"
    )
    three = commands.add_parser("digest", help="digest of a published JSON file")
    three.add_argument("file", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "check":
            raise SystemExit(not _check(args.packet, args.request, args.submission))
        if args.command == "digest":
            print(content_sha256(study.read_json(args.file)))
            return
        _command(args)
    except KeyFault as fault:
        raise SystemExit(f"nothing was done, custodian-side fault: {fault}") from None
    except (OSError, LookupError, ValueError) as error:
        raise SystemExit(f"nothing was done: {error}") from None


if __name__ == "__main__":
    main()
