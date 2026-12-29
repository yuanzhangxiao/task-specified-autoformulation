"""Repeat the final test from its published files, on any computer.

    python -m scripts.benchmark_expansion.repeat \
        --announcement docs/final_test_announcement.json \
        --models docs/final_models_pipeline.csv docs/final_models_baselines.csv \
        --commitment PUBLISHED/commitment.json --study PUBLISHED/study \
        --results PUBLISHED/results --folder "$HOME/repeat"

Whoever ran the final test could have made a mistake or cheated. This command takes
nothing for granted but the announcement and the code. It checks that the announcement
is older than the round (see :mod:`stamp`), compares the lists of models with it, asks
the relays for the value of the round, draws the events again, computes the true answers
and the claims again, scores the published hand-ins again, and compares every number
with the published one. It ends with ``the final test was repeated: the same result`` or
names what differs.

The same computer with the same versions gives the same digests. Another one gives other
last digits, so numbers count as the same if they agree to nine digits (see
:mod:`agreement`). The nine training packets are then read from the published study: the
code knows their digests.

**The forecasts themselves** are repeated with the programs and models that the
announcement names. They read ``PUBLISHED/study/packets`` and ``requests``, and write
``NEW/<method>/<packet>.json``. With ``--forecasts NEW`` they are compared with the
published hand-ins. An event may differ by 0.001 training SD, which is the accuracy that
every forecast has to have. Methods without a folder are counted and not compared.

One thing is left for a person: whether this announcement was public in time and is the
only one. The history of the repository shows it.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.expansion import beacon
from autoformalism.benchmarks.expansion.submission import Submission, check, check_file
from autoformalism.benchmarks.expansion.systems import SYSTEMS, System
from autoformalism.fitting.public_fitting import content_sha256
from scripts.benchmark_expansion import (
    agreement,
    announce,
    custodian,
    evaluate,
    lock_schedules,
    provenance,
    stamp,
    study,
)

ACCURACY = 1e-3  # training SD, as the plan asks of every forecast
SHOWN = 5  # so many differences are named, the others counted
DIGESTS = {"slot", "sha256", "commitment_sha256", "source"}  # to the last digit
CIRCUMSTANCES = {  # of a score, which are other ones for a repeat
    "formal",
    "missing_conditions",
    "publication_as_stated_by_the_custodian",
    "changes_since_the_study_was_built",
    "scored_by",
    "tables_sha256",
}
Step = tuple[str, list[str]]  # what was found to be the same, and what was not


def _say(line: str) -> None:
    print(line, flush=True)  # the steps take minutes


def in_time(announced: Mapping, moment: datetime) -> Step:
    """Did the announcement exist before anybody could know the value of the round?"""
    drawn = beacon.time_of(announced["beacon"]["round"])
    said = (
        f"existed at {beacon.written(moment)}, the round is of {beacon.written(drawn)}"
    )
    return said, [] if moment < drawn else [said]


def models(announced: Mapping, lists: Iterable[Path]) -> Step:
    """Are the published lists the ones whose digests were announced?"""
    other = announce.other_models(announced, announce.read_models(lists))
    faults = [f"the list of {m} is not the announced one" for m in other]
    return f"{len(announced['methods'])} methods, as announced", faults


def code(announced: Mapping, public: Mapping) -> Step:
    """Is this checkout the announced code, with the published correction if any?"""
    known = public["correction"]
    found = provenance.changed_files(announced["source"])
    expected = known["changed_files"] if known else []
    faults = [
        f"{name} is not the file of the final test"
        for name in sorted({*found} ^ {*expected})
    ]
    said = f"corrected in {len(expected)} files" if known else "the announced one"
    return said, faults


def computer(announced: Mapping) -> Step:
    """Another computer is no fault. It only explains why digests differ."""
    found = provenance.environment_changes(announced["source"])
    return "; ".join(found) or "the announced versions and the same last digits", []


def draw(
    announced: Mapping,
    public: Mapping,
    value: Mapping,
    folder: Path,
    systems: Mapping[str, System],
) -> Step:
    """Do the published schedules follow from the announced round?"""
    drawn = lock_schedules.drawing(announced, value)
    ours = lock_schedules.lock(
        folder / "draw",
        folder / "commitment.json",
        systems,
        drawn,
        public["correction"],
    )
    faults = [
        f"the published {field} is another one"
        for field in ("protocol", "purpose", "drawn_from", "schedule_sha256")
        if public[field] != ours[field]
    ]
    return f"round {value['round']}, {len(systems)} schedules", faults


def truth(
    announced: Mapping,
    published: Path,
    folder: Path,
    systems: Mapping[str, System],
) -> Step:
    """Are requests, true answers and claims those that the code computes?"""
    root = folder / "study"
    places = folder / "draw", folder / "commitment.json", root, folder / "handout"
    custodian.build(*places, announced, systems, published / "packets")
    names = ["design.json", "protocol.json"]
    for packet in study.read_json(root / "design.json"):
        names += [f"{kind}/{packet}.json" for kind in study.SEALED]
    largest, faults = 0.0, []
    for name in names:
        ours, theirs = (study.read_json(place / name) for place in (root, published))
        gap, found = agreement.compare(ours, theirs, DIGESTS, name)
        largest, faults = max(largest, gap), faults + found
    return f"largest difference {largest:.1g} of a curve", faults


def hand_ins(published: Path, cases: list, design: str) -> Step:
    """Are the hand-ins still the ones that were sealed before the first score?"""
    _, files = evaluate.read_submissions(published, cases)
    sealed = evaluate.as_received(published, design, files)
    count = sum(d is not None for f in files.values() for d in f["sha256"].values())
    return f"{count} files, as sealed", [] if sealed else ["nothing was sealed"]


def standing(announced: Mapping, public: Mapping, results: Path) -> Step:
    """Does the published result belong to these files, and is it formal?"""
    found = study.read_json(results / "result.json")
    digests = {
        "announcement_sha256": content_sha256(dict(announced)),
        "commitment_sha256": content_sha256(dict(public)),
    }
    faults = [f"its {k} is another one" for k, v in digests.items() if found[k] != v]
    if not found["formal"]:
        faults.append(f"it is not formal: {'; '.join(found['missing_conditions'])}")
    for name, digest in found["tables_sha256"].items():
        if sha256((results / name).read_bytes()).hexdigest() != digest:
            faults.append(f"{name} was changed after the score")
    return "formal, and every digest belongs to its file", faults


def _table(path: Path) -> list[dict]:
    """The rows of a table, with numbers where there are some."""

    def cell(text: str) -> object:
        try:
            return float(text)
        except ValueError:
            return text

    with path.open(newline="") as stream:
        return [{k: cell(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def tables(published: Path, results: Path, folder: Path) -> Step:
    """Does a new score of the published hand-ins give the published numbers?"""
    if not (published / evaluate.SCORED).exists():
        return "", ["the published study was never scored"]
    evaluate.score(published, folder / "results", development=True)
    ours, theirs = (
        {p.name: _table(p) for p in place.glob("*.csv")}
        | {"result.json": study.read_json(place / "result.json")}
        for place in (folder / "results", results)
    )
    largest, faults = agreement.compare(ours, theirs, CIRCUMSTANCES)
    return f"{len(ours) - 1} tables, largest difference {largest:.1g}", faults


def _verdict(case: study.Case, folder: Path, method: str) -> Submission:
    path = folder / method / f"{case.packet}.json"
    if not path.exists():
        return check(case.key.contract, {})
    return check_file(case.key.contract, path, case.packet, method)


def forecasts(published: Path, new: Path, cases: list) -> Step:
    """Do the announced programs and models give the published forecasts again?"""
    faults, largest, done = [], 0.0, 0
    methods = study.protocol(published)["methods"]
    for method in methods:
        if not (new / method).is_dir():
            continue
        done += 1
        for case in cases:
            ours = _verdict(case, new, method)
            theirs = _verdict(case, published / "submissions", method)
            for slot, answer in case.key.answers.items():
                a, b = ours.events[slot], theirs.events[slot]
                place = f"{method}, {case.system}, {answer.event}"
                if a.status != b.status:
                    faults.append(f"{place}: {a.status} and not {b.status}")
                elif a.targets.keys() == b.targets.keys():
                    gaps = [
                        float(np.abs(y - b.targets[k]).max()) / case.fitting.scales[k]
                        for k, y in a.targets.items()
                    ]
                    largest = max([largest, *gaps])
                    if gaps and max(gaps) > ACCURACY:
                        faults.append(f"{place}: other by {max(gaps):.2g} training SD")
    said = f"{done} of {len(methods)} methods, largest difference {largest:.1g} SD"
    return said, faults if done else ["there is no folder of an announced method"]


def repeat(
    announced: Mapping,
    lists: Iterable[Path],
    commitment: Path,
    published: Path,
    results: Path,
    folder: Path,
    value: Callable[[], Mapping],
    stamped: Callable[[], datetime] | None,
    new: Path | None = None,
    systems: Mapping[str, System] = SYSTEMS,
    say: Callable[[str], None] = _say,
) -> bool:
    """All steps, one line for each. True if nothing differs.

    ``value`` and ``stamped`` ask others for the value of the round and for the time at
    which the announcement existed. A step that cannot be done counts as a difference
    and does not stop the others.
    """
    public = lock_schedules.read_commitment(commitment)
    cases, design = study.load(published, same_code=False)
    fine = True

    def step(name: str, work: Callable[[], Step]) -> None:
        nonlocal fine
        try:
            said, faults = work()
        except (*study.FAULTS, RuntimeError) as error:
            said, faults = "", [str(error) or repr(error)]
        if faults:
            fine, more = False, len(faults) - SHOWN
            said = "; ".join(faults[:SHOWN]) + (f"; and {more} more" * (more > 0))
        say(f"{'DIFFERS ' if faults else 'the same'}  {name}: {said}")

    if stamped is not None:
        step("announcement", lambda: in_time(announced, stamped()))
    step("lists of models", lambda: models(announced, lists))
    step("code", lambda: code(announced, public))
    name, found = "this computer", computer(announced)[0]
    say(f"{'':8s}  {name}: {found}")
    step("draw", lambda: draw(announced, public, value(), folder, systems))
    step("true answers", lambda: truth(announced, published, folder, systems))
    step("hand-ins", lambda: hand_ins(published, cases, design))
    step("result", lambda: standing(announced, public, results))
    step("tables", lambda: tables(published, results, folder))
    if new is not None:
        step("forecasts", lambda: forecasts(published, new, cases))
    return fine


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", nargs="+", required=True, type=Path)
    for name in ("announcement", "commitment", "study", "results", "folder"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--forecasts", type=Path, help="made again, by method")
    parser.add_argument(
        "--value", type=Path, help="a file with the round, instead of asking the relays"
    )
    parser.add_argument(
        "--no-stamp", action="store_true", help="for a trial with a round of the past"
    )
    args = parser.parse_args()
    try:
        if why := provenance.unfit(provenance.record()):
            raise ValueError(why)
        if args.folder.exists() and any(args.folder.iterdir()):
            raise ValueError(f"{args.folder} is not empty; use a new folder")
        announced = announce.read(args.announcement)
        fine = repeat(
            announced,
            args.models,
            args.commitment,
            args.study,
            args.results,
            args.folder,
            lambda: lock_schedules.announced_value(announced, args.value),
            None if args.no_stamp else lambda: stamp.existed(args.announcement),
            args.forecasts,
        )
    except (*study.FAULTS, RuntimeError) as error:
        raise SystemExit(f"nothing was repeated: {error}") from None
    if not fine:
        raise SystemExit("the final test was repeated: NOT the same result")
    late = ", but the stamp of the announcement was not checked" * args.no_stamp
    print(f"the final test was repeated: the same result{late}")


if __name__ == "__main__":
    main()
