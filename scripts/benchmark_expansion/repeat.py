"""Repeat the final test from its published files, on any Mac or Linux computer.

    python -m scripts.benchmark_expansion.repeat \
        --announcement docs/final_test_announcement.json \
        --models docs/final_models_pipeline.csv docs/final_models_baselines.csv \
        --commitment docs/final_test_commitment.json \
        --design-sha256 "$(cat docs/final_test_design.txt)" \
        --received-sha256 "$(cat docs/final_test_received.txt)" \
        --study PUBLISHED/study --results PUBLISHED/results --folder "$HOME/repeat"

Whoever ran the final test could have made a mistake or cheated. **Every published file
is therefore made again and compared as a whole.** What may differ is checked in another
way:

=====================  ===============================================================
announcement           made again from the lists of models. It is older than the round,
                       and the commit that it names holds the code that it describes
code                   this checkout is that commit, except for documents and for the
                       published correction, if there was one
draw                   the relays are asked for the value of the round. The schedules
                       are those that the code of the announced commit draws
true answers           requests, answers, claims, design and protocol are computed again
hand-ins               they are the sealed ones, and the seal is the one that was
                       published before the score
results                every table and every number is computed again from the hand-ins
=====================  ===============================================================

Numbers may differ in their last digits, because another computer gives other ones (see
:mod:`agreement`). A digest can then be another one, so it is not compared with ours but
with the published file that it names. The nine training packets are read from the
published study: the code knows their digests.

The command ends with ``the final test was repeated: the same result`` or names what
differs. Below that it says what nobody has checked yet:

* **The forecasts.** With ``--forecasts NEW`` it compares them with new ones, which
  somebody made with the announced programs and models from ``PUBLISHED/study/packets``
  and ``requests``, as ``NEW/<method>/<packet>.json``. An event may differ by 0.001
  training SD, the accuracy that every forecast has to have. Only this finds a hand-in
  that was altered before it was sealed.
* **A correction of the code.** Its reason and its files are named. Whether it is a fair
  one, only a person can say.
* **The history.** The announcement and both digests have to be older in the public
  repository than what they fix, and there must be no second announcement.
"""

from __future__ import annotations

import argparse
import csv
import io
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
FILES = {
    *("packets", "submissions", *study.SEALED, "design.json", "protocol.json"),
    *(evaluate.RECEIVED, evaluate.SCORED),
}
Step = tuple[str, list[str]]  # what was found to be the same, and what was not


def _others(folder: Path, known: Iterable[str]) -> list[str]:
    """Files that nobody would look at, and files that are missing."""
    found = {p.name for p in folder.glob("[!.]*")}
    return [f"{folder.name}/{n} is unknown or missing" for n in found ^ set(known)]


def _first(places: list[str]) -> list[str]:
    """The first difference of a file, and how many there are."""
    more = f" and {len(places) - 1} more" if len(places) > 1 else ""
    return [f"{p}{more}" for p in places[:1]]


# ------------------------------------------------------------- before and at the draw
def in_time(announced: Mapping, moment: datetime) -> Step:
    """Did the announcement exist before anybody could know the value of the round?"""
    drawn = beacon.time_of(announced["beacon"]["round"])
    said = (
        f"existed at {beacon.written(moment)}, the round is of {beacon.written(drawn)}"
    )
    return said, [] if moment < drawn else [said]


def lists(announced: Mapping, paths: Iterable[Path]) -> Step:
    """Do the published lists of models give this announcement?"""
    again = announce.made_again(announced, paths)
    _, places = agreement.compare(again, dict(announced), {"source"})
    faults = [f"{p} is not what the lists give" for p in places]
    return f"{len(announced['methods'])} methods, as announced", faults


def code(announced: Mapping, public: Mapping) -> Step:
    """Is this checkout the announced code, with the published correction if any?"""
    source, correction = announced["source"], public["correction"]
    commit, question = (
        source["commit"],
        (
            "import json\nfrom scripts.benchmark_expansion import provenance\n"
            "print(json.dumps(provenance.files()))"
        ),
    )
    faults = []
    if (source["trees"], source["files"], source["clean"]) != (
        provenance.trees(commit),
        provenance.ask(commit, question),
        True,
    ):
        faults.append(f"the announcement does not describe the commit {commit}")
    found = provenance.changed_files(commit)
    expected = correction["changed_files"] if correction else []
    faults += [
        f"{name} is not the file of the final test"
        for name in sorted({*found} ^ {*expected})
    ]
    said = f"corrected in {len(expected)} files" if correction else "the announced one"
    return said, faults


def draw(
    announced: Mapping,
    public: Mapping,
    value: Mapping,
    folder: Path,
    systems: Mapping[str, System],
) -> Step:
    """Do the published schedules follow from the round and the announced code?"""
    drawn = lock_schedules.drawing(announced, value)
    places = folder / "draw", folder / "commitment.json"
    ours = lock_schedules.lock(*places, systems, drawn, public["correction"])
    known = lock_schedules.announced_digests(announced, drawn["key"])
    _, faults = agreement.compare(ours, public, {"environment"}, "commitment")
    if public["schedule_sha256"] != {k: known[k] for k in systems}:
        faults.append("the schedules are not those that the announced code draws")
    return f"round {value['round']}, {len(systems)} schedules", faults


# ------------------------------------------------------------------ the study
def _renamed(ours: Mapping, theirs: Mapping) -> None:
    """Give our events the slots of the published request, one after the other.

    A slot is the digest of a schedule to its last digit. The published ones were
    compared with their schedules when the study was loaded. After this, every answer
    has to have the slot of its own event.
    """
    batches = [side["requests"]["value"]["batch"] for side in (ours, theirs)]
    slots = {a["slot"]: b["slot"] for a, b in zip(*batches, strict=True)}
    for row in (*batches[0], *ours["answers"]["value"]["answers"]):
        row["slot"] = slots[row["slot"]]


def truth(
    announced: Mapping,
    public: Mapping,
    published: Path,
    folder: Path,
    systems: Mapping[str, System],
) -> Step:
    """Are requests, true answers and claims those that the code computes?"""
    root = folder / "study"
    places = folder / "draw", folder / "commitment.json", root, folder / "handout"
    custodian.build(*places, announced, systems, published / "packets")
    faults, largest = _others(published, FILES), 0.0
    skip = {"sha256", "commitment_sha256", "environment"}
    design, protocol = "design.json", "protocol.json"
    pairs = {
        name: [study.read_json(place / name) for place in (root, published)]
        for name in (design, protocol)
    }
    for packet in pairs[design][0]:
        ours, theirs = (
            {k: study.read_json(p / k / f"{packet}.json") for k in study.SEALED}
            for p in (root, published)
        )
        _renamed(ours, theirs)
        pairs[packet] = [ours, theirs]
    for name, (ours, theirs) in pairs.items():
        gap, found = agreement.compare(ours, theirs, skip, name, agreement.SMALL)
        largest, faults = max(largest, gap), faults + _first(found)
    if pairs[protocol][1]["value"]["commitment_sha256"] != content_sha256(dict(public)):
        faults.append("the study belongs to another commitment")
    return f"largest difference {largest:.1g} of a curve", faults


def hand_ins(published: Path, cases: list, design: str, receipt: str) -> Step:
    """Are the hand-ins the ones that were sealed, and published, before the score?"""
    _, files = evaluate.read_submissions(published, cases)
    faults = []
    if evaluate.as_received(published, design, files) != receipt:
        faults.append("the seal is not the one that was published before the score")
    first = study.read_json(published / evaluate.SCORED)
    if first != {"received_sha256": receipt}:
        faults.append("the first score had other hand-ins, or came before the seal")
    count = sum(d is not None for f in files.values() for d in f["sha256"].values())
    return f"{count} files, as sealed", faults


# ------------------------------------------------------------------ the result
def _cell(text: str) -> object:
    """A number as the scorer writes it, or a text. Python would also read ``1_0``."""
    for kind in (int, float):
        try:
            if repr(kind(text)) == text:
                return kind(text)
        except ValueError:
            continue
    return text


def _content(path: Path) -> object:
    """A result as it is compared: a JSON file, or all rows of a table with its head.

    A table has to be written as the scorer writes it. Otherwise another program could
    read other numbers in it than this one.
    """
    if path.suffix == ".json":
        return study.read_json(path)
    text, again = path.read_bytes().decode(), io.StringIO()
    rows = list(csv.reader(io.StringIO(text, newline="")))
    csv.writer(again, lineterminator="\n").writerows(rows)
    if again.getvalue() != text:
        raise ValueError(f"{path.name} is not written as the scorer writes a table")
    return [[_cell(t) for t in row] for row in rows]


def results_again(
    announced: Mapping,
    public: Mapping,
    published: Path,
    results: Path,
    folder: Path,
    design: str,
    receipt: str,
) -> Step:
    """Does a new score of the published hand-ins give every published number?"""
    said, new = study.read_json(results / "result.json"), folder / "results"
    if not (published / evaluate.SCORED).exists():
        raise ValueError("the published study was never scored")
    words = said["publication_as_stated_by_the_custodian"] or ""
    evaluate.score(published, new, design, words, receipt, same_computer=False)
    names = sorted(p.name for p in new.iterdir())
    largest, faults = 0.0, _others(results, names)
    if not said["formal"]:
        faults.append("the result is not formal")
    for name, value in (("announcement", announced), ("commitment", public)):
        if said[f"{name}_sha256"] != content_sha256(dict(value)):
            faults.append(f"the result belongs to another {name}")
    digests = {
        name: sha256((results / name).read_bytes()).hexdigest()
        for name in names
        if name.endswith(".csv")
    }
    if said["tables_sha256"] != digests:
        faults.append("result.json holds other digests than those of the tables")
    for name in names:
        ours, theirs = (_content(place / name) for place in (new, results))
        skip = {"tables_sha256"}
        gap, found = agreement.compare(ours, theirs, skip, name, agreement.SMALL)
        largest, faults = max(largest, gap), faults + _first(found)
    return f"{len(names)} files, largest difference {largest:.1g}", faults


# ------------------------------------------------------------------ the forecasts
def _verdict(case: study.Case, folder: Path, method: str) -> Submission:
    path = folder / method / f"{case.packet}.json"
    if not path.exists():
        return check(case.key.contract, {})
    return check_file(case.key.contract, path, case.packet, method)


def not_repeated(published: Path, new: Path | None) -> list[str]:
    """The methods for which nobody has made new forecasts."""
    methods = study.protocol(published)["methods"]
    return [m for m in methods if new is None or not (new / m).is_dir()]


def forecasts(published: Path, new: Path, cases: list) -> Step:
    """Do the announced programs and models give the published forecasts again?"""
    faults, largest, methods = [], 0.0, study.protocol(published)["methods"]
    done = sorted(set(methods) - set(not_repeated(published, new)))
    for method in done:
        for case in cases:
            ours = _verdict(case, new, method)
            theirs = _verdict(case, published / "submissions", method)
            for slot, answer in case.key.answers.items():
                a, b = ours.events[slot], theirs.events[slot]
                place = f"{method}, {case.system}, {answer.event}"
                if (a.status, a.fallback) != (b.status, b.fallback):
                    faults.append(f"{place}: {a.status} and not {b.status}")
                elif a.targets.keys() == b.targets.keys():
                    gaps = [
                        float(np.abs(y - b.targets[k]).max()) / case.fitting.scales[k]
                        for k, y in a.targets.items()
                    ]
                    largest = max([largest, *gaps])
                    if gaps and max(gaps) > ACCURACY:
                        faults.append(f"{place}: other by {max(gaps):.2g} training SD")
    said = f"{len(done)} of {len(methods)} methods, largest difference {largest:.1g} SD"
    return said, faults if done else ["there is no folder of an announced method"]


# ------------------------------------------------------------------ all steps
def _say(line: str) -> None:
    print(line, flush=True)  # the steps take minutes


def unchecked(announced: Mapping, public: Mapping, missing: list[str]) -> list[str]:
    """What a reader still has to know when everything was the same."""
    out = []
    if missing:
        out.append(f"the forecasts of {len(missing)} methods were not repeated")
    if known := public["correction"]:
        when = "after" if known["a_score_was_known"] else "before"
        out.append(
            f"the code was corrected {when} somebody knew a score: {known['reason']}. "
            f"Look at: git diff {announced['source']['commit']} -- . ':!docs'"
        )
    return out


def repeat(
    announced: Mapping,
    models: Iterable[Path],
    commitment: Path,
    published: Path,
    results: Path,
    folder: Path,
    digests: tuple[str, str],
    value: Callable[[], Mapping],
    stamped: Callable[[], datetime] | None,
    new: Path | None = None,
    systems: Mapping[str, System] = SYSTEMS,
    say: Callable[[str], None] = _say,
) -> bool:
    """All steps, one line for each. True if nothing differs.

    ``digests`` are those of the design and of the hand-ins, as they were published
    before the forecasts and before the score. ``value`` and ``stamped`` ask others for
    the value of the round and for the time at which the announcement existed. A step
    that cannot be done counts as a difference and does not stop the others.
    """
    public, (design, receipt) = lock_schedules.read_commitment(commitment), digests
    cases, _ = study.load(published, design, same_computer=False)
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
        step("time stamp", lambda: in_time(announced, stamped()))
    step("lists of models", lambda: lists(announced, models))
    step("code", lambda: code(announced, public))
    there = study.protocol(published)["source"]
    other = "; ".join(provenance.environment_changes(there))
    say(f"{'':8s}  this computer: {other or 'the same versions and last digits'}")
    step("draw", lambda: draw(announced, public, value(), folder, systems))
    step("true answers", lambda: truth(announced, public, published, folder, systems))
    step("hand-ins", lambda: hand_ins(published, cases, design, receipt))
    again = (announced, public, published, results, folder, design, receipt)
    step("results", lambda: results_again(*again))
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
    for name in ("design", "received"):
        parser.add_argument(f"--{name}-sha256", required=True, help="as published")
    parser.add_argument("--forecasts", type=Path, help="made again, by method")
    parser.add_argument(
        "--value", type=Path, help="a file with the round, instead of asking the relays"
    )
    parser.add_argument(
        "--no-stamp", action="store_true", help="for a trial with a round of the past"
    )
    args = parser.parse_args()
    folder = args.folder.expanduser()
    try:
        if why := provenance.unfit(provenance.record()):
            raise ValueError(why)
        if folder.exists() and any(folder.iterdir()):
            raise ValueError(f"{folder} is not empty; use a new folder")
        if lock_schedules.in_repository(folder):
            raise ValueError(f"{folder} lies inside a Git repository; use another one")
        announced = announce.read(args.announcement)
        fine = repeat(
            announced,
            args.models,
            args.commitment,
            args.study,
            args.results,
            folder,
            (args.design_sha256, args.received_sha256),
            lambda: lock_schedules.announced_value(announced, args.value),
            None if args.no_stamp else lambda: stamp.existed(args.announcement),
            args.forecasts,
        )
        public = lock_schedules.read_commitment(args.commitment)
        left = unchecked(announced, public, not_repeated(args.study, args.forecasts))
    except (*study.FAULTS, RuntimeError) as error:
        raise SystemExit(f"nothing was repeated: {error}") from None
    if not fine:
        raise SystemExit("the final test was repeated: NOT the same result")
    print("the final test was repeated: the same result")
    for what in ["the time stamp was not looked at"] * args.no_stamp + left:
        print(f"but {what}")


if __name__ == "__main__":
    main()
