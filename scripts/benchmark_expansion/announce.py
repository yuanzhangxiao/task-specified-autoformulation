"""Announce the final test: all finished models, and the round that will draw it.

    python -m scripts.benchmark_expansion.announce --models FINAL_MODELS.csv \
        --no-model persistence --at 2027-01-06T20:00Z --announcement announcement.json

The file is published before the round comes out. From then on nothing can change: not
the list of methods, not a model, not a program that forecasts, not the code that draws
the schedules and scores the forecasts, not the rule that decides, and not the round.
Nobody knows the test at that time, because the value of the round does not exist yet.
The file also says when it was written. That is a statement. The public time stamp of
the file is the proof.

A list of models has one line for each packet of a method, with the columns ``packet``,
``sha256``, ``program`` and ``entry`` or ``method``. Other columns are ignored. Several
lists can be given. If a method found no model for a packet, its line has the digest of
the record that says so. ``program`` holds the full commit and the command that forecast
with the model, because everybody has to be able to run it again. Only holding the start
(``persistence``) needs no model. It is named with ``--no-model``, and its program
belongs to the announced code.

A part ``.s0``, ``.s1`` and so on of a name, as in ``pysr.s0.common``, means one of
several repetitions of a method (see :func:`study.repeated`).

Every method that the rule compares (see :mod:`decision`) has to be in the lists. So
none of them can be forgotten, and no baseline can drop out because it looks strong.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

from autoformalism.benchmarks.expansion import beacon
from autoformalism.benchmarks.expansion.release import publish
from autoformalism.fitting.public_fitting import content_sha256
from scripts.benchmark_expansion import decision, provenance, study

PROTOCOL = "expansion-announcement-1"
FIELDS = {"protocol", "purpose", "written", "methods", "decides", "beacon", "source"}
NOTICE = timedelta(hours=24)  # to publish the file and to get a public time stamp
COLUMNS = {"packet", "sha256", "program"}
METHOD = {"models_sha256", "program"}
OWN = "the announced code"  # the program of a method without a model
WITHOUT = ("persistence",)  # the methods that this code has and that need no model
COMMIT = re.compile(r"\b[0-9a-f]{40}\b")


def read_models(paths: Iterable[Path]) -> dict[str, dict]:
    """The model of every method for every packet, and the program that uses them."""
    found: dict[str, dict] = {}
    for path in paths:
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        columns = set(rows[0]) if rows else set()
        name = "entry" if "entry" in columns else "method"
        if not {name, *COLUMNS} <= columns:
            raise ValueError(f"{path} needs the columns {name}, {', '.join(COLUMNS)}")
        for row in rows:
            method, packet, digest = row[name], row["packet"], row["sha256"]
            program = (row["program"] or "").strip()
            if not study.DIGEST.fullmatch(digest or ""):
                raise ValueError(f"{path}: {method} has no digest for {packet}")
            known = found.setdefault(method, {"models": {}, "program": program})
            if packet in known["models"]:
                raise ValueError(f"{method} is listed twice for {packet}")
            if not program or program != known["program"]:
                raise ValueError(f"{path}: {method} needs one program for all packets")
            if not COMMIT.search(program):
                raise ValueError(
                    f"{path}: the program of {method} needs its full commit, 40 "
                    "characters, and the command that forecasts"
                )
            known["models"][packet] = digest
    return found


def _listed(known: Mapping) -> dict:
    """What the announcement says about a method with models."""
    digest = content_sha256(dict(known["models"]))
    return {"models_sha256": digest, "program": known["program"]}


def announcement(
    methods: Mapping[str, Mapping],
    without: Iterable[str],
    moment: datetime,
    now: datetime | None = None,
) -> dict:
    """What gets published before the round comes out."""
    needed, without = study.primary_packets().keys(), list(without)
    if odd := sorted(set(without) - set(WITHOUT)):
        raise ValueError(f"{odd[0]} needs a list of its models")
    for method, known in methods.items():
        if odd := sorted(known["models"].keys() ^ needed):
            raise ValueError(f"{method} needs one model for each packet: {odd[0]}")
    if lost := decision.missing([*methods, *without]):
        more = f", and {len(lost) - 1} more" if len(lost) > 1 else ""
        raise ValueError(f"no list holds {lost[0]}{more}, which the rule compares")
    bare = {"models_sha256": None, "program": OWN}
    listed = {
        n: _listed(methods[n]) if n in methods else dict(bare)
        for n in study.roster([*methods, *without])
    }
    number, now = beacon.first_round(moment), now or datetime.now(UTC)
    if beacon.time_of(number) < now + NOTICE:
        hours = NOTICE // timedelta(hours=1)
        raise ValueError(f"the round has to come out at least {hours} hours from now")
    return {
        "protocol": PROTOCOL,
        "purpose": study.FINAL,
        "written": beacon.written(now),
        "methods": listed,
        "decides": decision.rule(),
        "beacon": {
            "name": beacon.NAME,
            "chain": beacon.CHAIN,
            "public_key": beacon.PUBLIC_KEY,
            "round": number,
            "time": beacon.written(beacon.time_of(number)),
        },
        "source": provenance.record(),
    }


def made_again(found: Mapping, lists: Iterable[Path]) -> dict:
    """The announcement that the published lists give for the same time and round."""
    without = [n for n, m in found["methods"].items() if m["models_sha256"] is None]
    moment = beacon.time_of(found["beacon"]["round"])
    now = beacon.read_time(found["written"])
    return announcement(read_models(lists), without, moment, now)


def read(path: Path) -> dict:
    """An announcement that was published, checked against the rules above."""
    found = study.read_json(path)
    if not isinstance(found, dict) or found.keys() != FIELDS:
        raise ValueError(f"{path} is no announcement: it holds {sorted(FIELDS)}")
    if (found["protocol"], found["purpose"]) != (PROTOCOL, study.FINAL):
        raise ValueError(f"{path} announces something else")
    methods, drawn = found["methods"], found["beacon"]
    if not isinstance(methods, dict) or study.roster(methods) != list(methods):
        raise ValueError(f"{path} has no usable list of methods")
    for name, entry in methods.items():
        if not isinstance(entry, dict) or entry.keys() != METHOD:
            raise ValueError(f"{path}: {name} needs its models and its program")
        digest, program = entry["models_sha256"], entry["program"]
        if digest is None and program == OWN and name in WITHOUT:
            continue
        if not study.DIGEST.fullmatch(str(digest)):
            raise ValueError(f"{path}: {name} has no digest of its models")
        if not COMMIT.search(str(program)):
            raise ValueError(f"{path}: {name} names no program with its full commit")
    if found["decides"] != decision.rule():
        raise ValueError(f"{path}: this code has another rule than the announced one")
    known = {"name": beacon.NAME, "chain": beacon.CHAIN}
    known["public_key"] = beacon.PUBLIC_KEY
    if not isinstance(drawn, dict) or drawn.keys() != {*known, "round", "time"}:
        raise ValueError(f"{path} names no round of {beacon.NAME}")
    moment = beacon.time_of(drawn["round"])
    known["time"] = beacon.written(moment)
    if any(drawn[k] != v for k, v in known.items()):
        raise ValueError(f"{path}: the round does not belong to its time or chain")
    if moment < beacon.read_time(found["written"]) + NOTICE:
        raise ValueError(f"{path}: the round came out too soon after the announcement")
    source = found["source"]
    if not provenance.usable(source) or not COMMIT.fullmatch(str(source.get("commit"))):
        raise ValueError(f"{path} does not say which code belongs to it")
    return found


def _moment(text: str) -> datetime:
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        raise argparse.ArgumentTypeError("add the zone, as in 2027-01-06T20:00Z")
    return moment


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", nargs="+", required=True, type=Path)
    parser.add_argument("--no-model", nargs="+", default=[], metavar="METHOD")
    parser.add_argument("--at", required=True, type=_moment, help="time with its zone")
    parser.add_argument("--announcement", required=True, type=Path)
    args = parser.parse_args()
    try:
        if why := provenance.unfit(provenance.record()):
            raise ValueError(why)
        if args.announcement.exists():
            raise ValueError(f"{args.announcement} exists; an announcement is final")
        found = announcement(read_models(args.models), args.no_model, args.at)
        publish(args.announcement, json.dumps(found, indent=1) + "\n")
        read(args.announcement)
    except (OSError, ValueError) as error:
        raise SystemExit(f"nothing was announced: {error}") from None
    drawn = found["beacon"]
    print(f"{len(found['methods'])} methods, commit {found['source']['commit']}")
    print(f"the test will be drawn from round {drawn['round']} at {drawn['time']}")
    print(f"publish {args.announcement} and the lists of models now, and stamp it")


if __name__ == "__main__":
    main()
