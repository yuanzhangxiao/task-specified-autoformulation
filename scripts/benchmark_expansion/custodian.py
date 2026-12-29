"""The final test: build a study from the drawn schedules, and rehearse the workflow.

Nobody has to be trusted with a secret. Once every model is finished:

1. ``announce`` writes down all methods with the digests of their models, the code, and
   a future round of a public random beacon. The file is published before that round.
2. ``lock_schedules`` draws fresh schedules from the round and publishes their digests.
3. ``custodian build`` writes the study of the announced methods and a handout, and
   prints one digest to publish.
4. Every method gets the handout and nothing else. It returns one file per packet, which
   goes to ``STUDY/submissions/<method>/<packet>.json``.
5. ``evaluate receive`` reports and seals what was handed in and prints a digest to
   publish.
6. ``evaluate score`` scores both the forecast error and the consequences.

Everything after the first step follows from published files, so another person can do
it again (see :mod:`repeat`). In this module the custodian is whoever runs the commands.

    python -m scripts.benchmark_expansion.custodian build \
        --announcement announcement.json --private "$HOME/final-test/draw" \
        --commitment commitment.json --study "$HOME/final-test/study" \
        --handout "$HOME/final-test/handout"

``rehearse`` runs all steps on a throwaway schedule with invented submissions, and then
a second time to show that a repeat changes nothing. It opens no private schedule and
fits no method:

    python -m scripts.benchmark_expansion.custodian rehearse --folder NEW_FOLDER

``develop`` builds the same kind of study for the public validation events. It needs no
private schedule and gives a development result only:

    python -m scripts.benchmark_expansion.custodian develop \
        --study "$HOME/validation/study" --handout "$HOME/validation/handout" \
        --methods METHOD METHOD METHOD

A long list of methods can stand in a file, one name per line: ``--methods @FILE``.

A computer that gives other last digits cannot make the published training packets
again. With ``--packets FOLDER`` it reads them, if they hold the numbers that it finds.

Every step can be repeated after an interruption. Files that exist have to be identical,
and the code has to be the one that locked the schedules.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping
from itertools import permutations
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.benchmarks.expansion import (
    consequences,
    folds,
    grid,
    holdout,
    ranges,
    release,
    simple_controls,
)
from autoformalism.benchmarks.expansion.accuracy import Fitting
from autoformalism.benchmarks.expansion.candidates import rendering
from autoformalism.benchmarks.expansion.events import event_knots, training
from autoformalism.benchmarks.expansion.simulate import initial_state, integrate
from autoformalism.benchmarks.expansion.submission import FORMAT
from autoformalism.benchmarks.expansion.systems import SYSTEMS, System
from autoformalism.fitting.public_fitting import content_sha256
from scripts.benchmark_expansion import (
    agreement,
    announce,
    decision,
    evaluate,
    package,
    provenance,
    study,
)
from scripts.benchmark_expansion.lock_schedules import (
    drawing,
    in_repository,
    lock,
    read_commitment,
    statuses_file,
)

PHASE = "test"  # the only one with withheld consequences
PUBLIC = "validation"  # four public events per system
NEAR_ZERO = 1e-20  # NMSE of the truth against itself


# ----------------------------------------------------------------------------- build
def _claims(system: System, c: grid.Condition, train, held, rows, scales) -> list[dict]:
    """Every claim with the output of the simple control as its yardstick."""
    names, lookup = rendering(system, c.tier, c.naming), {e.event_id: e for e in rows}
    out = []
    for claim in consequences.claims(system):
        output = names[claim.output]
        reference = consequences.reference(system, claim, held, rows, scales[output])
        simple = simple_controls.forecast(
            system, claim, lookup[claim.event], train, training(system)
        )[claim.event]["targets"][claim.output]
        out.append(study.claim_record(claim, output, reference, simple, system.scale))
    return out


def _unchanged(claims: list[dict], locked: Mapping[str, str], law: str) -> bool:
    """Do all references have the status that was written when they were locked?"""
    found = {
        f"{law}/{c['claim']}/{k}": v
        for c in claims
        for k, v in c["reference_status"].items()
    }
    return found == {k: v for k, v in locked.items() if k.startswith(f"{law}/")}


def _registered(system: str) -> str:
    """Identity of the primary training packet that was published for a system."""
    return json.loads(folds.REGISTERED.read_text())["halves"][system]["packet"]


def _training_packet(c: grid.Condition, train, packets: Path | None) -> release.Packet:
    """The published training packet of a system, made here again.

    Its name is the digest of its numbers to the last digit, so another kind of computer
    makes one with another name. With ``packets``, a folder with the published ones, it
    then takes the published packet, if that holds the same numbers.
    """
    made, name = package.learner_packet(c, train, 0), _registered(c.system)
    if made.packet_id == name:
        return made
    if packets is None:
        library = provenance.environment()["matrix library"]
        raise ValueError(
            f"{c.system}: the training packet made here is not the published one. The "
            f"code is another one, or this computer ({library}) gives other last "
            "digits. In that case name a folder with the published packets (--packets)"
        )
    known = release.read_learner(packets / name)
    _, places = agreement.compare(
        vars(made), vars(known), {"fingerprint"}, floor=agreement.SMALL
    )
    if places:
        raise ValueError(f"{c.system}: the published packet has other numbers")
    return known


def _enter(
    c: grid.Condition,
    rows,
    phase: str,
    root: Path,
    handout: Path,
    salt: str = "",
    locked: Mapping | None = None,
    packets: Path | None = None,
):
    """Write one packet with its request, answers and claims, and its public copy.

    ``locked`` holds the statuses of the references of a private schedule. Without it
    the study has no claims.
    """
    system = SYSTEMS[c.system]
    train = integrate(system, c.law, training(system))
    held = integrate(system, c.law, rows)
    if not system.valid(held.states).all():
        raise RuntimeError(f"{system.key}: an event leaves the domain")
    public = _training_packet(c, train, packets)
    folder = release.write_learner(root / "packets", public)
    request, answers = package.future_requests(
        system, held, rows, phase, c.tier, c.naming, folder.name, salt
    )
    claims: list[dict] = []
    if locked is not None:
        scales = Fitting.from_rows(public.train["rows"]).scales
        claims = _claims(system, c, train, held, rows, scales)
        if not _unchanged(claims, locked, c.law):
            raise RuntimeError(f"{system.key}: a reference changed since it was locked")
    names = rendering(system, c.tier, c.naming)
    entry = study.enter(
        root,
        system=system.key,
        family=system.family,
        primary=[names[k] for k in system.hard],
        clean_packet=folder.name,
        roles=holdout.roles(rows, phase),
        request=request,
        answers=answers,
        claims=claims,
        time_scale=system.scale,
        upper_bounds=ranges.upper_bounds(system, c.tier, c.naming),
    )
    release.write_learner(handout / "packets", public)
    seal(handout / "requests" / f"{folder.name}.json", request)
    return folder.name, entry


def _apart(**places: Path) -> None:
    """Refuse folders of which one holds another: the handout would leak."""
    found = {name: path.expanduser().resolve() for name, path in places.items()}
    for a, b in permutations(found, 2):
        if found[a] == found[b] or found[a] in found[b].parents:
            raise ValueError(f"the {b} folder must not lie inside the {a} folder")


def _handout_faults(handout: Path, names: Iterable[str]) -> list[str]:
    """Files in the handout that do not belong there, or that are missing."""
    needed = {"study.json", "protocol.json", *(f"requests/{n}.json" for n in names)}
    needed |= {f"packets/{n}/{f}" for n in names for f in release.LEARNER_FILES}
    found = {
        p.relative_to(handout).as_posix()
        for p in handout.rglob("*")
        if not p.is_dir() and p.name != release.FINDER
    }
    return sorted(found ^ needed)


def _own_folder(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    root.chmod(0o700)


def _agrees(system: System, law: str, case: study.Case, rows) -> None:
    """Every event of the written files is the one that the schedule describes.

    The loader cannot know which private name belongs to which schedule. Here the
    schedule is at hand, so names, roles, inputs and starts are compared once more with
    the files as they are on the disk.
    """
    lookup = {e.event_id: e for e in rows}
    for a in case.key.answers.values():
        event = lookup[a.event]
        knots = event_knots(system, event)
        start = system.output_values(
            initial_state(system, law, event)[:, None], knots[:, :1]
        )
        same = all(
            a.schedule["inputs"][q.key] == knots[i].tolist()
            for i, q in enumerate(system.inputs)
        )
        same &= all(y[0] == start[k][0] for k, y in a.targets.items())
        if not same or a.role != holdout.ROLES[event.split]:
            raise RuntimeError(f"{system.key}: {a.event} is not the event of that name")


def _publish(
    root: Path,
    handout: Path,
    design: dict,
    schedules: Mapping,
    methods: Iterable[str],
    purpose: str,
    origin: Mapping | None = None,
) -> str:
    """Register the study, read it back as the scorer will, and finish the handout."""
    digest = study.register(root, design, methods, purpose, origin)
    for case in study.load(root, digest)[0]:
        _agrees(SYSTEMS[case.system], "canonical", case, schedules[case.system])
    methods = study.protocol(root)["methods"]
    public = {"design_sha256": digest, "packets": sorted(design), "methods": methods}
    release.publish(handout / "study.json", json.dumps(public, indent=1) + "\n")
    seal(handout / "protocol.json", study.protocol(root))
    if faults := _handout_faults(handout, design):
        raise ValueError(f"the handout holds something else as well: {faults[0]}")
    return digest


def _drawn_schedules(
    private: Path, public: Mapping, systems: Mapping[str, System], key: str
) -> dict:
    """The locked schedules, if they are the published ones and follow from the key."""
    if public["schedule_sha256"].keys() != systems.keys():
        raise ValueError("the commitment covers other systems")
    out = {}
    for name, system in systems.items():
        path, digest = private / "schedules" / f"{name}.json", public["schedule_sha256"]
        out[name] = holdout.load(system, path, digest[name])
        if out[name] != holdout.draw(system, key):
            raise ValueError(f"{name}: its events do not follow from the drawn key")
    return out


def _origin(announced: Mapping, public: Mapping) -> dict:
    """Where the schedules of a final test come from, for its protocol file."""
    return {
        "announcement_sha256": content_sha256(announced),
        "drawn_from": {k: announced["beacon"][k] for k in ("round", "time")},
        "correction": public["correction"],
    }


def build(
    private: Path,
    commitment: Path,
    root: Path,
    handout: Path,
    announced: Mapping | Iterable[str],
    systems: Mapping[str, System] = SYSTEMS,
    packets: Path | None = None,
) -> str:
    """Build the study of the primary packets; return the digest to publish.

    ``announced`` is the announcement of the final test. A rehearsal has none and gets a
    plain list of methods. The list is part of what the digest commits to and cannot
    grow or shrink afterwards. The events of a final test have to follow from the
    announced round and its published value. Only clean primary packets are built. Noisy
    or sparse conditions are studies of their own and need a private noise seed.
    """
    final = isinstance(announced, Mapping)
    methods = study.roster(announced["methods"] if final else announced)
    purpose = study.FINAL if final else study.REHEARSAL
    if in_repository(root) or in_repository(private):
        raise ValueError("keep the private folders outside every Git repository")
    _apart(private=private, study=root, handout=handout)
    public = read_commitment(commitment)
    if changed := provenance.differences(public["source"]):
        raise ValueError(f"the code changed since the lock: {changed[0]}")
    if public["purpose"] != purpose:
        raise ValueError(f"these schedules were locked for a {public['purpose']}")
    known = json.loads((private / "key.json").read_text())
    origin = {"commitment_sha256": content_sha256(public)}
    if final:
        drawn = drawing(announced, public["drawn_from"]["value"])
        if public["drawn_from"] != drawn["drawn_from"]:
            raise ValueError("these schedules were drawn for another announcement")
        if known != drawn:
            raise ValueError("the private folder belongs to another draw")
        origin |= _origin(announced, public)
    schedules = _drawn_schedules(private, public, systems, known["key"])
    statuses = json.loads(statuses_file(private, public["source"]).read_text())
    _own_folder(root)
    design = {}
    for c in grid.load():
        if c.primary and c.system in systems:
            rows, locked = schedules[c.system], statuses[c.system]
            name, entry = _enter(
                c, rows, PHASE, root, handout, known["key"], locked, packets
            )
            design[name] = entry
    return _publish(root, handout, design, schedules, methods, purpose, origin)


def develop(
    root: Path,
    handout: Path,
    methods: Iterable[str],
    systems: Mapping[str, System] = SYSTEMS,
    packets: Path | None = None,
) -> str:
    """Build the study of the public validation events, four for every system.

    The generator and the schedule are public, so anybody can compute the answers. The
    result is a development result. Even that needs an order: every model is fixed
    before the study is built, and every forecast is sealed before the first score. The
    study has no withheld consequences, because their events belong to the test.
    """
    methods = study.roster(methods)
    if in_repository(root):
        raise ValueError("keep the study outside every Git repository")
    _apart(study=root, handout=handout)
    _own_folder(root)
    design = {}
    schedules = {k: holdout.development(s) for k, s in systems.items()}
    for c in grid.load():
        if c.primary and c.system in systems:
            rows = [e for e in schedules[c.system] if e.split == PUBLIC]
            name, entry = _enter(c, rows, PUBLIC, root, handout, packets=packets)
            design[name] = entry
    return _publish(root, handout, design, schedules, methods, study.DEVELOPMENT)


# -------------------------------------------------------------------------- rehearsal
def _write(root: Path, method: str, packet: str, events: Mapping) -> None:
    document = {"format": FORMAT, "packet": packet, "method": method}
    document["events"] = events
    path = root / "submissions" / method / f"{packet}.json"
    release.publish(path, json.dumps(document) + "\n")


INVENTED = ("truth", "lost_control", "lost_challenge", "still", "silent")


def invented_submissions(root: Path, handout: Path) -> tuple[str, str]:
    """Methods without any model. Returns the packet and the challenge that is lost.

    ``truth`` copies the answers. ``lost_control`` leaves out the undisturbed control of
    the first packet and ``lost_challenge`` reports one of its challenges as failed.
    ``still`` holds the declared starts and is made from the handout alone. ``silent``
    is registered and never hands in anything.
    """
    first = min(p.stem for p in (handout / "requests").glob("*.json"))
    for path in sorted((handout / "requests").glob("*.json")):
        batch = read_seal(path)["batch"]
        times = {r["slot"]: r["schedule"]["time"] for r in batch}
        still = {
            r["slot"]: {
                "time": times[r["slot"]],
                "targets": {
                    k: [v] * len(times[r["slot"]])
                    for k, v in r["schedule"]["initial"].items()
                },
            }
            for r in batch
        }
        answers = read_seal(root / "answers" / path.name)["answers"]
        truth = {
            a["slot"]: {"time": times[a["slot"]], "targets": a["targets"]}
            for a in answers
        }
        slots = {a["event"]: a["slot"] for a in answers}
        control, challenge = dict(truth), dict(truth)
        if path.stem == first:
            del control[slots[holdout.REST]]
            lost = min(k for k in slots if k.startswith("challenge_"))
            challenge[slots[lost]] = {"failed": "the solver stopped"}
        for method, events in (
            ("truth", truth),
            ("lost_control", control),
            ("lost_challenge", challenge),
            ("still", still),
        ):
            _write(root, method, path.stem, events)
    return first, lost


def _expect(output: Path, root: Path, first: str, lost: str) -> list[str]:
    """What the four invented methods have to earn. Returns one line per finding."""
    result = json.loads((output / "scores.json").read_text())
    design = json.loads((root / "design.json").read_text())
    system = design[first]["system"]
    lines = []

    def outcomes(method):
        rows = result["consequences"][method]
        return {(r["system"], r["claim"], r["component"]): r for r in rows}

    def covered(method, group):
        (row,) = (
            r
            for r in result["coverage"]
            if (r["method"], r["system"], r["events"])
            == (method, evaluate.EVERY, group)
        )
        return row["requested"] - row["valid"]

    truth, still, silent = (outcomes(m) for m in ("truth", "still", "silent"))
    scored = {k for k, r in truth.items() if r["reference_status"] == "informative"}
    if any(truth[k]["outcome"] != "match" for k in scored):
        raise RuntimeError("the truth does not match itself")
    if result["scores"]["truth"]["suite"]["all"]["nmse"] > NEAR_ZERO:
        raise RuntimeError("the truth has an error")
    if any(still[k]["outcome"] != "miss" for k in scored):
        raise RuntimeError("a constant output earned credit")
    lines.append(f"truth: no error, {len(scored)} of {len(scored)} components match")
    lines.append(f"still: 0 of {len(scored)} components match")
    asked = sum(len(entry["roles"]) for entry in design.values())
    if covered("silent", "all requests") != asked:
        raise RuntimeError("a method that handed in nothing has other events")
    if any(silent[k]["outcome"] != "failure" for k in scored):
        raise RuntimeError("a method that handed in nothing did not fail")
    lines.append(f"silent: stays in every table with {asked} of {asked} events missing")
    claims = {
        c["claim"]: (c["event"], c["control"])
        for c in read_seal(root / "claims" / f"{first}.json")["claims"]
    }
    for method, event, group in (
        ("lost_control", holdout.REST, "mandatory controls"),
        ("lost_challenge", lost, "challenges"),
    ):
        found = outcomes(method)
        failed = {k for k in scored if found[k]["outcome"] == "failure"}
        expected = {k for k in scored if k[0] == system and event in claims[k[1]]}
        others = all(found[k]["outcome"] == "match" for k in scored - failed)
        gaps = {g: covered(method, g) for g in ("forecast events", group)}
        error = result["scores"][method]["suite"]["all"]["nmse"]
        if failed != expected or not failed or not others:
            raise RuntimeError(f"{method}: another set of components failed")
        if gaps != {"forecast events": 0, group: 1} or error is None:
            raise RuntimeError(f"{method}: wrong coverage or a withheld error")
        lines.append(f"{method}: all forecast events valid, {len(failed)} failures")
    return lines


def _contents(folder: Path) -> dict[str, str]:
    files = (
        p for p in sorted(folder.rglob("*")) if p.is_file() and p.name != release.FINDER
    )
    return {p.relative_to(folder).as_posix(): release.file_sha256(p) for p in files}


def rehearse(folder: Path, systems: Mapping[str, System] = SYSTEMS) -> list[str]:
    """The whole workflow on a throwaway schedule, then once more as a resume."""
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("use a new folder for the rehearsal")
    private, commitment = folder / "private", folder / "commitment.json"
    root, handout, output = (folder / k for k in ("study", "handout", "results"))
    lock(private, commitment, systems)
    lines, before = [], {}
    for repeat in (False, True):
        digest = build(private, commitment, root, handout, INVENTED, systems)
        first, lost = invented_submissions(root, handout)
        receipt = evaluate.receive(root, digest, final=True)
        evaluate.score(root, output, digest, receipt=receipt)
        lines = _expect(output, root, first, lost)
        after = _contents(folder)
        if repeat and after != before:
            raise RuntimeError("a repeat changed a file")
        before = after
    design = json.loads((root / "design.json").read_text())
    words = {name for entry in design.values() for name in entry["roles"]}
    words.add(json.loads((private / "key.json").read_text())["key"])
    shared = " ".join(p.read_text() for p in handout.rglob("*") if p.is_file())
    if any(w in shared for w in words):
        raise RuntimeError("the handout names a private event or the key")
    return [*lines, f"repeat: {len(before)} files unchanged"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("build", help="build the study and its handout")
    for name in ("announcement", "private", "commitment"):
        one.add_argument(f"--{name}", required=True, type=Path)
    public = commands.add_parser(
        "develop", help="the public validation events", fromfile_prefix_chars="@"
    )
    public.add_argument("--methods", required=True, nargs="+", help="the complete list")
    for command in (one, public):
        for name in ("study", "handout"):
            command.add_argument(f"--{name}", required=True, type=Path)
        command.add_argument(
            "--packets", type=Path, help="published packets, for another computer"
        )
    two = commands.add_parser("rehearse", help="run everything on a throwaway schedule")
    two.add_argument("--folder", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "rehearse":
            print("\n".join(rehearse(args.folder.expanduser())))
            if why := provenance.unfit(provenance.record()):
                print(f"but the first real step will refuse to run here: {why}")
            return
        if why := provenance.unfit(provenance.record()):
            raise ValueError(why)
        places = [args.study.expanduser(), args.handout.expanduser()]
        if args.command == "develop":
            methods = args.methods
            digest = develop(*places, methods, packets=args.packets)
        else:
            announced = announce.read(args.announcement)
            methods = announced["methods"]
            private = (args.private.expanduser(), args.commitment.expanduser())
            digest = build(*private, *places, announced, packets=args.packets)
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"no study was built: {error}") from None
    print(f"publish this digest before any forecast: {digest}")
    print(f"registered methods: {', '.join(study.roster(methods))}")
    if lost := decision.missing(methods):
        print(f"{len(lost)} methods of the rule are not among them, as {lost[0]}")
    print(f"give methods {args.handout} and nothing else")


if __name__ == "__main__":
    main()
