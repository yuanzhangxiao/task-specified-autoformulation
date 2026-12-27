"""Build learner packets and blind forecast requests from the shared interfaces.

The order of operations is fixed: clean data under design identities, then the
shared measurement generator, then thinning, and public names last. Presentations
of one system therefore share one acquisition, whatever their aliases.

The nine primary training packets can be written on their own. They need no held-out
schedule, and their folder names are their digests:

    python -m scripts.benchmark_expansion.package --output PACKETS
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.expansion import release
from autoformalism.benchmarks.expansion.answer_key import Key
from autoformalism.benchmarks.expansion.candidates import rendering, tier_outputs
from autoformalism.benchmarks.expansion.events import Event, training
from autoformalism.benchmarks.expansion.grid import Condition, load
from autoformalism.benchmarks.expansion.observe import SparseSplit, mask_law, thin
from autoformalism.benchmarks.expansion.simulate import Run, integrate
from autoformalism.benchmarks.expansion.submission import Submission
from autoformalism.benchmarks.expansion.systems import SYSTEMS, System
from autoformalism.schemas.public_fitting import PublicSplit
from scripts.benchmark_observations import Draw, training_condition
from scripts.formal_evaluation import requests
from scripts.formal_tasks import prepare
from scripts.graph_release import release as intake

FUTURE = {"validation": ("validation",), "test": ("test", "challenge", "control")}
ROLES = {  # what a held-out event is for: its split decides it
    "validation": "forecast",
    "test": "forecast",
    "challenge": "challenge",
    "control": "control",
}


def clean_training(system: System, run: Run, tier: str) -> PublicSplit:
    """Clean training split under design identities."""
    return release.design_split(system, run, training(system), "train", tier)


def measured_training(
    condition: Condition, clean: PublicSplit, seed: int
) -> tuple[PublicSplit | SparseSplit, dict]:
    """Apply the shared noise law on the full grid, then thin the targets."""
    draw = Draw(
        f"{condition.system}|{condition.law}",
        seed,
        condition.replicate,
        condition.percent,
    )
    data, law = training_condition(clean, draw)
    split = PublicSplit.model_validate(data)
    if condition.stride == 1:
        return split, law
    samples = len(split.rows[0].time)
    return thin(split, condition.stride), law | {
        "mask": mask_law(samples, condition.stride)
    }


def learner_packet(condition: Condition, run: Run, seed: int) -> release.Packet:
    """The complete learner view of one planned condition."""
    system = SYSTEMS[condition.system]
    clean = clean_training(system, run, condition.tier)
    measured, law = measured_training(condition, clean, seed)
    return release.present(system, condition.naming, condition.tier, measured, law)


def write_primary(root: Path) -> dict[str, str]:
    """Write the nine primary training packets; return the packet of every system."""
    out = {}
    for c in load():
        if c.primary:  # clean, so no noise seed enters
            system = SYSTEMS[c.system]
            run = integrate(system, c.law, training(system))
            packet = learner_packet(c, run, 0)
            out[c.system] = release.write_learner(root, packet).name
    return out


# --------------------------------------------------------------- frozen interfaces
def intake_view(folder: Path, destination: Path) -> Path:
    """The two files that the frozen pre-fit intake accepts, and nothing else."""
    target = destination / folder.name
    target.mkdir(parents=True)
    for name in ("proposer_prompt.txt", "train.json"):
        (target / name).write_bytes((folder / name).read_bytes())
    return target


def frozen_intake(view: Path, task: dict) -> dict:
    """Read one packet with the frozen reader and run its interface checks."""
    text, rows = intake.packet(view)
    formal = prepare.formal_task.Task.model_validate(task)
    encoded = formal.encode(sha256(text.encode()).hexdigest())
    found = prepare._check(formal, encoded, rows)
    return {
        "interface": found["interface"],
        "assumptions": sorted(set(found["assumptions"])),
        "domains": formal.domains,
    }


def future_requests(
    system: System,
    run: Run,
    rows: list[Event],
    phase: str,
    tier: str,
    naming: str,
    packet_id: str,
    salt: str = "",
) -> tuple[dict, dict]:
    """Blind requests and the custodian's answers in the shared evaluation format.

    A request holds starts, clocks and commanded inputs. Event names, targets, the
    split and the role of each run stay in the answers. The generator is public, so the
    order of the requests would give the names away; a private ``salt`` hides it.
    """
    names = rendering(system, tier, naming)
    chosen = [e for e in rows if e.split in FUTURE[phase]]
    chosen.sort(key=lambda e: sha256(f"{salt}{e.event_id}".encode()).hexdigest())
    events = []
    for r in release.event_rows(system, run, chosen, tier):
        events.append(
            {
                "trajectory_id": r["trajectory_id"],
                "time": r["time"],
                "inputs": {names[k]: v for k, v in r["external_inputs"].items()},
                "auxiliaries": {},
                "covariates": {},
                "targets": {names[k]: v for k, v in r["targets"].items()},
            }
        )
    public, answers = requests._split(events, packet_id)
    return (
        {"packet": packet_id, "batch": public},
        {"packet": packet_id, "phase": phase, "answers": answers},
    )


def roles(rows: list[Event], phase: str) -> dict[str, str]:
    """Role of every private event that a phase requests, for the design file."""
    return {e.event_id: ROLES[e.split] for e in rows if e.split in FUTURE[phase]}


def by_event(
    system: System, tier: str, naming: str, key: Key, submission: Submission
) -> Submission:
    """A checked submission under design identities, for scoring.

    The check happens before, in public names, against the request itself. Every
    requested event keeps its verdict, so a missing one is later counted as a failure.
    """
    names = rendering(system, tier, naming)
    channels = {names[k]: k for k in tier_outputs(system, tier)}
    return submission.renamed(key.names, channels)


# ------------------------------------------------------------------------- checks
def acquisition_check(clean: PublicSplit, measured: PublicSplit, law: dict) -> dict:
    """Noise size and everything that has to stay exact, against the clean source."""
    ratios, exact = [], True
    for name, sigma in law["target_sd"].items():
        errors = []
        for a, b in zip(clean.rows, measured.rows, strict=True):
            same = a.model_dump(exclude={"targets"}) == b.model_dump(
                exclude={"targets"}
            )
            exact &= same and a.targets[name][0] == b.targets[name][0]
            errors.append(np.subtract(b.targets[name][1:], a.targets[name][1:]))
        ratios.append(float(np.concatenate(errors).std() / sigma))
    return {
        "realized_over_declared_sd": ratios,
        "starts_inputs_clock_exact": bool(exact),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    for system, packet in write_primary(parser.parse_args().output).items():
        print(system, packet)


if __name__ == "__main__":
    main()
