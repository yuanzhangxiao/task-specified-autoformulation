"""Learner packets and custodian files (development; nothing here is published).

A learner packet holds four files and nothing else: the prompt, the reviewed formal
task, the observation law and the training data. Event identities are opaque and
the packet is named by the digest of its own content, so neither can reveal the
system, the law, a held-out split or a sibling noise draw.

Everything else stays with the custodian: the design manifest, the law, hidden
states, validation and test targets, the matched controls and the scoring key.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.benchmarks.expansion import (
    clauses,
    consequences,
    scoring,
    simple_controls,
    submission,
)
from autoformalism.benchmarks.expansion.candidates import rendering, tier_outputs
from autoformalism.benchmarks.expansion.events import (
    KNOTS,
    Event,
    comparison,
    training,
)
from autoformalism.benchmarks.expansion.observe import STRIDES, SparseSplit, mask
from autoformalism.benchmarks.expansion.simulate import (
    REFERENCE,
    Run,
    initial_state,
    integrate,
)
from autoformalism.benchmarks.expansion.systems import LAWS, System
from autoformalism.benchmarks.expansion.text import (
    formal_reading,
    preparation_text,
    prompt,
)
from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.schemas.public_fitting import PublicSplit

PROTOCOL = "phase-c-expansion-dev-2"
PACKAGE = Path(__file__).resolve().parent
FINDER = ".DS_Store"  # macOS writes one into every folder that somebody opens
LEARNER_FILES = ("observation.json", "proposer_prompt.txt", "task.json", "train.json")
SPLIT_NAMES = {"train": "train", "validation": "val"}  # nothing else is a public split


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(path: Path, text: str) -> None:
    """Write a file once. An identical repeat is a resume; anything else is refused."""
    if not unpublished(path, text):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(text.encode("utf-8", "backslashreplace"))
    temporary.replace(path)


def unpublished(path: Path, text: str) -> bool:
    """Is the file still to be written? Another content is refused, byte for byte."""
    if not path.exists():
        return True
    if path.read_bytes() != text.encode("utf-8", "backslashreplace"):
        raise ValueError(f"{path} already holds something else")
    return False


def source_identity() -> dict[str, str]:
    """Digest of every generator source file, recorded in private records."""
    return {p.name: file_sha256(p) for p in sorted(PACKAGE.glob("*.py"))}


def condition(system: System, law: str, naming: str, tier: str) -> str:
    """Design-side name of a presentation. Never written into a learner packet."""
    return f"{system.key}_{law}_{naming}_{tier}"


# ------------------------------------------------------------- internal identities
def design_split(
    system: System, run: Run, rows: list[Event], split: str, tier: str
) -> PublicSplit:
    """Clean data under design identities and internal channel names.

    Only training and validation can become a public split object. Test, challenge
    and control events are refused by name.
    """
    if split not in SPLIT_NAMES:
        raise ValueError(f"{split!r} events cannot be packaged as a public split")
    chosen = [e for e in rows if e.split == split]
    if not chosen:
        raise ValueError(f"no {split} events supplied")
    data = event_rows(system, run, chosen, tier)
    return PublicSplit(
        name=SPLIT_NAMES[split], fingerprint=content_sha256(data), rows=data
    )


def event_rows(system: System, run: Run, chosen: list[Event], tier: str) -> list[dict]:
    """Clean rows of any events, for the custodian's own files."""
    out = []
    for e in chosen:
        j = run.column(e.event_id)
        out.append(
            {
                "trajectory_id": e.event_id,
                "time": run.time.tolist(),
                "targets": {
                    k: run.outputs[k][j].tolist() for k in tier_outputs(system, tier)
                },
                "auxiliaries": {},
                "external_inputs": {
                    q.key: run.inputs[i, j].tolist()
                    for i, q in enumerate(system.inputs)
                },
                "fixed_covariates": {},
            }
        )
    return out


def opaque_ids(system: System) -> dict[str, str]:
    """Training identities shared by every presentation of a system.

    The order follows a digest, so neither a name nor a position describes an event.
    """
    names = [e.event_id for e in training(system)]
    order = sorted(names, key=lambda n: hashlib.sha256(n.encode()).hexdigest())
    return {name: f"train_{i + 1:02d}" for i, name in enumerate(order)}


# ---------------------------------------------------------------- learner packets
@dataclass(frozen=True)
class Packet:
    """Everything a learner may see for one condition."""

    prompt: str
    task: dict
    observation: dict
    train: dict

    @property
    def packet_id(self) -> str:
        """Digest of the packet's own content; it reveals nothing beyond that."""
        content = [self.prompt, self.task, self.observation, self.train]
        return "packet_" + content_sha256(content)[:16]


def present(
    system: System,
    naming: str,
    tier: str,
    measured: PublicSplit | SparseSplit,
    observation: dict,
) -> Packet:
    """Rename a measured training split after any noise and thinning were applied."""
    if measured.name != "train":
        raise ValueError("a learner packet carries training data only")
    names, ids = rendering(system, tier, naming), opaque_ids(system)
    rows = []
    for row in measured.model_dump(mode="json")["rows"]:
        row["trajectory_id"] = ids[row["trajectory_id"]]
        for role in ("targets", "external_inputs"):
            row[role] = {names[k]: v for k, v in row[role].items()}
        rows.append(row)
    rows.sort(key=lambda r: r["trajectory_id"])
    train = measured.model_dump(mode="json") | {
        "rows": rows,
        "fingerprint": content_sha256(rows),
    }
    law = json.loads(json.dumps(observation))
    law["target_sd"] = {names[k]: v for k, v in observation["target_sd"].items()}
    law["constant_targets"] = [names[k] for k in observation["constant_targets"]]
    return Packet(
        prompt(system, naming, tier),
        formal_reading(system, naming, tier),
        law,
        type(measured).model_validate(train).model_dump(mode="json"),
    )


def write_learner(root: Path, packet: Packet) -> Path:
    """Write one packet into its own folder; a changed resume is refused."""
    folder = root / packet.packet_id
    seal(folder / "task.json", packet.task)
    seal(folder / "observation.json", packet.observation)
    seal(folder / "train.json", packet.train)
    publish(folder / "proposer_prompt.txt", packet.prompt)
    read_learner(folder)
    return folder


def read_learner(folder: Path) -> Packet:
    """Read a packet back and refuse extra files, links or a changed identity."""
    if folder.is_symlink() or any(p.is_symlink() for p in folder.iterdir()):
        raise ValueError("a learner packet cannot contain links")
    names = sorted(p.name for p in folder.iterdir() if p.name != FINDER)
    if tuple(names) != LEARNER_FILES:
        raise ValueError(f"{folder.name}: a learner packet has exactly four files")
    packet = Packet(
        (folder / "proposer_prompt.txt").read_text(),
        read_seal(folder / "task.json"),
        read_seal(folder / "observation.json"),
        read_seal(folder / "train.json"),
    )
    if folder.name != packet.packet_id:
        raise ValueError("folder name differs from its content")
    return packet


def training_data(packet: Packet) -> PublicSplit | SparseSplit:
    """Validated training data of a packet in either representation."""
    kind = SparseSplit if "representation" in packet.train else PublicSplit
    split = kind.model_validate(packet.train)
    if split.fingerprint != content_sha256(packet.train["rows"]):
        raise ValueError("fingerprint differs from the rows")
    return split


def leaks(system: System, packet: Packet, naming: str) -> list[str]:
    """Design words found anywhere in a packet. An empty list is required.

    Named tasks may use the scientific words of their own prompt; no packet may name
    the design key, the law, the tier, a design event or a withheld sentence.
    """
    text = json.dumps([packet.prompt, packet.task, packet.observation, packet.train])
    words = [system.key, *LAWS, "hard", "easy", "swap", "validation", "test"]
    words += ["challenge", "control", "holdout", "seed", "replicate", "tanh"]
    if naming != "named":
        words += [q.key for q in (*system.states, *system.inputs) if len(q.key) > 1]
        words += [q.key for q in system.extra_outputs()]
        words += [system.title, system.field_name, system.named_context]
    found = [
        w
        for w in words
        if w and re.search(rf"(?<![A-Za-z0-9]){re.escape(w)}(?![A-Za-z0-9])", text)
    ]
    found += [e.event_id for e in training(system) if f'"{e.event_id}"' in text]
    return found + [
        c.key for c in consequences.claims(system) if c.withheld and c.sentence in text
    ]


# ----------------------------------------------------------------- custodian side
def training_sd(system: System, run: Run) -> dict[str, float]:
    """Population SD over all clean training samples including starts."""
    ids = [e.event_id for e in training(system)]
    if list(run.event_ids) != ids:
        raise ValueError("training scales need exactly the training run")
    return {k: float(run.outputs[k].std()) for k in system.measurable}


def claim_records(
    system: System, law: str, train: Run, held: Run, rows: list[Event]
) -> list[dict]:
    """Withheld consequences with reference readings and the simple control's score."""
    lookup = {e.event_id: e for e in rows}
    out = []
    for claim in consequences.claims(system):
        sd = float(train.outputs[claim.output].std())
        ref = consequences.reference(system, claim, held, rows, sd)
        control = simple_controls.forecast(
            system, claim, lookup[claim.event], train, training(system)
        )
        simple = control[claim.event]["targets"][claim.output]
        checked = submission.check(
            consequences.contract(system, held, control, [claim.output]), control
        )
        out.append(
            consequences.as_json(claim)
            | {
                "law": law,
                "training_sd": sd,
                "comparison": comparison(
                    system, lookup[claim.event], lookup[claim.control]
                ),
                "simple_control_valid": all(f.valid for f in checked.events.values()),
                "scores_of_simple_control": scoring.score(
                    claim, ref, checked, simple, system.scale
                ),
            }
        )
    return out


def custodian_key(
    system: System,
    law: str,
    naming: str,
    tier: str,
    train: Run,
    held: Run,
    rows: list[Event],
) -> dict:
    """Everything the scorer needs and the learner must never see."""
    events = {**{e.event_id: e for e in training(system)}}
    events |= {e.event_id: e for e in rows}
    record = {}
    for run in (train, held):
        for name in run.event_ids:
            j, e = run.column(name), events[name]
            record[name] = {
                "design": e.as_json(),
                "initial_state": dict(
                    zip(
                        [q.key for q in system.states],
                        initial_state(system, law, e).tolist(),
                        strict=True,
                    )
                ),
                "inputs": {
                    q.key: run.inputs[i, j].tolist()
                    for i, q in enumerate(system.inputs)
                },
                "states": {
                    q.key: run.states[i, j].tolist()
                    for i, q in enumerate(system.states)
                },
                "outputs": {k: run.outputs[k][j].tolist() for k in system.measurable},
            }
    text = list(system.canonical_text)
    if law == "changed":
        text.append("changed: " + system.changed_text)
    return {
        "protocol": PROTOCOL,
        "condition": condition(system, law, naming, tier),
        "title": system.title,
        "law_text": text,
        "provenance": system.provenance,
        "rendering": rendering(system, tier, naming),
        "training_ids": opaque_ids(system),
        "hidden_quantities": [
            q.key for q in system.states if q.key not in tier_outputs(system, tier)
        ],
        "preparation": {
            q.key: float(v)
            for q, v in zip(system.states, system.preparation(law), strict=True)
        },
        "shift_unit": system.shift_unit(),
        "time": train.time.tolist(),
        "events": record,
        "training_sd": training_sd(system, train),
        "claims": claim_records(system, law, train, held, rows),
        "scoring_rule": scoring.RULE,
        "generator": generator_record(),
    }


def generator_record() -> dict:
    return {
        "source_sha256": source_identity(),
        "numpy": np.__version__,
        "scipy": metadata.version("scipy"),
        "reference_solver": REFERENCE,
        "restart_at_every_knot": True,
        "events_integrated_separately": True,
    }


def training_manifest(
    system: System, law: str = "canonical", naming: str = "named", tier: str = "hard"
) -> dict:
    """Design record of the 16 training events. It needs no future schedule."""
    rows = training(system)
    run = integrate(system, law, rows)
    lookup = {e.event_id: e for e in rows}
    names, ids = rendering(system, tier, naming), opaque_ids(system)
    outputs, sd = tier_outputs(system, tier), training_sd(system, run)
    clean = design_split(system, run, rows, "train", tier)
    text = prompt(system, naming, tier)
    return {
        "access": "design side only; never supply this file to a learner",
        "protocol": PROTOCOL,
        "condition": condition(system, law, naming, tier),
        "system": system.key,
        "title": system.title,
        "field": system.field_name,
        "equation_family": system.family,
        "law": law,
        "naming": naming,
        "tier": tier,
        "provenance": system.provenance,
        "channels": {
            "targets": [
                {
                    "name": names[k],
                    "unit": system.quantity(k).unit,
                    "domain": system.quantity(k).domain,
                    "description": system.quantity(k).description,
                    "scored_as": "common output" if k in system.hard else "extra",
                }
                for k in outputs
            ],
            "external_inputs": [
                {"name": names[q.key], "unit": q.unit, "description": q.description}
                for q in system.inputs
            ],
            "auxiliaries": [],
            "hidden": [q.key for q in system.states if q.key not in outputs],
        },
        "permissions": {
            "learner": list(LEARNER_FILES),
            "targets": "training readings and every training start",
            "external_inputs": "all knots of the training events",
            "future": "starts and commanded inputs only, after the method is frozen",
            "hidden": "never; one shared preparation across events",
        },
        "initialization": "common_hidden_preparation",
        "preparation_contract": preparation_text(system, tier, naming),
        "clock": {"knots": KNOTS, "end": float(run.time[-1]), "unit": system.time_unit},
        "training_events": [
            e.as_json()
            | {
                "public_id": ids[e.event_id],
                "comparison": comparison(system, e, lookup[e.control])
                if e.control
                else None,
                "observed_start": {
                    k: float(run.output(k, e.event_id)[0]) for k in outputs
                },
            }
            for e in rows
        ],
        "formal_reading": formal_reading(system, naming, tier),
        "clause_audit": clauses.audit(system),
        "observation_law": {
            "clean": {"percent": 0, "post_start_errors": "none"},
            "noise_percent_levels": [1, 5, 10],
            "target_sd_clean_training": {k: sd[k] for k in outputs},
            "sparse": {
                f"stride_{s}": int(mask(KNOTS, s).sum()) for s in STRIDES if s > 1
            },
        },
        "commitments": {
            "clean_training_sha256": content_sha256(clean.model_dump(mode="json")),
            "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "generator": generator_record(),
        },
        "public_prompt": text,
    }
