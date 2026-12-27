"""Read-only adapter for pre-existing public training receipts and interpretations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from scripts.feedback_paths.public import Brief
from scripts.formal_evaluation import identity as ids
from scripts.independent_verifier import (
    fixed,
    link,
    measurement,
    panel,
    report,
    requirements,
    sources,
    training,
    transfer,
)

from . import language

SUPPLIED = "f5fe69bb724c7ee2ded4b2c5461572d04800875610c591d5c2df7a0e1d431335"
READING = "orion-flow-language-20261227"
PREVIOUS = "independent-verifier-20261227"
PANELS = ("archive", "conditions", "linked")


def interpretation(folder: Path, previous: dict) -> dict:
    src = sources.verified(folder / "programs.json", SUPPLIED)
    obj = json.loads(src.read_bytes())
    ids.exact(obj, {"version", "programs"})
    mapping = obj["programs"]
    if obj["version"] != 1 or mapping.keys() != previous.keys():
        raise ValueError("Missing supplied task")
    for k, program in mapping.items():
        entry = previous[k]
        text = (
            folder.parent / PREVIOUS / "public_prompts" / k / "proposer_prompt.txt"
        ).read_text()
        b = Brief(text, training.Task.model_validate(entry["formal"]))
        requirements.compile_scope(b, entry)
        language.compile_program(b, program)
    return mapping


@dataclass(frozen=True)
class Job:
    panel: str
    token: str
    code: str
    old: dict
    fits: dict
    spec: dict
    curves: dict
    files: dict

    @property
    def name(self) -> str:
        return self.panel + "_" + self.token

    def public(self, root: Path):
        folder = root / "packets" / self.token
        if {p.name: ids.sha(p) for p in folder.iterdir()} != self.files:
            raise ValueError("Changed public data")
        t = training.receive(folder)
        if requirements.prompt_hash(t.brief)[:16] != self.code:
            raise ValueError("Wrong packet")
        program = language.compile_program(t.brief, self.spec)
        law = read_seal(folder / "observation.json")
        return t, program, law

    def parent(self, method: str) -> str:
        return ids.content_hash(
            [
                method,
                self.name,
                self.code,
                self.spec,
                self.files,
                self.old,
                self.fits,
                self.curves,
            ]
        )


@dataclass(frozen=True)
class Inputs:
    source: sources.Records
    programs: dict
    jobs: dict[str, Job]

    @classmethod
    def load(cls, base: Path) -> Inputs:
        root = base / PREVIOUS
        s = sources.assemble(root, base)
        mapping = interpretation(base / READING, s.specs)
        main, fits = panel.assessment(s, link.ORIGINAL)
        extra, other = link.retrieve(root, report.SUPPLEMENT)
        jobs = {}
        for group, packets, models in [
            ("conditions", main, fits),
            ("linked", extra, other),
        ]:
            for token, g in sorted(packets.items()):
                code = g["code"]
                j = Job(
                    group,
                    token,
                    code,
                    g,
                    {n: models[token][n] for n in g["models"]},
                    mapping[code],
                    {},
                    s.design[token]["files"],
                )
                jobs[j.name] = j
        for code, scope, bundle, previous in fixed.records(base):
            old = s.panel[code]
            if (
                scope != old["scope"]
                or previous["original"] != old["primary"]
                or set(bundle.observed) != old["models"].keys()
            ):
                raise ValueError("Changed original pool")
            token = s.curves[code]["token"]
            bag = {k: bundle.group.fits[k] for k in old["models"] if k != "parent"}
            j = Job(
                "archive",
                token,
                code,
                old,
                bag,
                mapping[code],
                s.curves[code]["fits"],
                s.design[token]["files"],
            )
            jobs[j.name] = j
        for g, expected in zip(
            PANELS, [s.panel.keys(), s.design.keys(), extra.keys()], strict=True
        ):
            found = [
                j.code if g == "archive" else j.token
                for j in jobs.values()
                if j.panel == g
            ]
            if sorted(found) != sorted(expected):
                raise ValueError("Incomplete comparison")
        return cls(s, mapping, jobs)


def calibration(inputs: Inputs) -> dict:
    """Enumerate the measurements before looking at a fitted response."""
    n_raw = n_pairs = pairs = 0
    root = inputs.source.root
    prior = ids.read(root / "measurement/results.json", report.MEASUREMENT)
    old = {(r["packet"], r["source"], r["target"]): r for r in prior["tasks"]}
    claims = set()
    for j in inputs.jobs.values():
        if j.panel != "conditions":
            continue
        t, program, law = j.public(root)
        b = t.brief
        sd = {k: measurement.noise(law, b.keys[k]) for k in b.y}
        n_raw += int(t.measured.sum()) * sum(v > 0 for v in sd.values())
        for _, q in program.binding:
            if q.kind != "opposing_recovery":
                continue
            key = j.token, q.source, q.target
            if key in claims:
                continue
            claims.add(key)
            steps, _ = measurement.matched(t, q.source)
            pairs += len(steps)
            if sd[q.target]:
                n_pairs += sum(s.count for s in steps)
            if old[key]["sigma"] != sd[q.target] or len(steps) != len(
                old[key]["observations"]
            ):
                raise ValueError("Changed measurement design")
    if (
        claims != old.keys()
        or n_pairs != prior["comparisons"]
        or measurement.critical(n_pairs) != prior["q"]
    ):
        raise ValueError("Changed return contrasts")
    return {
        "n_levels": n_raw,
        "level_q": measurement.critical(n_raw),
        "n_contrasts": n_pairs,
        "pair_q": measurement.critical(n_pairs),
        "steps": pairs,
    }


def provenance():
    return {
        "reading": SUPPLIED,
        "previous": requirements.ROSTER,
        "archive": transfer.PRIMARY,
        "design": sources.fit_panel.DESIGN,
        "curves": sources.CURVES,
        "fits": sources.FITS,
        "assessed": link.ORIGINAL,
        "linked": report.SUPPLEMENT,
        "measurements": report.MEASUREMENT,
    }
