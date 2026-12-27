"""One public proposition per request. Seal votes before scoring answers."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

from scripts.feedback_paths import public
from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_expansion import delivery
from scripts.joint_construction import training
from scripts.latent_hybrid import worker
from scripts.process_evidence import campaign, clauses, entailment, interpret

from . import questions as q

PLAN = ids.PROJECT / "docs/PHASE_C_MECHANISM_SCOPE_PLAN.md"
PUBLIC_NOMINATIONS = "cd51ce756356ce38885cf87d705a35292ee5807a071157a2b70e57b199d5fd8c"
SOURCES = "process-evidence-20261226"
LIMIT = 192


@dataclass(frozen=True)
class Question:
    panel: str
    identifier: str
    citation: str
    aliases: dict
    statement: str
    probe: q.Probe

    def message(self):
        return q.packet(self.aliases, self.statement, self.probe)


def nominations(brief: public.Brief, strict: list[dict]) -> dict:
    """Test the cited property as well as associated weaker claims."""
    statements = clauses.statements(brief)
    targets = {line: set() for line in statements}
    for claim in strict:
        line, s, t, k = interpret.identity(claim)
        if line not in statements:
            continue
        if claim["quote"] != statements[line]:
            raise ValueError("Citation does not match the prompt")
        for name in (q.normalize(k), *q.PROJECTIONS.get(k, ())):
            targets[line].add(q.Probe(s, t, name))
    return targets


def scientific(code: str, b: public.Brief, strict: list[dict]):
    """The grid also tests for clauses that were never nominated."""
    agenda = nominations(b, strict)
    for line, text in clauses.statements(b).items():
        probes = agenda[line]
        for t in b.y:
            probes.update(q.Probe(t, t, k) for k in ("shared_loss", "accumulation"))
            probes.update(
                q.Probe(s, t, k)
                for s in b.u
                for k in ("adaptation", "opposition", "upstream", "exclusive_relay")
            )
        for p in sorted(probes):
            yield Question("public", code, line, b.keys, text, p)


def checks(external: list[dict]):
    seen = set()
    for r in external:
        ids.exact(r, {"id", "aliases", "statement", "source", "target", "kind"})
        label = r["id"]
        if not isinstance(label, str) or not label or label in seen:
            raise ValueError("Unidentified or duplicate statement")
        seen.add(label)
        p = q.Probe(r["source"], r["target"], r["kind"])
        yield Question("blind", label, "", r["aliases"], r["statement"], p)
    for name, cases in (
        ("original", [(k, campaign.ALIASES, t) for k, _, t in campaign.CONTROLS]),
        (
            "contrast",
            [(k, {"u1": u, "y1": y}, t) for k, _, y, u, t in entailment.FRESH],
        ),
    ):
        for i, (k, aliases, text) in enumerate(cases):
            p = q.Probe("y1" if k in q.LOCAL else "u1", "y1", k)
            yield Question(name, str(i), "", aliases, text, p)


def roster(base: Path, prompts: Path, pin: str):
    """Read frozen public-only artifacts without a fitting or validation path."""
    originals = training.Sources.at(base, base / "joint-construction-20261226")
    briefs = public.roster(originals.original.pilot)[1]
    earlier = ids.read(originals.selection / "readings.json", training.READING)[
        "consensus"
    ]
    readings = ids.read(base / SOURCES / "processes.json", PUBLIC_NOMINATIONS)[
        "readings"
    ]
    if earlier.keys() != briefs.keys() or readings.keys() != briefs.keys():
        raise ValueError("Changed public tasks")
    rows = []
    for code, b in sorted(briefs.items()):
        bound = interpret.bind(b, earlier[code], readings[code])
        rows.extend(scientific(code, b, bound["strict"]))
    external = ids.read(prompts, pin)
    rows.extend(checks(external["rows"]))
    return rows


def stage(folder: Path, rows: list[Question], prompts: str):
    """Hide origin and order, preserve independently checkable receipts."""
    mapping = {}
    calls = {}
    if not rows or len({ids.content_hash(asdict(r)) for r in rows}) != len(rows):
        raise ValueError("Empty or repeated question")
    for i, row in enumerate(rows):
        packet = row.message()
        for seed in q.SEEDS:
            req = delivery.request(packet, seed, "direct", "scope", cap=512)
            k = worker.digest(req)
            calls[k] = req
            mapping.setdefault(k, []).append([i, seed])
    n = (len(calls) + LIMIT - 1) // LIMIT
    ordered = [calls[k] for k in sorted(calls)]
    batches = {f"part{i + 1}": delivery.plan(ordered[i::n], PLAN) for i in range(n)}
    pin = delivery.manifest(
        folder,
        "scope",
        batches,
        {
            "requests": mapping,
            "items": [asdict(r) for r in rows],
            "external": prompts,
            "nominations": PUBLIC_NOMINATIONS,
            "reading": training.READING,
            "sources": {
                m.__name__: ids.sha(Path(m.__file__))
                for m in (q, public, campaign, clauses, interpret, entailment)
            },
            "script": ids.sha(Path(__file__)),
        },
    )
    return pin, mapping, batches


def collect(folder: Path, rows: list[Question], prompts: str, planned: str):
    """Reject missing, changed, or duplicate receipts. Do not read any keys."""
    actual, groups, batches = stage(folder, rows, prompts)
    if actual != planned:
        raise ValueError("Changed reading plan")
    responses = delivery.responses(folder, batches)
    ballots = [[] for _ in rows]
    for k, assignments in groups.items():
        for i, seed in assignments:
            ballots[i].append(
                {
                    "seed": seed,
                    "request": k,
                    **clauses.decode(responses[k], rows[i].message()),
                }
            )
    results = []
    for row, rs in zip(rows, ballots, strict=True):
        results.append(asdict(row) | {"ballots": rs, **q.consensus(row.statement, rs)})
    return ids.write(
        folder / "scope.json",
        {
            "plan": actual,
            "external": prompts,
            "receipts": {k: delivery.cost(v) for k, v in responses.items()},
            "rows": results,
        },
    )[ids.DIGEST]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("pin")
    parser.add_argument("--collect")
    args = parser.parse_args()
    rows = roster(args.base, args.prompts, args.pin)
    if args.collect:
        print(collect(args.folder, rows, args.pin, args.collect))
    else:
        print(stage(args.folder, rows, args.pin)[0])


if __name__ == "__main__":
    main()
