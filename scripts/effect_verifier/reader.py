"""Stage and authenticate public-only extraction with fixed Qwen weights."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from scripts.feedback_paths import public
from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_expansion import delivery
from scripts.latent_hybrid import worker
from scripts.process_evidence import clauses

from . import language as lang

CONTROL = "175b278ebe85010b8c5643cab5489b21d7d8abc1f2afa23cb4f1e0ff15def0f7"
MAX_BATCH = 128


def corpus(pilot: Path, controls: Path):
    """Each requirement is read without suggesting any particular scientific test."""
    _, briefs = public.roster(pilot)
    rows = []
    for key, b in sorted(briefs.items()):
        for line, text in clauses.statements(b).items():
            for variant in ("main", "reverse"):
                rows.append(
                    {
                        "arm": variant,
                        "key": key,
                        "line": line,
                        "aliases": b.keys,
                        "statement": text,
                    }
                )
    for c in ids.read(controls, CONTROL)["rows"]:
        rows.append(
            {
                "arm": "control",
                "key": c["id"],
                "line": "",
                "aliases": c["aliases"],
                "statement": c["statement"],
            }
        )
    return rows


def stage(root: Path, rows: list[dict]):
    """Many identical questions can share one paid request."""
    links = defaultdict(list)
    calls = {}
    seen = set()
    for j, r in enumerate(rows):
        ids.exact(r, {"arm", "key", "line", "aliases", "statement"})
        name = r["arm"], r["key"], r["line"]
        if name in seen or r["arm"] not in {"main", "reverse", "control"}:
            raise ValueError("Changed public roster")
        seen.add(name)
        q = lang.packet(r["aliases"], r["statement"], reverse=r["arm"] == "reverse")
        for seed in lang.SEEDS:
            body = delivery.request(q, seed, "direct", "effects", cap=768)
            tag = worker.digest(body)
            links[tag].append([j, seed])
            calls[tag] = body
    if not calls:
        raise ValueError("No public statements")
    n = (len(calls) + MAX_BATCH - 1) // MAX_BATCH
    requests = [calls[k] for k in sorted(calls)]
    batches = {
        f"q{i + 1}": delivery.plan(requests[i::n], lang.METHOD) for i in range(n)
    }
    meta = {
        "statements": rows,
        "links": dict(links),
        "public": public.PILOT,
        "controls": CONTROL,
        "method": ids.sha(lang.METHOD),
        "sources": {
            m.__name__: ids.sha(Path(m.__file__)) for m in (lang, clauses, public)
        },
        "procedure": ids.sha(Path(__file__)),
    }
    return delivery.manifest(root, "reading", batches, meta), batches, links


def run(pilot: Path, controls: Path, root: Path, collect: str | None = None):
    rows = corpus(pilot, controls)
    pin, batches, links = stage(root, rows)
    if collect is None:
        return pin
    if collect != pin:
        raise ValueError("Changed reading plan")
    answers = delivery.responses(root, batches)
    ballots = [[] for _ in rows]
    for k, labels in links.items():
        for i, seed in labels:
            r = rows[i]
            vote = lang.decode(
                answers[k], r["aliases"], r["statement"], reverse=r["arm"] == "reverse"
            )
            ballots[i].append({"seed": seed, "request": k, **vote})
    return ids.write(
        root / "votes.json",
        {
            "plan": pin,
            "rows": [{**r, "ballots": b} for r, b in zip(rows, ballots, strict=True)],
            "receipts": {k: delivery.cost(v) for k, v in answers.items()},
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "controls", "root"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--collect")
    print(run(**vars(cli.parse_args())))
