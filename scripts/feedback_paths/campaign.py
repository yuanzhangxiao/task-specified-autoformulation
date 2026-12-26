"""Precommit public-only calls, then recover responses from verified journals."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError

from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_expansion import delivery
from scripts.latent_hybrid import worker

from . import public, questions
from .public import PLAN, Brief, roster


def stage(folder: Path, briefs: dict[str, Brief]) -> tuple[str, dict, dict]:
    """Assemble a single job with one content-addressed row per request."""
    roster = {}
    requests = []
    for code, brief in sorted(briefs.items()):
        for seed in (*questions.SKETCHES, *questions.READINGS):
            payload = delivery.request(
                questions.packet(brief, seed), seed, "direct", "proposal", cap=1760
            )
            key = worker.digest(payload)
            if key in roster:
                raise ValueError("Duplicate public question")
            roster[key] = [code, seed]
            requests.append(payload)
    batches = {"public": delivery.plan(requests, PLAN)}
    pin = delivery.manifest(
        folder,
        "public",
        batches,
        {
            "sources": {
                p.name: ids.sha(p)
                for p in (
                    Path(__file__),
                    Path(questions.__file__),
                    Path(public.__file__),
                )
            },
            "requests": roster,
        },
    )
    return pin, roster, batches


def _unique(pairs: list) -> dict:
    if len(pairs) != len(dict(pairs)):
        raise ValueError("Duplicate key")
    return dict(pairs)


def decode(rec: dict, brief: Brief, seed: int) -> dict:
    """Parse final text only. An invalid sketch consumes its invitation."""
    if rec["finish"] != "stop":
        return {"status": "unfinished"}
    raw = rec["content"]
    if not isinstance(raw, str) or len(raw) > 20_000:
        return {"status": "bad_size"}
    try:
        ans = json.loads(raw, object_pairs_hook=_unique)
        Draft202012Validator(questions.packet(brief, seed)["schema"]).validate(ans)
        if seed in questions.SKETCHES and not all(
            s.strip() and s.isprintable() and len(s) <= limit
            for s, limit in [
                (ans["hypothesis"], 600),
                *((z["role"], 240) for z in ans["hidden"]),
            ]
        ):
            return {"status": "bad_description"}
    except (ValueError, ValidationError, RecursionError):
        return {"status": "invalid"}
    return {"status": "parsed", "answer": ans}


def agreed(brief: Brief, evidence: list[dict]) -> list[dict]:
    """Repeated claims within one response count only once."""
    text = " ".join(brief.text.split())
    seen = {}
    for rec in evidence:
        if rec["status"] != "parsed" or rec["seed"] not in questions.READINGS:
            continue
        for item in rec["answer"]["claims"]:
            quote = " ".join(item["quote"].strip().split())
            key = (item["kind"], item["source"], item["target"])
            same = key[1] == key[2]
            if (
                not 12 <= len(quote) <= 600
                or quote not in text
                or (key[0] in ("negative_loop", "shared_loss")) != same
                or (key[0] == "adaptation" and key[1] not in brief.u)
            ):
                continue
            seen.setdefault(key, {})[rec["seed"]] = quote
    return [
        {
            "kind": k,
            "source": s,
            "target": t,
            "seeds": sorted(votes),
            "quote": min(votes.values(), key=lambda s: (len(s), s)),
        }
        for (k, s, t), votes in sorted(seen.items())
        if len(votes) >= 2
    ]


def collect(folder: Path, briefs: dict, expected: str) -> str:
    """Verify execution, cost and every public request before use."""
    pin, locations, batches = stage(folder, briefs)
    if pin != expected:
        raise ValueError("Wrong experiment pin")
    receipts = delivery.responses(folder, batches)
    records = {key: [] for key in briefs}
    for key, (code, seed) in locations.items():
        rec = receipts[key]
        records[code].append(
            {
                "request": key,
                "seed": seed,
                **delivery.cost(rec),
                **decode(rec, briefs[code], seed),
            }
        )
    print(Counter(r["status"] for batch in records.values() for r in batch))
    return ids.write(
        folder / "proposals.json",
        {
            "plan": pin,
            "records": records,
            "claims": {k: agreed(briefs[k], rows) for k, rows in records.items()},
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--collect")
    a = p.parse_args()
    descriptions = roster(a.pilot)[1]
    if a.collect:
        print(collect(a.folder, descriptions, a.collect))
    else:
        print(stage(a.folder, descriptions)[0])
