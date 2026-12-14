"""Freeze typed readings, then score against archived independent labels offline."""

from __future__ import annotations

import argparse
import hashlib
import re
from collections import Counter
from collections.abc import Sequence
from functools import partial
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import common_construction, discovery_checks
from autoformalism.research.public_freeze_policy import _ancestors
from autoformalism.staged_topology import content_hash
from scripts import run_prose_reader as study
from scripts.run_public_cstr_discovery import checkpoint


def controls(root: Path, folder: Path) -> dict:
    """Seal rule decisions independently of the responses and evaluation labels."""
    index = study.batch(root, folder, "reading")
    choices = {}
    for k, (_, text, rows) in study.pairs(folder).items():
        choice = study.reader.incumbent(text, rows)
        choices[k] = {
            "route": choice[0] if choice else "abstain",
            "contract": choice[1] if choice else None,
        }
    return sealed_write(
        root / "controls.json",
        {
            "index": index["artifact_sha256"],
            "reader": hashlib.sha256(
                Path(study.reader.__file__).read_bytes()
            ).hexdigest(),
            "inputs": choices,
        },
    )


def _stock_paths(spec: dict, contract: dict, relations: Sequence[dict]) -> bool:
    """Check that the removal actually reaches its stated stock, before fitting."""
    for item in relations:
        if item["kind"] != "delayed_removal":
            continue
        sources = spec["graph"]["sources"]
        rate = item["endpoint"]
        if rate == "latent":
            rate = contract["removal"]["name"]
        if rate not in _ancestors(item["stock"], sources)[0]:
            return False
    return True


def _preview(contract: dict, rows: list[dict], relations: tuple = ()) -> dict:
    """Run actual role-to-equation construction. No fitting or held-out data."""
    try:
        pool = common_construction.generate(contract, rows, 24)
    except ValueError as exc:
        return {"shortlist": [], "reason": str(exc)}
    if any(s["preflight"]["reasons"] for s in pool["shortlist"]):
        raise ValueError("Construction included a failed preflight")
    specs = [item["spec"] for item in pool["shortlist"]]
    eligible = [s for s in specs if _stock_paths(s, contract, relations)]
    return {
        "shortlist": [content_hash(s) for s in eligible],
        "no_stock_path": len(specs) - len(eligible),
    }


def freeze(root: Path, folder: Path) -> dict:
    """Bind public decisions and preview shortlists before opening any labels."""
    control = controls(root, folder)
    indices = {
        stage: study.batch(root, folder, stage) for stage in ["reading", "bindings"]
    }
    replies = {
        stage: study.complete(root / stage) if idx["requests"] else {}
        for stage, idx in indices.items()
    }
    usage = {
        stage: study.transport.audit(root / stage) if idx["requests"] else {}
        for stage, idx in indices.items()
    }
    records = {}
    for key, (release, text, rows) in study.pairs(folder).items():
        answers = {}
        for stage, idx in indices.items():
            item = idx["tasks"][key]
            if (
                item["prompt"] != content_hash(text)
                or item["training"] != content_hash(rows)
                or item["release"] != release
            ):
                raise ValueError("Changed public inputs")
            answers[stage] = {
                k: replies[stage].get(v) for k, v in item["calls"].items()
            }
        answer = answers["reading"]["reading"]
        result = study.reader.interpret(text, rows, answer, answers["bindings"])
        if result.get("contract") != control["inputs"][key]["contract"]:
            raise ValueError("Unexpected change to deterministic route")
        if "candidate" in result:
            trial = result["candidate"]
            relations = tuple(
                result["reply"][k] for k in result["evidence"]["obligations"]
            )
            result["construction"] = checkpoint(
                root / "previews",
                content_hash(key),
                content_hash(
                    [
                        trial,
                        rows,
                        24,
                        relations,
                        Path(__file__).read_text(),
                        Path(common_construction.__file__).read_text(),
                    ]
                ),
                partial(_preview, trial, rows, relations),
            )
        records[key] = {
            "decision": result,
            "raw": answers,
            "release": release,
            "text": content_hash(text),
            "targets": study.reader.common_prompt._roles(rows)["targets"],
        }
    return sealed_write(
        root / "interpretations.json",
        {
            "protocol": "paired-prose-review-1",
            "rules": control["artifact_sha256"],
            "reader": hashlib.sha256(
                Path(study.reader.__file__).read_bytes()
            ).hexdigest(),
            "indices": {k: v["artifact_sha256"] for k, v in indices.items()},
            "usage": usage,
            "tasks": records,
            "training_guards": {
                "mean_nmse": discovery_checks.MEAN_LIMIT,
                "pointwise": discovery_checks.POINTWISE,
            },
        },
    )


def _counts(reply: dict, scientific: bool = False) -> Counter:
    """Score an unordered multiset. Duplicate or extra mechanisms cost precision."""
    entries = []
    for k, v in reply.items():
        if re.fullmatch(r"m\d+", k):
            entries.append(
                tuple(
                    sorted(
                        (n, x)
                        for n, x in v.items()
                        if not scientific or n != "baseline"
                    )
                )
            )
    return Counter(entries)


def comparison(reply: dict, expected: dict) -> dict:
    """Exact legacy labels and a separate measure excluding optional baseline."""
    if not expected:
        raise ValueError("Missing review labels")
    want = _counts(expected)
    got = _counts(reply)
    shared = want & got
    policy = reply.get("initialization") == expected["initialization"]
    ins = expected["inputs"]
    ok = {k: reply.get("inputs", {}).get(k) == v for k, v in ins.items()}
    match = reply.get("inputs") == ins and policy
    return {
        "exact": match and got == want,
        "without_baseline": match and _counts(expected, True) == _counts(reply, True),
        "inputs": ok,
        "init": policy,
        "correct": shared.total(),
        "expected": want.total(),
        "returned": got.total(),
        "missing": [dict(t) for t in (want - got).elements()],
        "extra": [dict(t) for t in (got - want).elements()],
    }


def _additional(original: str, expected: dict, raw: dict, targets: list[str]) -> dict:
    """Score new fields separately using the audited cohort's original wording."""
    hidden = expected["initialization"] == "common_hidden"
    target = raw.get("nonnegative", {})
    reference = {
        "initial_reading": "explicit"
        if hidden or expected["initialization"] == "observed"
        else "unspecified",
        "hidden_preparation": "common" if hidden else "unspecified",
    }
    if "a causal initialization from available information" in original:
        reference["causal_initialization"] = "explicit"
    # The isolated task states causal access implicitly. Omit that item.
    signs = set(re.findall(r"^- (\w+)\(t\): [^\n]*nonnegative", original, re.M))
    if "nonnegative storage" in " ".join(original.split()):
        signs.add(expected["m1"]["endpoint"])
    scores = {k: raw.get(k, {}).get("value") == v for k, v in reference.items()}
    for n in targets:
        claim = target.get(n, {})
        scores["nonnegative." + n] = claim.get("value") == (
            "explicit" if n in signs else "unspecified"
        )
    return scores


def score(root: Path, folder: Path) -> dict:
    frozen = freeze(root, folder)
    from scripts import review_interpreted_routes as review

    records = {}
    for key, row in frozen["tasks"].items():
        packet = study.previous.base.PUBLIC / row["release"]
        original = (packet / "proposer_prompt.txt").read_text()
        if (
            content_hash(original)
            != frozen["tasks"][key.split("/")[0] + "/original"]["text"]
        ):
            raise ValueError("Changed reference text")
        result = row["decision"]
        reply = result.get("reply", {})
        expected = review.audit_reply(packet, reply)["expected"]
        comp = comparison(reply, expected)
        detail = _additional(
            original, expected, row["raw"]["reading"]["reading"] or {}, row["targets"]
        )
        ready = bool(result.get("construction", {}).get("shortlist"))
        records[key] = comp | {
            "status": result["status"],
            "route": result["route"],
            "candidate": ready,
            "rule_accepted": "contract" in result,
            "additional": detail,
            "label": expected,
            "expanded_exact": comp["exact"]
            and all(detail.values())
            and not result.get("issues"),
        }
    return sealed_write(
        root / "comparison.json",
        {
            "readings": frozen["artifact_sha256"],
            "tasks": records,
        },
    )


def metrics(rows: list[dict]) -> dict:
    return {
        "texts": len(rows),
        "exact": sum(r["exact"] for r in rows),
        "expanded": sum(r["expanded_exact"] for r in rows),
        "init": sum(r["init"] for r in rows),
        "input_use": [
            sum(sum(r["inputs"].values()) for r in rows),
            sum(len(r["inputs"]) for r in rows),
        ],
        "mechanisms": [
            sum(r[field] for r in rows) for field in ["correct", "returned", "expected"]
        ],
        "rules": sum(r["rule_accepted"] for r in rows),
        "constructed": sum(r["candidate"] for r in rows),
        "incorrect_previews": sum(
            r["candidate"] and not r["expanded_exact"] for r in rows
        ),
        "new_correct": sum(
            r["candidate"] and r["expanded_exact"] and not r["rule_accepted"]
            for r in rows
        ),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=study.ROOT)
    cli.add_argument("--folder", type=Path, default=study.REWRITES)
    args = cli.parse_args()
    result = score(args.root, args.folder)
    for subset in ["original", "independent"]:
        print(
            subset,
            metrics(
                [r for k, r in result["tasks"].items() if k.endswith("/" + subset)]
            ),
        )
