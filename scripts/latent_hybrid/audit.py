"""Audit independent public replies. These controls never select a fit."""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.formal_tasks import prepare
from scripts.prompt_20b_transport import _unique

from . import propose, search, worker


def assess(record: dict, schema: dict, formal: dict) -> dict:
    """Use strict parsing first. Check two conservative bookkeeping alternatives."""
    status, states = propose.parse(record, schema)
    separated = []
    cleaned = []
    if (
        record["status"] == "responded"
        and record["finish"] == "stop"
        and isinstance(record["content"], str)
        and len(record["content"]) <= 24_000
    ):
        try:
            data = json.loads(record["content"], object_pairs_hook=_unique)
        except (ValueError, TypeError, RecursionError):
            data = None
        if (
            isinstance(data, dict)
            and set(data) == {"states"}
            and isinstance(data["states"], list)
            and 1 <= len(data["states"]) <= 4
        ):

            def read(entries):
                return propose.parse(
                    record | {"content": json.dumps({"states": entries})}, schema
                )[1]

            for item in data["states"]:
                if isinstance(item, dict):
                    for key in ("name", "prediction"):
                        text = item.get(key)
                        if isinstance(text, str):
                            item[key] = "".join(
                                " " if unicodedata.category(c) == "Zs" else c
                                for c in text
                            )
                separated += read([item])
            cleaned = read(data["states"])

    def stats(rows):
        x = search.audit({"states": rows}, formal)
        return {
            "valid": bool(rows),
            "count": len(rows),
            "endpoints": bool(rows and all(x["pair"])),
            "compatible": bool(rows and all(x["hit"])),
            "extra_required": bool(x["extra_required"]),
            "duplicates": bool(x["repeated_pairs"]),
            "match": x,
            "states": rows,
        }

    return {
        "status": status,
        "strict": stats(states),
        "spaces": stats(cleaned),
        "separate": stats(separated),
    }


def run(root: Path, docs: list[Path], models: list[str]) -> dict:
    formal = prepare.catalog(prepare.CATALOG)
    ledger = []
    for model in models:
        plan = propose.plans(docs, model)
        folder = root / "prompts" / model
        replies = propose.collect(folder, plan)
        saved = worker.receipts(folder / "calls.jsonl", plan)
        for reply in replies:
            doc = reply["document"]
            label = f"{doc}-{reply['seed']}-{reply['mode']}"
            raw = saved[label]
            item = assess(
                raw, plan["packets"][doc]["schema"], formal[doc][0].model_dump()
            )
            if item["strict"]["states"] != reply["states"]:
                raise ValueError("Primary interpretation changed")
            ledger.append(
                item
                | {k: v for k, v in reply.items() if k != "states"}
                | {
                    "seconds": raw["seconds"],
                    "completion_tokens": raw["usage"]["completion_tokens"],
                }
            )
    tables = defaultdict(Counter)
    for r in ledger:
        for mode in ("strict", "spaces", "separate"):
            group = "/".join([r["model"], r["mode"], mode])
            counts = tables[group]
            counts["total"] += 1
            counts.update(
                {k: int(v) for k, v in r[mode].items() if type(v) in (bool, int)}
            )
            counts.update(
                {"completion_tokens": r["completion_tokens"], "tokens": r["tokens"]}
            )
    out = root / "audit"
    with _lock(out):
        return ids.write(
            out / ("-".join(models) + ".json"),
            {
                "implementation": {
                    k: ids.sha(Path(__file__).with_name(k + ".py"))
                    for k in ("audit", "propose", "worker", "search")
                },
                "replies": ledger,
                "summary": dict(tables),
                "ledger": content_hash(ledger),
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("docs", nargs="+", type=Path)
    cli.add_argument(
        "--models", nargs="+", choices=list(worker.MODELS), default=list(worker.MODELS)
    )
    args = cli.parse_args()
    audit = run(args.root, args.docs, args.models)
    for group, summary in audit["summary"].items():
        print(group, summary)
