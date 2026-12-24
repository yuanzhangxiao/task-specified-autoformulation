"""Prepare public prompts and parse signed, single-state graph edits."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError

from autoformalism.research.formal_task import Task
from scripts.formal_tasks import prepare
from scripts.prompt_20b_transport import _unique

from . import worker

INSTRUCTION = """You are the hypothesis proposer in a dynamical model builder.
Use the public document as scientific context. Another module will write the
equations, initialize states and estimate coefficients. Your only job is to
nominate up to four DIFFERENT, useful unobserved quantities. Include the
specified mechanisms first, then your best additional hypotheses. Use physical
meaning when supported. If the task is anonymous use functional descriptions
only. Do not assume a named simulator or use unlisted measurements.

Each hypothesis has ONE declared driver, ONE latent state and ONE immediate
target. The driver may be a target generated inside the model. The latent
increases in response to the driver and remembers past exposure. Put the sign
of its effect on the target's rate of change (or on its level if algebraic)
in effect. Use a different driver-target pair for each. Mark basis as required
only for the stated pathway, never for the particular unobserved realization.
Give a falsifiable prediction holding other direct causes fixed. Do not write
math, code, parameters, observations or a model fit. Keep name under 10 words
and prediction under 30 words. Return just one JSON object with key states, an
array of objects. Each has exactly these six string fields:
name, driver, target, effect (raises or lowers), basis (required or hypothesis),
prediction. Use exact channel identifiers, with no time suffix. No markdown."""


def packet(text: str, task: Task) -> dict:
    """No generated model, task identifier, prior answer or numerical outcome."""
    drivers = [
        c.name
        for c in task.channels
        if c.role != "fixed_covariates" and c.use != "excluded"
    ]
    targets = [c.name for c in task.channels if c.role == "targets"]
    if not drivers or not targets:
        raise ValueError("Empty driver or recipient vocabulary")
    props = {
        "name": {"type": "string"},
        "driver": {"type": "string", "enum": drivers},
        "target": {"type": "string", "enum": targets},
        "effect": {"type": "string", "enum": ["raises", "lowers"]},
        "basis": {"type": "string", "enum": ["required", "hypothesis"]},
        "prediction": {"type": "string"},
    }
    item = {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": {
            "states": {
                "type": "array",
                "items": item,
                "minItems": 1,
                "maxItems": 4,
            }
        },
        "required": ["states"],
        "additionalProperties": False,
    }
    Draft202012Validator.check_schema(schema)
    channels = json.dumps({"allowed_driver": drivers, "allowed_target": targets})
    return {
        "messages": [
            {"role": "system", "content": INSTRUCTION},
            {
                "role": "user",
                "content": (
                    f"Public document\n{text}\n\n{channels}\n"
                    "Return only the requested latent-state list as JSON."
                ),
            },
        ],
        "schema": schema,
    }


def parse(rec: dict, schema: dict) -> tuple[str, list[dict]]:
    """Reject unknown names, duplicate JSON keys, incomplete or ambiguous responses."""
    if rec["status"] != "responded":
        return rec["status"], []
    if rec["finish"] != "stop":
        return "truncated", []
    content = rec["content"]
    if not isinstance(content, str) or len(content) > 24_000:
        return "not_json", []
    try:
        data = json.loads(content, object_pairs_hook=_unique)
        Draft202012Validator(schema).validate(data)
    except (ValueError, TypeError, RecursionError, ValidationError):
        return "invalid", []
    for item in data["states"]:
        for k in ("name", "prediction"):
            s = item[k]
            if (
                not s.strip()
                or not s.isprintable()
                or len(s) > (128 if k == "name" else 480)
            ):
                return "unsafe_text", []
    return "valid", data["states"]


def plans(docs: list[Path], model: str, catalog: Path = prepare.CATALOG) -> dict:
    readings = prepare.catalog(catalog)
    packets = {}
    for doc in docs:
        if doc.is_symlink() or doc.name != "proposer_prompt.txt":
            raise ValueError("Expected public prompt files")
        raw = doc.read_bytes()
        key = hashlib.sha256(raw).hexdigest()
        task, citations, _review = readings[key]
        prepare._citations(task, raw.decode(), citations)
        packets[key] = packet(raw.decode(), task)
    return {
        "model": model,
        "revision": worker.MODELS[model][1],
        "packets": packets,
        "worker": hashlib.sha256(Path(worker.__file__).read_bytes()).hexdigest(),
    }


def collect(root: Path, plan: dict) -> list[dict]:
    if json.loads((root / "plan.json").read_text()) != plan:
        raise ValueError("Serving manifest differs from the public prompts")
    ledger = []
    replies = worker.receipts(root / "calls.jsonl", plan)
    for label, _body in worker.requests(plan):
        key, seed, mode = label.split("-")
        item = replies[label]
        if item["status"] != "responded":
            raise ValueError(f"Unresolved provider failure for {label}")
        status, states = parse(item, plan["packets"][key]["schema"])
        ledger.append(
            {
                "document": key,
                "model": plan["model"],
                "seed": int(seed),
                "mode": mode,
                "status": status,
                "states": states,
                "receipt": worker.digest(item),
                "tokens": item["usage"]["total_tokens"],
            }
        )
    return ledger


def stage(folder: Path, plan: dict) -> None:
    """Prepare the small, public-only ACES bundle and refuse manifest changes."""
    folder.mkdir(parents=True, exist_ok=True)
    data = {
        "plan.json": json.dumps(plan, sort_keys=True).encode(),
        "worker.py": Path(worker.__file__).read_bytes(),
        "run.sh": Path(__file__).with_name("run.sh").read_bytes(),
    }
    for name, blob in data.items():
        path = folder / name
        if path.exists():
            if path.read_bytes() != blob:
                raise ValueError("Different batch already staged")
        else:
            with path.open("xb") as f:
                f.write(blob)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["stage", "audit"])
    cli.add_argument("root", type=Path)
    cli.add_argument("docs", nargs="+", type=Path)
    cli.add_argument("--model", required=True, choices=list(worker.MODELS))
    args = cli.parse_args()
    plan = plans(args.docs, args.model)
    folder = args.root / args.model
    if args.action == "stage":
        stage(folder, plan)
        print(worker.digest(plan), len(list(worker.requests(plan))))
    else:
        replies = collect(folder, plan)
        print(Counter((r["mode"], r["status"]) for r in replies))
