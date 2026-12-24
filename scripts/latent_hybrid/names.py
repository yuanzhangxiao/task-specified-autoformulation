"""Separate prompt-only ablation. Its output never participates in fitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.formal_tasks import prepare

from . import names_mode, propose, search, worker

ASK = """These are the names and roles of channels of a dynamical system.
Predict up to four different useful causal links for a compact model.
Use scientific knowledge if the names suggest it. Do not infer a domain
for anonymous channels. If there is no basis for a guess return an empty list.
A link may be direct or pass through a dynamic hidden quantity. Decide which
is more plausible for each pair. Do not repeat a driver and target pair.
If using a hidden quantity it increases in response to its driver.
Return only JSON with key states, a list of objects with six string fields.
Use name for the quantity or direct process, driver for an exact listed
channel name, target for an exact listed target name, effect for raises
or lowers on that target's derivative (or level if algebraic), path for
direct or latent, and prediction for a testable consequence in under 30 words.
Do not write equations."""


def interface(channels) -> dict:
    """Use the column headers and their data roles, with no scientific requirements."""
    groups = {}
    for ch in channels:
        if ch.role != "fixed_covariates" and ch.use != "excluded":
            groups.setdefault(ch.role, []).append(ch.name)
    if not groups.get("targets"):
        raise ValueError("No target")
    return {k: sorted(v, key=worker.digest) for k, v in sorted(groups.items())}


def packet(roles: dict) -> dict:
    drivers = sorted([name for v in roles.values() for name in v], key=worker.digest)
    if len(set(drivers)) != len(drivers):
        raise ValueError("Ambiguous observed names")
    props = {
        "name": {"type": "string"},
        "driver": {"type": "string", "enum": drivers},
        "target": {"type": "string", "enum": roles["targets"]},
        "effect": {"type": "string", "enum": ["raises", "lowers"]},
        "path": {"type": "string", "enum": ["direct", "latent"]},
        "prediction": {"type": "string"},
    }
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["states"],
        "properties": {
            "states": {
                "type": "array",
                "minItems": 0,
                "maxItems": 4,
                "items": {
                    "type": "object",
                    "properties": props,
                    "required": list(props),
                    "additionalProperties": False,
                },
            }
        },
    }
    return {
        "messages": [
            {"role": "system", "content": ASK},
            {"role": "user", "content": json.dumps(roles, sort_keys=True)},
        ],
        "schema": schema,
    }


def materials(docs: list[Path], model: str) -> tuple[dict, dict]:
    """Keep the document identities and task descriptions off the inference node."""
    docs_by_packet = {}
    packets = {}
    catalog = prepare.catalog(prepare.CATALOG)
    for path in docs:
        if path.is_symlink() or path.name != "proposer_prompt.txt":
            raise ValueError("Expected public prompts")
        doc = ids.sha(path)
        task = catalog[doc][0]
        row = packet(interface(task.channels))
        token = worker.digest(row)
        packets[token] = row
        docs_by_packet.setdefault(token, {})[doc] = task.model_dump()
    spec = {
        "packets": packets,
        "model": model,
        "revision": worker.MODELS[model][1],
        "guided_launcher": ids.sha(Path(names_mode.__file__)),
        "worker": ids.sha(Path(worker.__file__)),
    }
    return spec, docs_by_packet


def stage(folder: Path, plan: dict):
    folder.mkdir(parents=True, exist_ok=True)
    launch = Path(__file__).with_name("run.sh").read_bytes()
    if launch.count(b"python3 worker.py ") != 1:
        raise ValueError("Ambiguous serving script")
    for name, payload in {
        "plan.json": json.dumps(plan, sort_keys=True).encode(),
        "worker.py": Path(worker.__file__).read_bytes(),
        "names_mode.py": Path(names_mode.__file__).read_bytes(),
        "run.sh": launch.replace(b"python3 worker.py ", b"python3 names_mode.py "),
    }.items():
        dest = folder / name
        if dest.exists():
            if dest.read_bytes() != payload:
                raise ValueError("Changed staging inputs")
        else:
            with dest.open("xb") as f:
                f.write(payload)


def verify(states: list[dict], formal: dict) -> list[dict]:
    """The public mechanism interpretation enters only in retrospective scoring."""
    tests = []
    for item, (d, t, s) in zip(formal["mechanisms"], search.roles(formal), strict=True):
        pair = [v for v in states if (v["driver"], v["target"]) == (d, t)]
        sign = {1: "raises", -1: "lowers", 0: None}[s]
        signed = [v for v in pair if not sign or v["effect"] == sign]
        latent = any(v["path"] == "latent" for v in signed)
        tests.append(
            {
                "kind": item["kind"],
                "driver": d,
                "target": t,
                "sign": sign,
                "endpoints": bool(pair),
                "signed": bool(signed),
                "latent": latent,
                "matched": latent or (item["kind"] == "path" and bool(signed)),
            }
        )
    if not tests:
        raise ValueError("Missing evaluation obligations")
    return tests


def audit(folder: Path, plan: dict, mapping: dict):
    if json.loads((folder / "plan.json").read_text()) != plan:
        raise ValueError("Wrong public interface")
    cache = worker.receipts(folder / "calls.jsonl", plan)
    expected = [k for k, _ in worker.requests(plan) if k.endswith("-guided")]
    if set(cache) != set(expected) or any(
        x["status"] != "responded" for x in cache.values()
    ):
        raise ValueError("Incomplete interface experiment")
    ledger = []
    for k in expected:
        token, seed, _ = k.split("-")
        reply = cache[k]
        status, states = propose.parse(reply, plan["packets"][token]["schema"])
        for doc, formal in mapping[token].items():
            checks = verify(states, formal)
            ledger.append(
                {
                    "document": doc,
                    "packet": token,
                    "seed": int(seed),
                    "status": status,
                    "states": states,
                    "checks": checks,
                    "all_roles": all(v["matched"] for v in checks),
                    "receipt": worker.digest(reply),
                }
            )
    with _lock(folder):
        return ids.write(
            folder / "names.json",
            {
                "ledger": ledger,
                "requests": len(expected),
                "model": plan["model"],
                "plan": worker.digest(plan),
                "source": ids.sha(Path(__file__)),
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["stage", "audit"])
    cli.add_argument("folder", type=Path)
    cli.add_argument("docs", nargs="+", type=Path)
    cli.add_argument("--model", required=True, choices=list(worker.MODELS))
    a = cli.parse_args()
    manifest, mapping = materials(a.docs, a.model)
    path = a.folder / a.model
    if a.action == "stage":
        stage(path, manifest)
        print(worker.digest(manifest), len(manifest["packets"]) * len(worker.SEEDS))
    else:
        result = audit(path, manifest, mapping)
        print(result[ids.DIGEST], sum(row["all_roles"] for row in result["ledger"]))
