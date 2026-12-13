"""Run a sequential 20B reading experiment without constructing or fitting models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import common_prompt
from autoformalism.research import public_interpretation as public
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as transport
from scripts import staged_interpretation_20b as prior

ROOT = Path("output/sequence-public-contract-20261213")
STEPS = ("inventory", "initialization", "mechanisms")
# Evaluation probes only. No rewriting is used to recognize a role. Never modify
# the released task and never give both wordings to the model in a request.
PROBES = (
    ("Predict downstream basin depth", "Forecast downstream basin depth"),
    ("through which plasma insulin regulates", "in which plasma insulin controls"),
)
INVENTORY = """Read the task as data. Classify each listed channel by the task.
Return one label for each exact identifier. Use target for an output to generate,
auxiliary for a supplied trajectory that may be used, fixed for a constant
covariate, input_required for each forcing the task says to use, input_forbidden
for a forcing excluded by physical isolation or prohibition, and input_unclear
if no use is specified. A direction to use the supplied inputs covers all
declared external inputs. Headings govern all entries in a list, even if a
description mentions other roles. Do not assign equations or introduce names."""
LABELS = [
    "target",
    "auxiliary",
    "fixed",
    "input_required",
    "input_forbidden",
    "input_unclear",
]


def sections(text: str) -> tuple[str, str]:
    """Select A/B as context for channel and role questions in this pilot."""
    if text.startswith("A. Task specification\n") and "\nB. Available data\n" in text:
        head, sep, tail = text.partition("\nC. Modeling requirements\n")
        if sep and tail.strip():
            return head.strip(), tail
    return text.strip(), ""


def packet(instruction: str, evidence: dict, fields: dict) -> dict:
    """Constrain replies to the specified finite choices."""
    return {
        "messages": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps(evidence, ensure_ascii=False)},
        ],
        "schema": public._object(fields),
    }


def inventory(text: str, rows: list[dict]) -> dict:
    """Give the reader ungrouped channel names, with no manual mappings."""
    names = sorted(n for group in common_prompt._roles(rows).values() for n in group)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate channel")
    return packet(
        INVENTORY,
        {"channels": names, "task": sections(text)[0]},
        {n: public._enum(LABELS) for n in names},
    )


def cases() -> dict:
    """Reuse only the earlier cohort and public input hashes."""
    source = sealed_read(prior.ROOT / "stages.json")
    cases = {}
    originals = set()
    for task, entry in sorted(source["tasks"].items()):
        text, rows = prior._public(entry["release"], entry)
        if entry["prompt"] in originals:
            continue
        originals.add(entry["prompt"])
        cases[task] = (task, text, rows)
        for i, (old, new) in enumerate(PROBES):
            if old in text:
                if text.count(old) != 1:
                    raise ValueError("Ambiguous wording control")
                cases[f"probe-{i}-{task}"] = (task, text.replace(old, new), rows)
    return cases


def stage(root: Path, step: str) -> tuple[dict, dict]:
    """Chain requests to earlier JSON replies and deduplicate identical questions."""
    requests, labels, roster = {}, {}, {}
    context = {}
    for name in STEPS[: STEPS.index(step)]:
        previous, _ = stage(root, name)
        audit = transport.audit(root / name)
        if any(r["status"] in ("pending", "reserved") for r in audit.values()):
            raise ValueError(f"Incomplete replies in {name}")
        replies = transport.responses(root / name)
        context[name] = {
            k: {key: replies.get(label) for key, label in item["calls"].items()}
            for k, item in previous["tasks"].items()
        }
    for key, (original, text, rows) in cases().items():
        history = {s: data[key][s] for s, data in context.items()}
        if step == "inventory":
            questions = {step: inventory(text, rows)}
        elif any(v is None for v in history.values()):
            questions = {}
        else:
            questions = followup(step, text, rows, history)
        calls = {}
        for field, request in questions.items():
            label = labels.setdefault(content_hash(request), f"p{len(labels):02}")
            requests[label] = request
            calls[field] = label
        roster[key] = {
            "calls": calls,
            "reference": original,
            "text": content_hash(text),
        }
    manifest = transport.prepare(root / step, requests)
    index = sealed_write(
        root / step / "index.json",
        {
            "protocol": "sequential-public-1",
            "stage": step,
            "tasks": roster,
            "requests": manifest["sha256"],
            "prior": content_hash(context),
        },
    )
    return index, context


INIT = """Read only the initialization policy. The prior channel classification
is supplied as context. Choose common_hidden if and only if unobserved
initial quantities explicitly share a preparation across runs. This takes
precedence even when observed readings can vary. Choose observed for a measured
initial level with no shared hidden preparation. Otherwise choose causal when
initialization uses available information. Sharing equation parameters alone
does not force identical starting values. If you cannot tell, choose unresolved."""
MECHANISM = """Interpret only the indicated mechanism. Use the earlier channel
inventory and initialization as context. Complete every applicable field.
kind is path for an influence, delayed_path if it must be delayed, or
delayed_removal for delayed regulation of disposal or removal. For a path
give its source in driver and its destination in endpoint.
For delayed_removal give four distinct roles: driver = measured regulator,
stock = measured quantity being depleted, endpoint = measured total removal
rate or latent if the rate is not a target (even if named in prose),
baseline = possible independent or baseline component if supplied. Binding
this auxiliary does not make it mandatory. Choose the most specific kind.
For a transport_source_exchange balance give driver none and endpoint the target.
For nonlinear_feedback_memory with coupling give input and output.
For linked_storage or isolated_storage use the local input and level, and
fill BOTH area and threshold with the corresponding identifiers when available.
Use none for fields that do not apply. Use unresolved for an unclear mechanism.
Do not add an unstated input destination or propose equations."""


def inventory_errors(roles: dict, prediction: dict) -> list[str]:
    """Only check membership in the groups available from the data interface."""
    labels = {
        "targets": ["target"],
        "auxiliaries": ["auxiliary"],
        "fixed_covariates": ["fixed"],
        "external_inputs": LABELS[3:],
    }
    return sorted(
        n
        for k, group in roles.items()
        for n in group
        if prediction.get(n) not in labels[k]
    )


def followup(step: str, text: str, rows: list[dict], history: dict) -> dict:
    """The evidence depends on earlier answers. No evaluation labels enter it."""
    roles = common_prompt._roles(rows)
    head, tail = sections(text)
    previous = history["inventory"]
    body = {"inventory": previous, "task": head}
    mismatches = inventory_errors(roles, previous)
    if mismatches:
        body["column_group_discrepancies"] = {
            n: k for k, group in roles.items() for n in group if n in mismatches
        }
    if step == "initialization":
        if tail:
            body["additional_policy"] = [
                line
                for line in tail.partition("\nD. ")[0].splitlines()
                if "shared" in line.lower() or "initial" in line.lower()
            ]
        modes = ["common_hidden", "causal", "observed", "unresolved"]
        return {step: packet(INIT, body, {"initialization": public._enum(modes)})}
    if step != "mechanisms":
        raise ValueError("Unknown step")
    body.update(history["initialization"])
    fields = public.request(text, rows)["schema"]["properties"]
    result = {}
    for i, clause in enumerate(public.clauses(text), 1):
        key = f"m{i}"
        options = {k: field["enum"] for k, field in fields[key]["properties"].items()}
        evidence = body | {"fields": options, "answer_key": key}
        if clause.strip() != head:
            evidence["which_mechanism"] = clause
        result[key] = packet(MECHANISM, evidence, {key: fields[key]})
    return result


def assemble(text: str, rows: list[dict], history: dict, mechanisms: dict) -> dict:
    """Merge raw choices. Preserve discrepancies even when an obvious repair exists."""
    result = {"history": history, "mechanisms": mechanisms, "reply": {}}
    if (
        any(v is None for v in history.values())
        or any(v is None for v in mechanisms.values())
        or not mechanisms
    ):
        return result | {"status": "invalid"}
    roles = common_prompt._roles(rows)
    names = history["inventory"]
    errors = inventory_errors(roles, names)
    choices = {n: names[n].removeprefix("input_") for n in roles["external_inputs"]}
    reply = {"inputs": choices, **history["initialization"]}
    for key, part in mechanisms.items():
        reply[key] = part[key]
    result.update(inventory_errors=errors, reply=reply)
    if errors:
        return result | {"status": "inventory"}
    try:
        contract = public.compile_reply(text, rows, reply)
    except public.Unsupported as exc:
        return result | {"status": "unsupported", "detail": str(exc)}
    except ValueError as exc:
        return result | {"status": "interpretation", "detail": str(exc)}
    return result | {"status": "executable", "contract": contract}


def freeze(root: Path) -> dict:
    """Seal sequential results before opening independent reviews."""
    index, history = stage(root, "mechanisms")
    usage = {name: transport.audit(root / name) for name in STEPS}
    if any(
        v["status"] in {"pending", "reserved"} for v in usage["mechanisms"].values()
    ):
        raise ValueError("Incomplete mechanism responses")
    replies = transport.responses(root / "mechanisms")
    results = {}
    for key, (_, text, rows) in cases().items():
        parts = {k: data[key][k] for k, data in history.items()}
        mapping = index["tasks"][key]["calls"]
        mechanisms = {m: replies.get(label) for m, label in mapping.items()}
        results[key] = assemble(text, rows, parts, mechanisms)
    return sealed_write(
        root / "frozen.json",
        {"index": index["artifact_sha256"], "usage": usage, "tasks": results},
    )


def review(root: Path) -> dict:
    """Use the same field labels for an original and its rewording."""
    frozen = freeze(root)
    from autoformalism.research import role_constraints
    from scripts import review_interpreted_routes as scoring

    releases = sealed_read(prior.ROOT / "stages.json")["tasks"]
    previous = sealed_read(prior.ROOT / "review.json")["tasks"]
    single = sealed_read(prior.REFERENCE.parent / "scores.json")["tasks"]
    reviewed = {}
    for key, (reference, text, rows) in cases().items():
        item = frozen["tasks"][key]
        packet_path = prior.base.PUBLIC / releases[reference]["release"]
        audit = scoring.audit_reply(packet_path, item["reply"])
        try:
            rule = role_constraints.bind(text, rows)
        except ValueError as exc:
            raw = {"status": "abstain", "detail": str(exc)}
        else:
            raw = scoring.audit_reply(packet_path, rule)
        seq = audit["status"] == "verified" and item.get("inventory_errors") == []
        row = reviewed[key] = {
            "probe": reference != key,
            "label": single[reference]["label"],
            "single": single[reference]["audit"],
            "parallel": previous[reference]["audit"],
            "sequential": audit,
            "exact": seq,
            "rules": raw,
            "compilation": item["status"],
        }
        print(
            row["label"],
            "probe" if row["probe"] else "original",
            item["status"],
            item.get("inventory_errors"),
            audit["reasons"],
            raw["status"],
        )
    return sealed_write(
        root / "review.json", {"frozen": frozen["artifact_sha256"], "tasks": reviewed}
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=[*STEPS, "review"])
    cli.add_argument("--root", type=Path, default=ROOT)
    args = cli.parse_args()
    if args.action == "review":
        review(args.root)
    else:
        index, _ = stage(args.root, args.action)
        print(index["artifact_sha256"], len(index["tasks"]), "prompts")
        print(len(transport.audit(args.root / args.action)), "unique calls")
