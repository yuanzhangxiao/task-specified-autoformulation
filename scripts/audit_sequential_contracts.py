"""Replay frozen 20B readings. No calls, model fitting, or evaluation inputs here."""

from __future__ import annotations

import argparse
import copy
import math
import re
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import common_prompt, role_constraints
from autoformalism.research import public_interpretation as public
from autoformalism.research.prompt_only_contract import _USE
from autoformalism.staged_topology import content_hash
from scripts import sequence_public_contract as seq

ROOT = Path("output/interpretation-analysis-20261213")
CAUSAL = "a causal initialization from available information"
_COMMON = re.compile(
    r"unobserved initial quantities are (?:shared across runs|reset to the same "
    r"reproducible preparation)",
    re.I,
)
_INPUT_CONFLICT = re.compile(
    r"\b(do not use|must not use|ignore|omit|exclude|except|optional)\b"
    r"[^.\n]*(?:input|\(t\))|\binputs? (?:are|is) optional\b",
    re.I,
)


def evidence(text: str, rows: list[dict]) -> dict:
    """Keep data availability distinct from restrictions on hidden quantities."""
    roles = common_prompt._roles(rows)
    compact = " ".join(text.split())
    if _INPUT_CONFLICT.search(compact):
        raise ValueError("Check for an exception to the input rule")
    if re.search(
        r"\b(?:noncausal|acausal|non-causal)\b|"
        r"\b(?:no|without|not|never)\s+(?:a\s+)?causal initialization|"
        r"\b(?:allow|use) future observations",
        compact,
        re.I,
    ):
        raise ValueError("Unresolved initialization exception")
    use = _USE.findall(text)
    common = _COMMON.search(compact)
    causal = CAUSAL in compact
    observed = re.search(
        r"(?:target's|target|measured) initial (?:reading|level) is available",
        compact,
        re.I,
    )
    observed_starts = [
        name
        for name in roles["targets"]
        if all(
            r["time"]
            and r["time"][0] == 0
            and r["targets"][name]
            and math.isfinite(r["targets"][name][0])
            for r in rows
        )
    ]
    restriction = re.search(
        r"do not fit validation-specific hidden initials|"
        r"validation-specific initial-state fitting is forbidden",
        compact,
        re.I,
    )
    return {
        "training_targets_with_t0": observed_starts,
        "explicit_initial_reading": observed[0] if observed else None,
        "causal_initialization": CAUSAL if causal else None,
        "common_hidden_preparation": common[0] if common else None,
        "held_out_restriction": restriction[0] if restriction else None,
        "input_use_clause": use[0] if len(use) == 1 else None,
        "external_inputs": roles["external_inputs"],
        "relationships": public.clauses(text),
    }


def _compile(text: str, rows: list[dict], answer: dict) -> dict:
    try:
        result = public.compile_reply(text, rows, answer)
    except public.Unsupported as exc:
        return {"status": "unsupported", "detail": str(exc)}
    except ValueError as exc:
        return {"status": "unresolved", "detail": str(exc)}
    return {"status": "executable", "contract": result}


def _record(answer: dict, result: dict) -> dict:
    """Expose the constructor's extra restrictions separately from the public text."""
    contract = result.get("contract", {})
    desc = contract.get("descriptions", {})
    restrictions = [
        p
        for p in contract.get("required_paths", [])
        if p["source"] in contract["auxiliaries"]
    ]
    inferred = [
        n
        for n, domain in contract.get("target_domains", {}).items()
        if n in desc
        and domain == "nonnegative"
        and not re.search("non[- ]?negative", desc[n], re.I)
    ]
    return {
        "reply": copy.deepcopy(answer),
        **result,
        "family_assumptions": contract.get("assumptions", []),
        "family_auxiliary_paths": restrictions,
        "inferred_nonnegative": inferred,
    }


def policy(text: str, rows: list[dict], raw: dict, facts: dict) -> tuple[dict, list]:
    """Resolve interface fields only. Preserve choices about scientific relations."""
    changed = copy.deepcopy(raw)
    edits = []

    def set_field(container: dict, field: str, value: str, reason: str) -> None:
        if container[field] != value:
            edits.append(
                {"field": field, "was": container[field], "now": value, "basis": reason}
            )
            container[field] = value

    if facts["input_use_clause"]:
        for key in facts["external_inputs"]:
            if changed["inputs"][key] == "unclear":
                set_field(
                    changed["inputs"],
                    key,
                    "required",
                    "Apply the shared input-use convention. Destination open.",
                )
    if (
        facts["causal_initialization"]
        and not facts["common_hidden_preparation"]
        and changed["initialization"] == "observed"
        and facts["training_targets_with_t0"]
    ):
        set_field(
            changed,
            "initialization",
            "causal",
            "Recorded target initials and causal latent initialization coexist.",
        )
    for key, relation in list(changed.items()):
        if not key.startswith("m") or relation.get("kind") != "isolated_storage":
            continue
        if relation["stock"] == "none":
            continue
        if relation["stock"] != relation["endpoint"]:
            raise ValueError("Storage assignment conflicts with endpoint")
        left = _compile(text, rows, changed)
        set_field(relation, "stock", "none", "Duplicate of the same measured level.")
        right = _compile(text, rows, changed)
        if left["status"] != "executable" or right != left:
            raise ValueError("No proof that redundant stock is immaterial")
    return changed, edits


def refine(answer: dict, rule: dict) -> tuple[dict, list]:
    """An optional, separate arm. Specialize only a compatible delayed influence."""
    changed = copy.deepcopy(answer)
    edits = []
    for key, coarse in answer.items():
        if not key.startswith("m") or coarse.get("kind") != "delayed_path":
            continue
        specific = rule.get(key, {})
        if specific.get("kind") != "delayed_removal":
            continue
        if (
            coarse["endpoint"] != "latent"
            or coarse["driver"] == "none"
            or any(
                v not in ("none", specific.get(k))
                for k, v in coarse.items()
                if k != "kind"
            )
        ):
            continue
        changed[key] = specific
        edits.append(
            {
                "field": key,
                "was": coarse,
                "now": specific,
                "basis": "Unique typed removal reading of the same delayed "
                "relation. Same regulator and unmeasured endpoint.",
            }
        )
    return changed, edits


def replay(text: str, rows: list[dict], case: dict) -> dict:
    """Keep originals, normalized records and semantic refinements distinct."""
    entry = {"original": case["reply"], "edits": [], "specializations": []}
    try:
        facts = entry["evidence"] = evidence(text, rows)
        try:
            rule = role_constraints.bind(text, rows)
        except ValueError:
            rule = {}
        entry["rules"] = rule
        if case.get("inventory_errors") != []:
            raise ValueError("Unresolved inventory discrepancy")
        raw = case["reply"]
        if not raw:
            raise ValueError("Empty reading")
        checked, entry["edits"] = policy(text, rows, raw, facts)
        entry["policy"] = _record(checked, _compile(text, rows, checked))
        refined, entry["specializations"] = refine(checked, rule)
        entry["hybrid"] = _record(refined, _compile(text, rows, refined))
    except ValueError as exc:
        entry["abstention"] = str(exc)
    return entry


def freeze(root: Path) -> dict:
    """Consume verified provider choices without exposing reviewer answers."""
    cached = seq.freeze(seq.ROOT)
    results = {}
    for key, (reference, text, rows) in seq.cases().items():
        case = cached["tasks"][key]
        results[key] = {
            "reference": reference,
            "prompt": content_hash(text),
            "raw_status": case["status"],
            **replay(text, rows, case),
        }
    return sealed_write(
        root / "decisions.json",
        {
            "source": cached["artifact_sha256"],
            "tasks": results,
            "protocol": "public-evidence-replay-1",
        },
    )


def _meaning(contract: dict) -> dict:
    """Keep every field that enters the search. Ignore explanatory notes only."""
    return {k: v for k, v in contract.items() if k != "assumptions"}


def control(root: Path) -> dict:
    """Apply the same policy to the earlier readers on matching original texts."""
    one = seq.prior.REFERENCE.parent
    index = sealed_read(one / "index.json")
    single = seq.transport.responses(one)
    parallel = seq.prior.freeze(seq.prior.ROOT)
    records = {}
    for key, (ref, text, rows) in seq.cases().items():
        if key != ref:
            continue
        label = index["tasks"][ref]["interpretation"]
        requests = seq.transport.worker.load_manifest(one)
        if (
            requests["requests"][label]["messages"]
            != public.request(text, rows)["messages"]
        ):
            raise ValueError("Unmatched earlier request")
        records[key] = {
            name: replay(text, rows, {"inventory_errors": [], "reply": answer})
            for name, answer in (
                ("single", single[label]),
                ("parallel", parallel["tasks"][ref]["reply"]),
            )
        }
    return sealed_write(root / "earlier.json", {"tasks": records})


def score(root: Path) -> dict:
    """Compare frozen contracts with prior labels and training inputs only now."""
    decisions = freeze(root)
    controls = control(root)
    from scripts import review_interpreted_routes as audit
    from scripts import run_role_constraints as previous

    old = sealed_read(previous.ROOT / "plan.json")["settings"]
    before = sealed_read(seq.ROOT / "review.json")
    if decisions["source"] != before["frozen"]:
        raise ValueError("Earlier answers changed")
    results = {}
    for key, entry in decisions["tasks"].items():
        task = entry["reference"]
        packet = seq.prior.base.PUBLIC / old["releases"][task]
        prior = before["tasks"][key]
        row = results[key] = {
            "label": prior["label"],
            "probe": prior["probe"],
            "original": prior["exact"],
            "raw_status": entry["raw_status"],
        }
        if (
            not row["probe"]
            and content_hash((packet / "proposer_prompt.txt").read_text())
            != entry["prompt"]
        ):
            raise ValueError("Unmatched text")
        for reader, record in controls["tasks"].get(key, {}).items():
            row[reader] = {}
            for variant in ("policy", "hybrid"):
                arm_record = record.get(variant, {})
                checks = audit.audit_reply(packet, arm_record.get("reply", {}))
                row[reader][variant] = {
                    "exact": checks["status"] == "verified",
                    "status": arm_record.get("status", "abstained"),
                }
        for arm in ["policy", "hybrid"]:
            item = entry.get(arm, {})
            compare = audit.audit_reply(packet, item.get("reply", {}))
            same = None
            if task in old["inputs"] and "contract" in item and not row["probe"]:
                reference = old["inputs"][task]["contract"]
                same = _meaning(reference) == _meaning(item["contract"])
            row[arm] = {
                "exact": compare["status"] == "verified",
                "differences": compare["reasons"],
                "status": item.get("status", "abstained"),
                "matches_previous_contract": same,
            }
    return sealed_write(
        root / "comparison.json",
        {
            "decisions": decisions["artifact_sha256"],
            "earlier": controls["artifact_sha256"],
            "tasks": results,
            "previous_training_guards": old["repair"],
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    args = cli.parse_args()
    result = score(args.root)
    for item in result["tasks"].values():
        print(
            item["label"],
            "probe" if item["probe"] else "original",
            item["raw_status"],
            *(item[a]["status"] for a in ("policy", "hybrid")),
            item["policy"]["exact"],
            item["hybrid"]["exact"],
            item["hybrid"]["matches_previous_contract"],
        )
