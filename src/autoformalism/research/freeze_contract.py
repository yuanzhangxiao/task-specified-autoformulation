"""Read public forecast contracts and distinguish graph evidence from attribution."""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Mapping
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.judging.hybrid import extract_public_requirements
from scripts.public_target_bounds import REVIEWED_NONNEGATIVE

CHANNEL = re.compile(r"^- ([A-Za-z_]\w*)\(t\): (.+?) \[unit: ([^\]]+)\]$", re.M)
COMMON = (
    "Before every run, unobserved initial quantities are reset to the same "
    "reproducible preparation. The initial target reading may vary. Use that "
    "reading, any supplied initial auxiliary readings, and globally shared "
    "initialization parameters; do not fit validation-specific hidden initials."
)
CAUSAL = (
    "Use initial target readings, supplied auxiliary readings and causal "
    "initialization with globally shared parameters estimated on training. "
    "No validation-specific latent initial fitting or unlisted observations "
    "are available."
)
PREPARATIONS = {
    COMMON: "common_hidden_preparation",
    CAUSAL: "shared_causal_initialization",
}


def _domain(description: str, unit: str) -> tuple[str, str]:
    """Preserve signed deviations and record any physical-domain convention."""
    desc = description.casefold()
    if re.search(r"\bnon[- ]?negative\b", desc):
        return "nonnegative", "explicit public channel description"
    if re.search(r"\b(signed|difference|deviation|change|net)\b", desc):
        return "unspecified", "no applicable declared bound"
    if desc in REVIEWED_NONNEGATIVE:
        return "nonnegative", REVIEWED_NONNEGATIVE[desc]
    if "temperature" in desc and unit == "K":
        return "positive", "absolute temperature in kelvin (forecast convention)"
    if desc.endswith(" concentration") or desc == "concentration":
        return "nonnegative", "absolute concentration (forecast convention)"
    return "unspecified", "no applicable declared bound"


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


def _resolve(phrase: str, names: list[str], descriptions: dict) -> str | None:
    """Resolve explicit symbols or an unambiguous public noun phrase."""
    explicit = [
        name
        for name in names
        if re.search(rf"(?<!\w){re.escape(name)}(?:\(t\))?(?!\w)", phrase)
    ]
    if explicit:
        return explicit[0] if len(explicit) == 1 else None
    words = _words(phrase)
    if "timing" in words and "amount" in words:
        # Public timing/amount clauses name the scheduled driver before "timing".
        i = words.index("timing")
        if i:
            words = [words[i - 1]]
    words = [w for w in words if w not in {"the", "a", "an", "observed", "supplied"}]
    if not words:
        return None
    normalized = " ".join(words)
    matched = []
    for name in names:
        label = _words(descriptions[name].split(",")[0])
        # An absolute concentration can be referred to by its analyte.
        analyte = label[:-1] if label[-1:] == ["concentration"] else []
        if (
            re.search(rf"\b{re.escape(normalized)}\b", " ".join(label))
            or re.search(rf"\b{re.escape(normalized)}\b", " ".join(_words(name)))
            or (analyte and words[-len(analyte) :] == analyte)
        ):
            matched.append(name)
    return matched[0] if len(matched) == 1 else None


def _paths(requirements: list[dict], contract: dict) -> list[dict]:
    """Bind two explicit pathway clauses, leaving unknown language unresolved."""
    result = []
    targets = contract["targets"]
    names = targets + contract["external_inputs"] + contract["auxiliaries"]
    for row in requirements:
        text = row["text"]
        m = re.fullmatch(
            r"a (causal|delayed [\w -]+) pathway through which (.+?) "
            r"(?:contributes? to|regulates) (.+)",
            text,
            re.I,
        )
        if not m:
            continue
        kind = "delayed_path" if m[1].lower().startswith("delayed") else "path"
        source = _resolve(m[2], names, contract["descriptions"])
        target = _resolve(m[3], targets, contract["descriptions"])
        if source and target and source != target:
            result.append(
                {
                    "requirement_id": row["id"],
                    "source": source,
                    "target": target,
                    "kind": kind,
                }
            )
    return result


def load_contract(packet: Path) -> dict:
    """Verify channel roles, preparation and mechanism statements before any fit."""
    spec = read_seal(packet / "specification.json")
    prompt = (packet / "proposer_prompt.txt").read_text()
    if prompt.strip() != spec["public_prompt"].strip():
        raise ValueError("Public specification and proposer prompt differ")
    if (
        spec["protocol"] != "phase-c-development-2"
        or spec["input_contract"] != "continuous-rates-1"
        or spec["fixed_covariates"]
        or spec["preparation_contract"] not in PREPARATIONS
        or spec["test_released"] is not False
    ):
        raise ValueError("Unsupported release, forcing or preparation contract")
    fields = ("targets", "external_inputs", "auxiliaries")
    roles = {k: list(spec[k]) for k in fields}
    names = [n for fields in roles.values() for n in fields]
    channels = CHANNEL.findall(prompt)
    if (
        not roles["targets"]
        or len(names) != len(set(names))
        or sorted(name for name, _, _ in channels) != sorted(names)
    ):
        raise ValueError("Public channel names, roles or units differ")
    descriptions = {name: desc for name, desc, _ in channels}
    units = {name: unit for name, _, unit in channels}
    registry = extract_public_requirements(prompt)
    requirements = [
        {"id": r.requirement_id, "text": r.text} for r in registry.requirements
    ]
    if not requirements:
        raise ValueError("Unsupported public mechanism section")
    domains = {n: _domain(descriptions[n], units[n]) for n in roles["targets"]}
    contract = {
        **roles,
        "benchmark_id": spec["benchmark_id"],
        "units": units,
        "descriptions": descriptions,
        "input_contract": spec["input_contract"],
        "preparation_contract": spec["preparation_contract"],
        "initialization_mode": PREPARATIONS[spec["preparation_contract"]],
        "mechanisms": [r["text"] for r in requirements],
        "requirements": requirements,
        "target_domains": {n: r[0] for n, r in domains.items()},
        "domain_evidence": {n: r[1] for n, r in domains.items()},
    }
    contract["required_paths"] = _paths(requirements, contract)
    return contract


def load_events(packet: Path, split: str, contract: dict) -> dict[str, dict]:
    """Read one named development partition, validating roles before merging them."""
    if split not in ("train", "val"):
        raise ValueError("Only public train and val partitions are supported")
    partition = read_seal(packet / f"{split}.json")
    if partition["name"] != split:
        raise ValueError("Public partition name differs")
    rows = {}
    for row in partition["rows"]:
        name = row["trajectory_id"]
        if not name.startswith(split + "_") or name in rows or row["fixed_covariates"]:
            raise ValueError("Invalid event identity or fixed covariates")
        t = np.asarray(row["time"], dtype=float)
        if (
            t.ndim != 1
            or len(t) < 2
            or not np.all(np.isfinite(t))
            or not np.all(np.diff(t) > 0)
        ):
            raise ValueError("Invalid event time grid")
        for role in ("targets", "external_inputs", "auxiliaries"):
            if set(row[role]) != set(contract[role]):
                raise ValueError(f"Event {role} differs from public channel roles")
            for v in row[role].values():
                y = np.asarray(v, dtype=float)
                if y.shape != t.shape or not np.all(np.isfinite(y)):
                    raise ValueError("Invalid or incomplete sampled trajectory")
        rows[name] = {
            "id": name,
            "time": row["time"],
            "targets": row["targets"],
            "supplied": row["external_inputs"] | row["auxiliaries"],
        }
    if not rows:
        raise ValueError("Empty public partition")
    return rows


def forecast_inputs(row: dict, contract: dict) -> dict:
    """Project a complete event to initial readings and allowed supplied signals."""
    if set(row["supplied"]) != set(
        contract["external_inputs"] + contract["auxiliaries"]
    ) or set(row["targets"]) != set(contract["targets"]):
        raise ValueError("Invalid forecast roles")
    return {
        "time": row["time"],
        "initial": {n: row["targets"][n][0] for n in contract["targets"]},
        "supplied": row["supplied"],
    }


def _witness(rhs: dict, source: str, target: str, memory: set[str]) -> list[str]:
    """Find a causal walk, including memories reached through a feedback loop."""
    queue = deque([([source], False)])
    seen = {(source, False)}
    intermediates = memory - {source, target}
    while queue:
        path, crossed = queue.popleft()
        for end in sorted(rhs):
            if path[-1] not in rhs[end]:
                continue
            via = crossed or end in intermediates
            step = [*path, end]
            if end == target and (not memory or via):
                return step
            if (end, via) not in seen:
                queue.append((step, via))
                seen.add((end, via))
    return []


def audit_structure(contract: dict, description: Mapping) -> dict:
    """Audit RHS closure and provable path failures independently of interpretation."""
    rhs = description["rhs_sources"]
    latent = set(description["latent_states"])
    targets = set(contract["targets"])
    supplied = set(contract["external_inputs"] + contract["auxiliaries"])
    generated = targets | latent
    failures = []
    if set(rhs) != generated or generated & supplied or targets & latent:
        failures.append("generated_quantity_inventory")
    kinds = description["target_kinds"]
    if set(kinds) != targets or set(kinds.values()) - {"differential", "algebraic"}:
        failures.append("target_role_inventory")
    if any(x not in supplied | generated for sources in rhs.values() for x in sources):
        failures.append("unknown_rhs_source")
    algebraic = {n for n, kind in kinds.items() if kind == "algebraic"}
    try:
        tuple(
            TopologicalSorter(
                {n: algebraic & set(rhs.get(n, [])) for n in algebraic}
            ).static_order()
        )
    except CycleError:
        failures.append("algebraic_cycle")
    if "initial_dependencies" in description:
        allowed_initial = targets | supplied
        init = description["initial_dependencies"]
        if not latent <= set(init) or any(
            name not in allowed_initial for sources in init.values() for name in sources
        ):
            failures.append("unsupported_initialization")
        if contract["initialization_mode"] == "common_hidden_preparation" and any(
            init.get(n) for n in latent
        ):
            failures.append("different_hidden_preparation")
    graph_valid = not failures
    claims = []
    for requirement in contract["requirements"]:
        evidence = []
        for rule in contract["required_paths"]:
            if rule["requirement_id"] != requirement["id"]:
                continue
            source, target = rule["source"], rule["target"]
            witness = _witness(rhs, source, target, set())
            status = "path_present" if witness else "missing_required_path"
            if witness and rule["kind"] == "delayed_path":
                dynamics = latent | {
                    n
                    for n, k in description["target_kinds"].items()
                    if k == "differential"
                }
                through = _witness(rhs, source, target, dynamics) if dynamics else []
                if through:
                    status, witness = "dynamic_intermediate_present", through
                elif target in dynamics:
                    status = "target_integrates_driver"
                else:
                    status = "missing_dynamic_path"
            if status.startswith("missing"):
                failures.append(f"{requirement['id']}: {status}")
            evidence.append(rule | {"witness": witness, "status": status})
        claims.append(
            requirement
            | {
                "path_evidence": evidence,
                "assessment": "contradicted"
                if any(e["status"].startswith("missing") for e in evidence)
                else "scientific_attribution_unresolved",
            }
        )
    return {
        "valid": not failures,
        "graph_valid": graph_valid,
        "violations": failures,
        "mechanism_status": (
            "contradicted"
            if any(c["assessment"] == "contradicted" for c in claims)
            else "scientific_attribution_unresolved"
        ),
        "mechanisms": claims,
    }
