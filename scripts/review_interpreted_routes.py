"""Post-selection audit of effective equations against independent public rubrics.

These bindings are never used to interpret prompts or rank candidate models.
A verified result covers the listed finite predicates only.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.judging.hybrid import extract_public_requirements
from autoformalism.rebuttal import basin_algebra as algebra
from autoformalism.rebuttal import basin_equation_checks as storage
from autoformalism.rebuttal.mechanisms import MechanismEvaluationSpec
from autoformalism.research import staged_fitted_direction as gains
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.basin_construction_assessment import (
    COUPLED_QUOTES,
    ISOLATION_QUOTE,
    LOCAL_QUOTE,
)
from autoformalism.research.freeze_contract import CAUSAL, CHANNEL, audit_structure
from autoformalism.research.pathway_freeze_candidates import _brief
from autoformalism.research.pathway_public_contract import CONFIGS
from autoformalism.research.phase_c_inputs import rename_channels
from autoformalism.research.preproposal_observed_gate import check_bound_memories
from autoformalism.staged_topology import content_hash
from autoformalism.targets import PublicTargetContract
from scripts import review_public_routes as prior


def _archive(packet: Path, prompt: str) -> tuple[str, list]:
    """Match every public clause to its reviewed requirement in prompt order."""
    name = (
        packet.name.removesuffix("_rates_v1")
        .removesuffix("_reset_v1")
        .replace("phase_c_", "phase_b_", 1)
    )
    mechanisms = MechanismEvaluationSpec.model_validate_json(
        (CONFIGS / "mechanism_eval/phase_b_v1/specs" / f"{name}.json").read_bytes()
    )
    statements = [
        r.text.rstrip(".") for r in extract_public_requirements(prompt).requirements
    ]
    rules = {
        r.public_requirement.rstrip("."): r for r in mechanisms.required_mechanisms
    }
    if (
        mechanisms.benchmark_id != name
        or mechanisms.source != "public_prompt"
        or len(rules) != len(mechanisms.required_mechanisms)
        or not rules
        or sorted(statements) != sorted(rules)
    ):
        raise ValueError("Unsupported profile or changed mechanism clauses")
    return name, [rules[s] for s in statements]


def _unsigned(packet: Path, public: dict, prompt: str) -> dict:
    """Load independent dynamic and instantaneous roles for unitless pathways."""
    name, rules = _archive(packet, prompt)
    targets = PublicTargetContract.model_validate_json(
        (CONFIGS / "target_eval/phase_b_v2/specs" / f"{name}.json").read_bytes()
    )
    if (
        targets.benchmark_id != name
        or public["preparation_contract"] != CAUSAL
        or {t.target_channel for t in targets.targets} != set(public["targets"])
        or any(t.required_dependencies for t in targets.targets)
        or any(
            t.representation_requirement and t.representation_requirement not in prompt
            for t in targets.targets
        )
    ):
        raise ValueError("Unsupported profile or changed declarations")
    paths = []
    for rule in rules:
        if (
            rule.required_sign != "unspecified"
            or len(rule.required_targets) != 1
            or len(rule.required_drivers) != 1
            or rule.required_targets[0] not in public["targets"]
            or rule.required_drivers[0]
            not in public["external_inputs"] + public["targets"]
        ):
            raise ValueError("No compatible one-to-one unsigned path profile")
        paths.append(
            {
                "requirement_id": rule.id,
                "source": rule.required_drivers[0],
                "target": rule.required_targets[0],
                "kind": "delayed_path" if rule.requires_dynamic_memory else "path",
            }
        )
    kinds = {"dynamic_state": "differential", "instantaneous_process": "algebraic"}
    return {
        **{k: public[k] for k in ("targets", "external_inputs", "auxiliaries")},
        "reviewed_profile": name,
        "initialization_mode": "shared_causal_initialization",
        "requirements": [{"id": r.id, "text": r.public_requirement} for r in rules],
        "required_paths": paths,
        "expected_types": {
            t.target_channel: kinds[t.expected_representation]
            for t in targets.targets
            if t.expected_representation in kinds
        },
        "directions": [],
    }


def _disconnected(prompt: str, rows: list, spec: dict, fit: dict) -> dict:
    """Apply archived downstream predicates to each public training survey."""
    if not all(q in " ".join(prompt.split()) for q in (LOCAL_QUOTE, ISOLATION_QUOTE)):
        raise ValueError("No reviewed independent storage profile")
    target = "h_down"
    expected = {"area_down", "inflow_down", "crest_down", target}
    graph = spec["graph"]
    reasons = []
    if (
        set(rows[0].targets) != {target}
        or graph["variable_types"] != {target: "differential"}
        or graph["initializers"][target]
        != {"mode": "observed_initial", "channel": target}
        or set(fit["effective_sources"][target]) != expected
    ):
        reasons.append(
            "Missing local role, nonlocal dependence or changed initialization"
        )
        return {"profile": "reviewed local balance", "reasons": reasons}
    params = fit["parameters"]
    rhs = algebra.expanded(spec["formula"]["equations"][target], {})
    poly = algebra.formal(rhs)
    surveys = [s.covariates for s in rows]
    findings = [
        storage._input_check(poly, target, "inflow_down", "area_down", surveys, params),
        *storage._outlet(rhs, poly, target, None, surveys, params, [target]),
    ]
    return {
        "profile": "reviewed local balance",
        "checks": {f["code"]: f["status"] for f in findings},
        "reasons": [f["code"] for f in findings if f["status"] != "pass"],
        "limitations": [
            "Threshold probes cover the surveyed crests and sampled levels."
        ],
    }


def _baseline(public: dict, prompt: str) -> str:
    """Read a unique listed independent or baseline removal component."""
    components = [
        x
        for x in re.findall(
            r"^- (\w+)\(t\): [^\n]*(?:independent contribution|baseline-removal)",
            prompt,
            re.M,
        )
        if x in public["auxiliaries"]
    ]
    if len(components) != 1:
        raise ValueError("No unique baseline role")
    return components[0]


def _hidden_role(profile: dict, prompt: str) -> dict | None:
    """Distinguish unmeasured removal from a separately observed rate."""
    primary = set(re.findall(r"^- (\w+)\(t\): primary nonnegative\b", prompt, re.M))
    for rule in profile["required_paths"]:
        if (
            rule["kind"] == "delayed_path"
            and rule["source"] in profile["targets"]
            and rule["target"] in primary
        ):
            (text,) = [
                q["text"]
                for q in profile["requirements"]
                if q["id"] == rule["requirement_id"]
            ]
            if not re.search(r"\b(removal|disposal)\b", text):
                continue
            names = set(re.findall(r"\b(\w+)\(t\)", text)) - set(profile["targets"])
            if len(names) > 1:
                raise ValueError("No unique hidden rate and baseline role")
            return rule | {
                "named": next(iter(names), None),
                "baseline": _baseline(profile, prompt),
            }
    return None


def _bindings(profile: dict, contract: dict, spec: dict, hidden: dict | None) -> list:
    """Map memory assignments by endpoints and recheck their realized paths."""
    mapped = []
    submitted = spec["evidence"].get("assignments", [])
    for rule in profile["required_paths"]:
        if rule["kind"] != "delayed_path":
            continue
        allowed = {rule["target"]}
        if hidden and hidden["requirement_id"] == rule["requirement_id"]:
            allowed.add(hidden["rate"])
        candidates = {
            r["requirement_id"]
            for r in contract["required_paths"]
            if r["kind"] == "delayed_path"
            and r["source"] == rule["source"]
            and r["target"] in allowed
        }
        matches = [s for s in submitted if s["requirement_id"] in candidates]
        if len(matches) != 1 or not matches[0]["memory_states"]:
            raise ValueError("Missing or ambiguous required memory assignment")
        mapped.append(matches[0] | {"requirement_id": rule["requirement_id"]})
    return mapped


def _removal_check(role: dict, system, memories: list, spec: dict, fit: dict) -> dict:
    """Test a generated removal at fitted coefficients with storage held fixed."""
    x, y, rate = role["source"], role["target"], role["rate"]
    equations = spec["formula"]["equations"]
    terms = algebra.formal(algebra.expanded(equations[rate], {}))
    removal = algebra.coefficient(terms, role["baseline"])
    effect = algebra.coefficient(
        algebra.formal(algebra.expanded(equations[y], {})), rate
    )
    reasons = []
    if removal != {(): 1}:
        reasons.append("Missing additive baseline component")
    if not effect or algebra.symbols(effect) - fit["parameters"].keys():
        raise ValueError("Unresolved removal coefficient in the primary balance")
    sink = algebra.number(effect, fit["parameters"])
    if not np.isfinite(sink) or sink >= 0:
        reasons.append("Removal does not reduce the stored quantity")
    # Construct the leading perturbation of the *balance rate*, clamping
    # the regulator and the storage level. Each path must cross a bound memory.
    i, j = system.states.index(x), system.states.index(y)
    free = [k for k in range(len(system.states)) if k not in {i, j}]
    active = {free.index(system.states.index(n)) for n in memories}
    a = system.a
    balance = gains._first_gain(a[free, free], a[free, i], a[j, free], a[j, i], active)
    q = system.targets.index(rate)
    induced = gains._first_gain(
        a[free, free], a[free, i], system.c[q, free], system.c[q, i], active
    )
    if not balance.gain or not induced.gain:
        reasons.append("Unresolved delayed contribution through removal")
    elif balance.gain * induced.gain >= 0:
        reasons.append("Delayed balance response inconsistent with removal")
    return {
        "rate": rate,
        "storage": y,
        "baseline": role["baseline"],
        "removal_coefficient": sink,
        "delayed_rate_gain": induced.gain,
        "delayed_balance_gain": balance.gain,
        "reasons": reasons,
    }


def _assess(
    profile: dict,
    contract: dict,
    spec: dict,
    fit: dict,
    rows: list,
    hidden: dict | None,
) -> dict:
    """Review pathways from fitted coefficients even when a driver is a target."""
    edges = fit["effective_sources"]
    graph = spec["graph"]
    types = graph["variable_types"]
    targets = set(profile["targets"])
    latent = types.keys() - targets
    if hidden:
        inferred = [
            n
            for n in latent
            if types[n] == "algebraic"
            and n in edges[hidden["target"]]
            and hidden["baseline"] in edges[n]
        ]
        if len(inferred) != 1 or (hidden["named"] and inferred[0] != hidden["named"]):
            return {"reasons": ["No unique generated removal in the primary equation"]}
        hidden = hidden | {"rate": inferred[0]}
    paths = audit_structure(
        profile,
        {
            "rhs_sources": edges,
            "latent_states": sorted(latent),
            "target_kinds": {n: types[n] for n in targets},
            "initial_dependencies": {
                n: graph["initializers"].get(n, {}).get("public_initials", [])
                for n in latent
            },
        },
    )
    reasons = list(paths["violations"])
    for name, role in profile.get("expected_types", {}).items():
        if types[name] != role:
            reasons.append(f"Public target {name} must be {role}")
    result = {
        "profile": profile["reviewed_profile"],
        "review_sha256": content_hash(profile),
        "reviewed_paths": profile["required_paths"],
        "fitted_paths": paths,
        "reasons": reasons,
        "limitations": [
            "Effective routes and local gains do not identify physical causes."
        ],
    }
    if reasons:
        return result
    try:
        bindings = _bindings(profile, contract, spec, hidden)
        check_bound_memories(
            edges, set(graph["initializers"]), _brief(profile)[1], bindings
        )
    except ValueError as exc:
        reasons.append(str(exc))
        return result
    memories = {r["requirement_id"]: r["memory_states"] for r in bindings}
    outputs = sorted(targets) + ([hidden["rate"]] if hidden else [])
    system = gains._Linearization(graph, spec["formula"], fit, outputs)
    scales = gains._scales(rows)
    dt = min(float(np.median(np.diff(s.time))) for s in rows)
    signs = {r["id"]: r["expected_sign"] for r in profile["directions"]}
    result["signed_checks"] = sorted(signs)
    if hidden:
        rid = hidden["requirement_id"]
        evidence = _removal_check(hidden, system, memories[rid], spec, fit)
        result["removal"] = evidence
        reasons.extend(evidence["reasons"])
        signed = signs.get(rid, 0)
        if signed and signed * (evidence["delayed_balance_gain"] or 0.0) <= 0:
            reasons.append("Wrong or unresolved local sign in the clamped balance")
        result["limitations"].append(
            "Negative balance sensitivity alone cannot establish actual disposal."
        )
    result["local_response"] = {}
    for rule in profile["required_paths"]:
        rid, x, y = rule["requirement_id"], rule["source"], rule["target"]
        bound = memories.get(rid, [])
        response = system.transfer(x, y, bound)
        info = gains._measured(response, scales[x] / scales[y], dt)
        result["local_response"][rid] = info | {"states": bound}
        value = info["scaled_gain"]
        if bound or rid in signs:
            if value is None or abs(value) <= gains.DETECTION:
                reasons.append(f"Unresolved local sensitivity for {rid}")
            elif rid in signs and signs[rid] * value <= 0:
                reasons.append(f"Wrong local sign for {rid}")
    return result


def audit(
    packet: Path, contract: dict, spec: dict, fit: dict, train: list[dict]
) -> dict:
    """Audit a sealed selection. Missing profiles stay unresolved."""
    rows = solver._rows(train, "train")
    public = read_seal(packet / "specification.json")
    prompt = (packet / "proposer_prompt.txt").read_text()
    row = rows[0]
    roles = {
        "auxiliaries": row.auxiliaries,
        "external_inputs": row.inputs,
        "targets": row.targets,
        "fixed_covariates": row.covariates,
    }
    if (
        public["benchmark_id"] != packet.name
        or public["protocol"] != "phase-c-development-2"
        or public["test_released"] is not False
        or public["public_prompt"].strip() != prompt.strip()
        or any(
            set(public[k]) != set(v) or set(contract[k]) != set(v)
            for k, v in roles.items()
        )
    ):
        raise ValueError("Inconsistent public review inputs")
    graph = spec["graph"]
    formula = solver.validate_formula(graph, spec["formula"])
    params = fit["parameters"]
    if (
        fit["status"] != "fitted"
        or params.keys() != formula["parameters"].keys()
        or not all(np.isfinite(p) for p in params.values())
        or fit["graph_sha256"] != content_hash(graph)
        or fit["formula_sha256"] != content_hash(formula)
        or solver._effective_sources(graph, formula, params) != fit["effective_sources"]
    ):
        raise ValueError("Frozen parameter vector or fitted dependencies differ")
    try:
        if row.covariates:
            if ISOLATION_QUOTE not in " ".join(prompt.split()):
                return prior.audit(packet, contract, spec, fit, train)
            result = _disconnected(prompt, rows, spec, fit)
        else:
            unsigned = (
                not CHANNEL.search(prompt) and public["preparation_contract"] == CAUSAL
            )
            profile = (
                _unsigned(packet, public, prompt)
                if unsigned
                else prior._profile(packet, public, prompt)
            )
            if any("nonlinear feedback" in r["text"] for r in profile["requirements"]):
                raise ValueError("A memory path alone cannot verify nonlinear feedback")
            hidden = _hidden_role(profile, prompt)
            if not unsigned and not hidden:
                return prior.audit(packet, contract, spec, fit, train)
            result = _assess(profile, contract, spec, fit, rows, hidden)
    except (FileNotFoundError, ValueError) as exc:
        return {"status": "unavailable", "reasons": [], "limitations": [str(exc)]}
    return result | {"status": "failed" if result["reasons"] else "verified"}


def _expected(packet: Path, public: dict, prompt: str) -> dict:
    """Project archived endpoint obligations into the interpretation vocabulary."""
    inputs = dict.fromkeys(public["external_inputs"], "required")
    blank = {"driver": "none", "stock": "none", "baseline": "none"}
    if public["fixed_covariates"]:
        normalized = " ".join(prompt.split())
        isolated = ISOLATION_QUOTE in normalized
        quotes = (ISOLATION_QUOTE, LOCAL_QUOTE) if isolated else COUPLED_QUOTES
        if not all(q in normalized for q in quotes):
            raise ValueError("No reviewed storage statements")
        if isolated:
            inputs["inflow_up"] = "forbidden"
        return {
            "initialization": "observed",
            "inputs": inputs,
            "m1": blank
            | {
                "kind": "isolated_storage" if isolated else "linked_storage",
                "driver": "inflow_down",
                "endpoint": "h_down",
                "area": "area_down",
                "threshold": "crest_down",
            },
        }
    _, rules = _archive(packet, prompt)
    prep = public["preparation_contract"]
    if prep == CAUSAL:
        init = "causal"
    elif prep in prompt and (
        "shared across runs" in prep or "same reproducible" in prep
    ):
        init = "common_hidden"
    else:
        raise ValueError("Unresolved public initialization policy")
    expected = {"initialization": init, "inputs": inputs}
    for i, rule in enumerate(rules, 1):
        (y,) = rule.required_targets
        text = rule.public_requirement
        row = blank | {"endpoint": y}
        if not rule.required_drivers and "balance" in text:
            row["kind"] = "transport_source_exchange"
        else:
            (driver,) = rule.required_drivers
            row["driver"] = rename_channels(driver)
            row["kind"] = "delayed_path" if rule.requires_dynamic_memory else "path"
            if "nonlinear feedback" in text:
                row["kind"] = "nonlinear_feedback_memory"
            elif re.search(r"\b(removal|disposal)\b", text):
                (stock,) = re.findall(
                    r"^- (\w+)\(t\): primary nonnegative\b", prompt, re.M
                )
                row.update(
                    kind="delayed_removal",
                    baseline=_baseline(public, prompt),
                    stock=stock,
                    endpoint="latent" if y == stock else y,
                )
        expected[f"m{i}"] = row
    return expected


def audit_reply(packet: Path, reply: dict) -> dict:
    """Score one raw interpretation separately from executable model support."""
    public = read_seal(packet / "specification.json")
    prompt = (packet / "proposer_prompt.txt").read_text()
    if (
        public["benchmark_id"] != packet.name
        or public["test_released"] is not False
        or public["protocol"] != "phase-c-development-2"
        or public["public_prompt"].strip() != prompt.strip()
    ):
        raise ValueError("Prompt identity differs")
    try:
        expected = _expected(packet, public, prompt)
    except (FileNotFoundError, ValueError) as exc:
        return {
            "status": "unavailable",
            "limitations": [str(exc)],
            "reasons": [],
            "expected": {},
            "field_matches": {},
        }
    given = reply if isinstance(reply, dict) else {}
    matches = {}
    for name, field in expected.items():
        if isinstance(field, dict):
            actual = given.get(name)
            actual = actual if isinstance(actual, dict) else {}
            for key, val in field.items():
                matches[f"{name}.{key}"] = actual.get(key) == val
            for extra in sorted(actual.keys() - field.keys()):
                matches[f"{name}.{extra}"] = False
        else:
            matches[name] = given.get(name) == field
    for extra in sorted(given.keys() - expected.keys()):
        matches[extra] = False
    reasons = [k for k, v in matches.items() if not v]
    return {
        "status": "failed" if reasons else "verified",
        "expected": expected,
        "field_matches": matches,
        "reasons": reasons,
        "limitations": [
            "Exact agreement with the archived endpoints and operational role labels. "
            "A baseline-like auxiliary is treated as the indicated baseline role. "
            "Agreement does not establish uniqueness or executable support."
        ],
    }
