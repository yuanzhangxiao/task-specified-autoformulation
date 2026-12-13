"""Post-selection check of frozen routes against previously reviewed public obligations.

The caller must seal the choices before calling audit. No results or evaluation
partitions enter these tests. A verified route does not establish attribution.
"""

from __future__ import annotations

from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.judging.hybrid import extract_public_requirements
from autoformalism.rebuttal import basin_algebra as algebra
from autoformalism.rebuttal.mechanisms import MechanismEvaluationSpec
from autoformalism.research import discovery_checks, discovery_transfers
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.basin_construction_assessment import COUPLED_QUOTES
from autoformalism.research.freeze_contract import CHANNEL
from autoformalism.research.pathway_public_contract import CONFIGS
from autoformalism.staged_topology import content_hash
from autoformalism.targets import PublicTargetContract
from scripts import run_automatic_construction as base
from scripts.score_input_revision import assess_profile


def _profile(packet: Path, public: dict, prompt: str) -> dict:
    """Load archived channel obligations even for releases without reported units."""
    if CHANNEL.search(prompt):
        review = base._contract(packet, prompt)
        # A single output can have a pathway obligation instead of a heat balance.
        if review["required_paths"]:
            review["mode"] = "system"
        review["directions"] = [
            r for r in review["directions"] if r.get("expected_sign")
        ]
        return review

    profile = (
        packet.name.removesuffix("_rates_v1")
        .removesuffix("_reset_v1")
        .replace("phase_c_", "phase_b_", 1)
    )
    targets = PublicTargetContract.model_validate_json(
        (CONFIGS / "target_eval/phase_b_v2/specs" / f"{profile}.json").read_bytes()
    )
    mechanisms = MechanismEvaluationSpec.model_validate_json(
        (CONFIGS / "mechanism_eval/phase_b_v1/specs" / f"{profile}.json").read_bytes()
    )
    statements = [
        r.text.rstrip(".") for r in extract_public_requirements(prompt).requirements
    ]
    rules = mechanisms.required_mechanisms
    if (
        targets.benchmark_id != profile
        or mechanisms.benchmark_id != profile
        or mechanisms.source != "public_prompt"
        or {t.target_channel for t in targets.targets} != set(public["targets"])
        or any(t.required_dependencies for t in targets.targets)
        or sorted(statements) != sorted(r.public_requirement.rstrip(".") for r in rules)
        or "Unobserved initial quantities are shared across runs"
        not in public["preparation_contract"]
        or public["preparation_contract"] not in prompt
    ):
        raise ValueError("Unsupported unitless profile or changed public declarations")
    paths = []
    for rule in rules:
        if (
            not rule.requires_dynamic_memory
            or rule.required_sign != "unspecified"
            or not rule.required_targets
            or not rule.required_drivers
            or set(rule.required_targets) - set(public["targets"])
            or set(rule.required_drivers) - set(public["external_inputs"])
        ):
            raise ValueError("No compatible unsigned input-memory profile")
        paths.extend(
            {
                "requirement_id": rule.id,
                "kind": "delayed_path",
                "source": x,
                "target": y,
            }
            for x in rule.required_drivers
            for y in rule.required_targets
        )
    return {
        **{k: public[k] for k in ("targets", "external_inputs", "auxiliaries")},
        "mode": "system",
        "reviewed_profile": profile,
        "initialization_mode": "common_hidden_preparation",
        "requirements": [{"id": r.id, "text": r.public_requirement} for r in rules],
        "required_paths": paths,
        "directions": [],
        "target_domains": dict.fromkeys(public["targets"], "unspecified"),
    }


def _transfer(prompt: str, row, spec: dict, edges: dict) -> dict:
    """Check physical roles and conservation independently of survey noise."""
    stores = discovery_transfers._inventory(prompt, row)
    if not stores or not all(q in " ".join(prompt.split()) for q in COUPLED_QUOTES):
        raise ValueError("No reviewed balance with these roles and statements")
    up, down = stores
    reasons = []
    terms = []
    for store in stores:
        name = store.level
        if spec["graph"]["variable_types"].get(name) != "differential":
            raise ValueError("The archived storage proof needs both depth states")
        if spec["graph"]["initializers"].get(name) != {
            "mode": "observed_initial",
            "channel": store.initial,
        } or not {store.inflow, store.threshold, store.area, name, up.level} <= set(
            edges.get(name, [])
        ):
            reasons.append(f"Missing fitted storage role in {name}")
        rhs = algebra.formal(algebra.expanded(spec["formula"]["equations"][name], {}))
        rate = algebra.multiply(algebra.atom(store.area), rhs)
        terms.append(
            {k: v for k, v in rate.items() if up.level in algebra.symbols({k: v})}
        )
    if not all(terms) or algebra.add(*terms):
        reasons.append("Shared transfer cancellation unverified")
    return {
        "reasons": reasons,
        "profile": "reviewed directed storage balance",
        "transfer": [up.level, down.level],
        "limitations": [
            "Effective routes and cancellation leave the discharge law unverified."
        ],
    }


def audit(
    packet: Path, contract: dict, spec: dict, fit: dict, train: list[dict]
) -> dict:
    """Audit an immutable choice. Profile availability must never affect selection."""
    row = solver._rows(train, "train")[0]
    public = read_seal(packet / "specification.json")
    prompt = (packet / "proposer_prompt.txt").read_text()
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
    edges = solver._effective_sources(graph, formula, fit["parameters"])
    if (
        fit["status"] != "fitted"
        or edges != fit["effective_sources"]
        or fit["graph_sha256"] != content_hash(graph)
        or fit["formula_sha256"] != content_hash(formula)
    ):
        raise ValueError("Fitted dependencies differ")
    try:
        if row.covariates:
            result = _transfer(prompt, row, spec, edges)
        else:
            reviewed = _profile(packet, public, prompt)
            limitations = ["Physical meaning and functional form remain unverified."]
            if not reviewed["directions"]:
                limitations.append("No independent signed check was requested.")
            if (
                reviewed["mode"] == "system"
                and not reviewed["directions"]
                and all(p["kind"] == "path" for p in reviewed["required_paths"])
            ):
                # No directional or memory obligation is present in this profile.
                paths = discovery_checks.structure(reviewed, spec, edges)
                report = {
                    "features": {"fitted_paths": paths},
                    "reasons": paths["violations"],
                }
            else:
                report = assess_profile(spec, fit, train, contract, reviewed)
            result = {
                "profile": reviewed["reviewed_profile"],
                "review_sha256": content_hash(reviewed),
                "reviewed_paths": reviewed["required_paths"],
                "fitted_paths": report.get("features", {}).get("fitted_paths"),
                "unsigned_memory": report.get("features", {}).get("memory_response"),
                "signed_checks": [r["id"] for r in reviewed["directions"]],
                "reasons": report["reasons"],
                "limitations": limitations,
            }
    except (FileNotFoundError, ValueError) as e:
        return {"status": "unavailable", "reasons": [], "limitations": [str(e)]}
    return result | {"status": "failed" if result["reasons"] else "verified"}
