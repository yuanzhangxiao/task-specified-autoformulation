"""Classify conditional models separately from the evidence for their premises."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import common_admission
from autoformalism.research import revision_rehearsal as policy
from autoformalism.research import specification_revision as clauses
from autoformalism.research.freeze_contract import _witness
from autoformalism.staged_topology import content_hash
from scripts import run_revision_rehearsal as experiment


def reading_support(record: dict, driver: str, target: str) -> dict:
    """Describe structural hypotheses, without inferring causal identity."""
    graph = record["spec"]["graph"]
    edges = record["metrics"]["effective_sources"]
    if not edges:
        return {"route": [], "kind": "unfitted", "resolved": False}
    dynamic = {n for n, k in graph["variable_types"].items() if k == "differential"}
    route = _witness(edges, driver, target, set())
    through = _witness(edges, driver, target, dynamic) if dynamic else []
    kind = clauses.NONE
    if route:
        kind = clauses.PAST if through or target in dynamic else clauses.NOW
    movement = (
        record["audit"].get("input_use", {}).get(driver, {}).get("sensitivity", {})
    )
    sensitivity = movement.get("targets", {}).get(target, {})
    return {
        "kind": kind,
        "route": through or route,
        "direct_edge": driver in edges[target],
        "resolved": sensitivity.get("resolved", False),
        "sensitivity": sensitivity,
    }


def _check_new_inputs(plan: dict, record: dict, train: list[dict] | None) -> dict:
    """Measure an originally optional driver with the same intervention test."""
    required = set(plan["original"]["required_inputs"])
    extra = sorted({u for u, _ in plan["required"]} - required)
    if not extra or not record["fit"]:
        return record
    if (
        not train
        or content_hash([plan["original"], record["spec"], train])
        != record["input_sha256"]
    ):
        raise ValueError("Missing or mismatched training events for additional inputs")
    audit = record["audit"]
    measured = common_admission.qualify(
        plan["original"] | {"required_inputs": extra},
        record["spec"],
        record["fit"],
        train,
        {"curves": record["curves"]},
    )
    return record | {
        "audit": audit | {"input_use": audit["input_use"] | measured["inputs"]},
        "additional_input_failures": measured["reasons"],
    }


def qualify(plan: dict, record: dict, train: list[dict] | None = None) -> dict:
    """A numerical preference cannot change a specification decision."""
    record = _check_new_inputs(plan, record, train)
    confirmed = record["status"] == "retain"
    if confirmed and (
        not record.get("fit")
        or not record["curves"]
        or not record["metrics"]["numerical_agreement"]
        or record["audit"]["reasons"]
    ):
        raise ValueError("Incomplete retention evidence")
    routing = {}
    checks = []
    reasons = [*plan["blockers"], *record.get("additional_input_failures", [])]
    for u, ev in plan["evidence"].items():
        routing[u] = {
            y: reading_support(record, u, y) for y in plan["original"]["targets"]
        }
        if record["curves"]:
            checks.extend(clauses.audit_predictions(ev, record["curves"]))
    if record["fit"]:
        reasons += policy.conflicts(plan, record["metrics"]["effective_sources"])
    for w in checks:
        route = routing[w["driver"]][w["target"]]
        if not w["same_direction"] or not w["within_contrast_tolerance"]:
            reasons.append("missed recorded contrast")
        if not route["resolved"]:
            reasons.append("no resolved effect on required endpoint")
        if w["excluded"] == clauses.NOW and route["kind"] != clauses.PAST:
            reasons.append("no dynamic response")
    if not confirmed:
        reasons.append(record["status"])
    spec = record["spec"]
    return {
        "family": spec["family"],
        "tentative_edit": spec.get("revision"),
        "fit_status": record["status"],
        "fit_reasons": record["metrics"]["reasons"],
        "before_recovery": record["ordinary"]["decision"]["action"],
        "ordinary_nmse": record["ordinary"]["nmse"],
        "nmse": record["metrics"]["nmse"],
        "per_target": record["metrics"]["per_target"],
        "qualified": not reasons,
        "reasons": sorted(set(reasons)),
        "channels": routing,
        "contrasts": checks,
        "open_inputs": plan["open_inputs"],
        "budget": record["budget"],
        "model": None
        if not record["fit"]
        else {
            "graph": spec["graph"],
            "formula": spec["formula"] | {"parameters": record["fit"]["parameters"]},
            "effective_sources": record["fit"]["effective_sources"],
            "steps": record["fit"].get("rk4_substeps", 2),
        },
    }


def _rank(entry):
    model = entry["model"]
    return (
        len(model["graph"]["variable_types"]),
        len(model["formula"]["parameters"]),
        entry["nmse"],
        content_hash(model),
    )


def _compatible(models, keys, u, allowed):
    """List models for each reading, leaving unrepresented possibilities open."""
    matches = []
    for key in keys:
        paths = models[key]["channels"][u]
        kinds = {info["kind"] for info in paths.values()}
        kind = next(k for k in (clauses.PAST, clauses.NOW, clauses.NONE) if k in kinds)
        if kind in allowed:
            matches.append(key)
    return matches


def select(
    panel: dict, roster: dict, fits: dict, train: list[dict] | None = None
) -> dict:
    """A conditional export is a training hypothesis only. No fit certifies a clause."""
    plan = panel["plan"]
    if plan["blockers"]:
        return {
            "status": "abstain",
            "reasons": plan["blockers"],
            "arms": {},
            "models": {},
        }
    models = {}
    arms = {}
    for arm, keys in roster.items():
        for entry, key in zip(panel["arms"][arm], keys, strict=True):
            if entry["spec"] != fits[key]["spec"]:
                raise ValueError("Fit does not belong to the sealed roster")
            models[key] = qualify(plan, fits[key], train)
        good = [k for k in keys if models[k]["qualified"]]
        distinct = {}
        for k in sorted(good, key=lambda k: _rank(models[k])):
            distinct.setdefault(content_hash(models[k]["model"]), k)
        retained = list(distinct.values())
        arms[arm] = {
            "tested": keys,
            "retained": retained,
            "outcome": "conditional_hypotheses" if retained else "abstain",
        }
    chosen = arms["revised"]["retained"]
    readings = {}
    for u, ev in plan["evidence"].items():
        readings[u] = {}
        for kind, clause in clauses.variants(u).items():
            d = clauses.decide(clause, ev)
            readings[u][kind] = d | {
                "compatible": [
                    {"reading": r, "models": _compatible(models, chosen, u, r)}
                    for r in d["proposal"]
                ]
            }
    return {
        "status": arms["revised"]["outcome"],
        "recommendations": [
            {
                "key": k,
                "model": models[k]["model"],
                "unconfirmed_inputs": plan["open_inputs"],
                "depends_on": plan["original"].get("assumptions", []),
            }
            for k in chosen
        ],
        "arms": arms,
        "open_inputs": plan["open_inputs"],
        "obligations": plan["obligations"],
        "hypothetical_readings": readings,
        "counterfactual_bans": plan["challenges"],
        "assumptions": plan["original"].get("assumptions", []),
        "required_effects": plan["required"],
        "evidence": plan["evidence"],
        "added_paths": plan["revised"]["required_paths"][
            len(plan["original"]["required_paths"]) :
        ],
        "reservation": panel["reservation"],
        "models": models,
    }


def run(root: Path) -> dict:
    """Seal decisions before any independent check against reviewed clauses."""
    packets = experiment.inputs()
    pins = sealed_read(root / "plan.json")["cases"]
    if {name: content_hash(p) for name, p in packets.items()} != pins:
        raise ValueError("Experiment inputs changed")
    cases = {
        name: select(panel, roster, fits, packets[name]["train"])
        for name, panel, roster, fits in experiment.read(root)
    }
    source = sealed_read(root / "completed.json")
    return sealed_write(
        root / "selection.json",
        {
            "source": source["artifact_sha256"],
            "training_only": True,
            "code": content_hash(Path(__file__).read_text()),
            "cases": cases,
        },
    )


def review(root: Path) -> dict:
    """The release evaluator can flag a mismatch but never rank alternatives."""
    from scripts import review_interpreted_routes as independent

    locked = sealed_read(root / "selection.json")
    if locked["source"] != sealed_read(root / "completed.json")["artifact_sha256"]:
        raise ValueError("Selection and fits differ")
    results = {}
    for name, panel, roster, fits in experiment.read(root):
        if name not in experiment.PUBLIC or not roster:
            continue
        public = experiment.read_public(name)
        if content_hash(public) != sealed_read(root / "plan.json")["cases"][name]:
            raise ValueError("Public inputs changed")
        packet = experiment.public.PUBLIC / experiment.fitting_intake.TASKS[name]
        c = panel["plan"]["original"]
        results[name] = {
            key: independent.audit(
                packet, c, fits[key]["spec"], fits[key]["fit"], public["train"]
            )
            for key in locked["cases"][name]["models"]
            if fits[key]["fit"]
        }
    return sealed_write(
        root / "review.json", {"selection": locked["artifact_sha256"], "audit": results}
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=experiment.ROOT)
    cli.add_argument("--review", action="store_true")
    args = cli.parse_args()
    result = run(args.root)
    for n, item in result["cases"].items():
        print(n, item["status"], [len(a["retained"]) for a in item["arms"].values()])
    if args.review:
        print(review(args.root)["artifact_sha256"])
