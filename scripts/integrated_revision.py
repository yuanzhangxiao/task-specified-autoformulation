"""One training-only revision round. Changes compete with an unchanged refit."""

from __future__ import annotations

from autoformalism.research import (
    candidate_fitting,
    decay_revision,
    fit_protection,
    indirect_refit,
    integrated_recovery,
    response_timescale,
    transfer_design,
    transfer_revision,
    transfer_shapes,
)
from autoformalism.staged_topology import content_hash
from scripts import candidate_revisions as policy
from scripts import score_candidate_revisions as score

MAX_TRIALS = policy.MAX_FILTERS + 1


def _restart(spec: dict, parameters: dict) -> dict:
    return {
        "name": "refit",
        "spec": spec | {"formula": spec["formula"] | {"parameters": parameters}},
    }


def _peak_errors(pairs: list[dict]) -> dict:
    """Keep the actual failed contrast and direction stable across starts."""
    limit = transfer_design.POLICY["max_relative_peak_error"]
    return {
        transfer_design.key(p): error > 0
        for p in pairs
        if abs(error := p["predicted"] / p["observed"] - 1) > limit
    }


def _delay(packet: dict, spec: dict, parent: dict) -> dict | None:
    """Choose one isolated pathway with a repeatable downstream discrepancy."""
    c, train = packet["contract"], packet["train"]
    if len(c["targets"]) < 2:
        return None
    before = integrated_recovery._selected(parent)
    if before["reasons"]:
        return None
    p = parent["fit"]["parameters"]
    free = set(p) - set(parent["support"]["fixed"])
    for path in transfer_design.inventory(c, spec, free):
        pairs = transfer_design.contrasts(path, before)
        if not pairs:
            continue
        errors = _peak_errors(pairs)
        if any(
            _peak_errors(transfer_design.contrasts(path, a["report"])) != errors
            for a in parent["attempts"]
            if "report" in a
        ):
            continue
        engine = indirect_refit._engine(c, spec, train, parent["fit"]["rk4_substeps"])
        proof = transfer_design.assess(engine, path, p, [before], pairs)
        if not proof["excluded"]:
            continue
        options = transfer_shapes.propose(
            c,
            spec,
            upstream=path["upstream"],
            memory=path["memory"],
            input_scale=path["input_scale"],
            parameters=p,
        )
        if options:
            return {
                "kind": "transfer",
                "reason": "fixed-rate gain repair excluded on both grids",
                "path": path,
                "analysis": proof,
                "pairs": pairs,
                "proposals": [_restart(spec, p)]
                + [
                    {
                        "name": o["family"],
                        "spec": o["spec"],
                        "cascade_memories": o["cascade_memories"],
                    }
                    for o in options
                ],
            }
    return None


def _timing(packet: dict, spec: dict, parent: dict) -> dict:
    """Split one isolated input rate only with a conditional exclusion witness."""
    proof = parent["feedback"]["shared_decay"]
    pair = next(x for x in proof["comparisons"] if x["status"] == "excluded")
    driver = pair["driver"]
    active = [r["trajectory_id"] for r in packet["train"] if any(r["inputs"][driver])]
    p = parent["fit"]["parameters"]
    edit = None
    if active == [pair["on"]]:
        edit = decay_revision.propose(
            packet["contract"],
            spec,
            target=pair["target"],
            memory=pair["memory"],
            driver=driver,
            parameters=p,
            rate=1 / pair["step"],
        )
    if not edit:
        return {"kind": "none", "proposals": [], "reason": "unsupported rate split"}
    return {
        "kind": "timing",
        "reason": "shared decay conflict",
        "comparison": pair,
        "proposals": [_restart(spec, p), {"name": "split", "spec": edit["spec"]}],
    }


def propose(packet: dict, spec: dict, parent: dict) -> dict:
    """A conditional exclusion permits a trial independently of numerical fit."""
    c, train = packet["contract"], packet["train"]
    menu = policy.propose(c, spec, train, parent)
    action = parent["decision"]["action"]
    if action == "repair_path":
        return menu | {"kind": "path"}
    if menu.get("decay_trial"):
        return _timing(packet, spec, parent)
    if not parent["numerical_agreement"] or action not in {
        "review_equations",
        "review_input",
        "retain",
    }:
        return {
            "kind": "none",
            "proposals": [],
            "reason": parent["feedback"]["next_step"],
        }
    delay = _delay(packet, spec, parent)
    if delay:
        return delay
    return menu | {"kind": "feature" if menu["proposals"] else "none"}


def _contrast_check(menu, option, packet, report, steps):
    """Require the nominated response on the same measured event and target."""
    pairs = menu["pairs"] if menu["kind"] == "transfer" else [menu["comparison"]]
    checks = []
    for nominated in pairs:
        fields = ["driver", "on", "off", "target"]
        if "start" in nominated:
            fields.append("start")
        (item,) = [
            p
            for p in report["contrasts"]["pairs"]
            if all(p[k] == nominated[k] for k in fields)
        ]
        checks.append(item)
    reasons = [] if all(x["adequate"] for x in checks) else ["unresolved contrast"]
    result = {"responses": checks}
    if menu["kind"] == "transfer":
        e = indirect_refit._engine(
            packet["contract"], option["spec"], packet["train"], steps
        )
        try:
            cut = transfer_revision._cut(
                e, menu["path"], report["fit"]["parameters"], pairs, option
            )
        except ArithmeticError:
            cut = {"passed": False, "reason": "invalid cut trajectory"}
        result["cut"] = cut
        if not cut["passed"]:
            reasons.append("mediated path failed intervention cut")
    return result | {"reasons": reasons}


def _export_checks(parent: dict, trial: dict) -> list[str]:
    """Verify event and landmark protections on the actual exported curves."""
    before = integrated_recovery._selected(parent)
    after = integrated_recovery._selected(trial)
    reasons = fit_protection.violations(before, after)
    points = parent["feedback"]["persistent"]
    if points:
        first, second = [
            candidate_fitting._point_error(r["curves"], points, r["fit"]["scales"])
            for r in (parent, trial)
        ]
        if second >= 0.90 * first:
            reasons.append("insufficient improvement on exported points")
        predictions = {r["trajectory_id"]: r["predicted"] for r in trial["curves"]}
        for p in points:
            value = predictions[p["trajectory_id"]][p["target"]][p["index"]]
            if abs(value - p["observed"]) > p["floor"]:
                reasons.append("exported point outside error floor")
    return reasons


def compare(
    packet: dict, spec: dict, parent: dict, menu: dict, option: dict, trial: dict
) -> dict:
    """Replay on a shared grid and enforce both original and matched safeguards."""
    if trial["decision"]["action"] != "retain":
        return {"reasons": ["trial did not reach retain"]}
    child, fit = option["spec"], trial["fit"]
    if trial["input_sha256"] != content_hash(
        [{"required_inputs": [], **packet["contract"]}, child, packet["train"]]
    ):
        raise ValueError("Changed trial inputs")
    if menu["kind"] == "path":
        return score._path(packet, menu, child, trial)
    old = parent["fit"]
    steps = max(old["rk4_substeps"], fit["rk4_substeps"])
    if old["scales"] != fit["scales"]:
        raise ValueError("Mismatched training scales")
    _, before = score._matched(packet, spec, old, steps)
    _, after = score._matched(packet, child, fit, steps)
    if not before or not after:
        return {"reasons": ["matched replay failed"]}
    reasons = fit_protection.violations(before, after)
    reasons.extend(_export_checks(parent, trial))
    reasons.extend(
        fit_protection.violations(integrated_recovery._selected(parent), after)
    )
    reasons.extend(after["reasons"])
    result = {"steps": steps, "matched_nmse": after["nmse"]}
    if parent["feedback"]["persistent"]:
        points = score._compare(packet, spec, parent, child, trial)
        result["points"] = points
        reasons.extend(points["reasons"])
    if (
        menu["kind"] == "response"
        and option["name"] == "separate_rate"
        and not response_timescale.active(child, fit["parameters"])
    ):
        reasons.append("inactive response timescale")
    if menu["kind"] in {"transfer", "timing", "response"}:
        response = _contrast_check(menu, option, packet, after, steps)
        result["contrast"] = response
        reasons.extend(response["reasons"])
        if fit["rk4_substeps"] != steps:
            report = integrated_recovery._selected(trial)
            exported = _contrast_check(
                menu, option, packet, report, fit["rk4_substeps"]
            )
            result["exported_contrast"] = exported
            reasons.extend(exported["reasons"])
    return result | {"reasons": sorted(set(reasons))}
