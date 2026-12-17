"""Compare sealed training proposals against the original candidates and errors."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import candidate_fitting as fitting
from autoformalism.research import common_admission as gates
from autoformalism.research import fit_protection
from autoformalism.research import input_contrast_revision as edits
from autoformalism.research import observed_intermediate as intermediate
from autoformalism.staged_topology import content_hash
from scripts import run_candidate_revisions as runner


def _matched(packet: dict, spec: dict, fit: dict, steps: int) -> tuple[dict, dict]:
    """Apply the same replay resolution and fitting diagnostics on either graph."""
    contract, train = packet["contract"], packet["train"]
    fit = fit | {"rk4_substeps": steps}
    replay = gates.replay(spec, fit, train, "train", contract)
    if replay["reasons"]:
        return replay, {}
    context = SimpleNamespace(
        contract=contract, spec=spec, train=train, scales=fit["scales"]
    )
    return replay, fitting._describe(context, fit, replay)


def _compare(packet, spec, parent, proposal, trial):
    """Re-evaluate every frozen point even if a new fit reports none."""
    old, new = parent["fit"], trial["fit"]
    if old["scales"] != new["scales"]:
        raise ValueError("Different observation scales")
    steps = max(old["rk4_substeps"], new["rk4_substeps"])
    before, reference = _matched(packet, spec, old, steps)
    after, comparison = _matched(packet, proposal, new, steps)
    if not reference or not comparison:
        return {
            "reasons": ["matched replay failed", *before["reasons"], *after["reasons"]]
        }
    lost = fit_protection.violations(reference, comparison)
    # Preserve original decisions even if a response lies on a grid boundary.
    (original,) = [
        a["report"]
        for a in parent["attempts"]
        if "report" in a and all(a[k] == v for k, v in parent["selected"].items())
    ]
    lost = sorted(set(lost + fit_protection.lost_responses(original, comparison)))
    points = parent["feedback"]["persistent"]
    first, second = [
        fitting._point_error(r["curves"], points, old["scales"])
        for r in (before, after)
    ]
    by_id = {row["trajectory_id"]: row for row in after["curves"]}
    evidence = []
    for p in points:
        row = by_id[p["trajectory_id"]]
        target, i = p["target"], p["index"]
        if row["time"][i] != p["time"] or row["observed"][target][i] != p["observed"]:
            raise ValueError("Point does not match training data")
        predicted = row["predicted"][target][i]
        evidence.append(
            p
            | {"trial_prediction": predicted, "trial_error": predicted - p["observed"]}
        )
    reasons = list(lost)
    if second >= 0.90 * first:
        reasons.append("insufficient improvement on original points")
    if any(abs(p["trial_error"]) > p["floor"] for p in evidence):
        reasons.append("original point outside error floor")
    return {
        "steps": steps,
        "previous_point_mse": first,
        "point_mse": second,
        "points": evidence,
        "lost": lost,
        "reasons": sorted(set(reasons + comparison["reasons"])),
    }


def _path(packet, menu, proposal, trial):
    """A fitted auxiliary must still reproduce measured histories and contrasts."""
    rows, contract = packet["train"], packet["contract"]
    finding = menu["finding"]
    fit = trial["fit"]
    if proposal["revision"]["form"] == "observed_intermediate":
        return intermediate._audit(
            proposal, fit, contract, rows, finding, menu["baseline"]
        )
    response = gates._response(proposal, fit, rows, finding["driver"])
    target = finding["target"]
    scales = fit["scales"]
    contrast = edits.contrasts(finding["pairs"], trial["curves"], scales)[target]
    reasons = []
    if not response.get("targets", {}).get(target, {}).get("resolved"):
        reasons.append("input has no resolved effect on nominated target")
    if not edits.adequate(contrast, scales[target]):
        reasons.append("inadequate target contrast")
    return {"target_contrast": contrast, "response": response, "reasons": reasons}


def choice(parent: dict, trials: list[dict]) -> dict:
    """A fallback preserves its original disposition. Never promote by loss alone."""
    valid = [t for t in trials if t["action"] == "retain" and not t["audit"]["reasons"]]
    selected = min(valid, key=lambda t: (t["added"], t["nmse"], t["id"]), default=None)
    action = parent["decision"]["action"]
    return {
        "parent_action": action,
        "parent_nmse": parent["nmse"],
        "trials": trials,
        "selected": selected["id"] if selected else None,
        "action": "retain" if selected else action,
    }


def score(source: Path, root: Path) -> dict:
    """Refuse partial runs and verify every parent, menu and child receipt."""
    plan, cases = runner.load_parents(source)
    manifest = sealed_read(root / "plan.json")
    if content_hash(runner.identity(plan, cases)) != manifest["artifact_sha256"]:
        raise ValueError("Revision source mismatch")
    menu = sealed_read(root / "menu.json")
    summary = sealed_read(root / "summary.json")
    if (
        menu["plan"] != manifest["artifact_sha256"]
        or summary["menu"] != menu["artifact_sha256"]
    ):
        raise ValueError("Revision run mismatch")
    rows = {row["id"]: row for row in summary["rows"]}
    result = {}
    for name, (packet, spec, parent, _) in cases.items():
        record = sealed_read(root / "menu" / f"{name}.json")
        step = record["result"]
        if (
            record["upstream"] != menu["plan"]
            or content_hash(step) != menu["records"][name]
        ):
            raise ValueError("Revision menu mismatch")
        trials = []
        for opt in step["proposals"]:
            proposal = opt["spec"]
            label = name + "-" + opt["name"]
            receipt = sealed_read(root / "fits" / f"{label}.json")
            trial = receipt["result"]
            row = rows.pop(label)
            if (
                receipt["upstream"] != content_hash([summary["menu"], label, proposal])
                or row["result_sha256"] != content_hash(trial)
                or row["candidate_sha256"] != content_hash(proposal)
                or row["action"] != trial["decision"]["action"]
                or row["nmse"] != trial["nmse"]
            ):
                raise ValueError("Fitting receipt mismatch")
            if not trial["fit"]:
                audit = {"reasons": trial["decision"]["reasons"]}
            elif parent["decision"]["action"] == "repair_path":
                audit = _path(packet, step, proposal, trial)
            else:
                audit = _compare(packet, spec, parent, proposal, trial)
            trials.append(
                row
                | {
                    "audit": audit,
                    "driver": proposal.get("revision", {}).get("driver"),
                    "added": len(proposal["formula"]["parameters"])
                    - len(spec["formula"]["parameters"]),
                }
            )
        result[name] = choice(parent, trials)
        transfer = runner.parent_transfer(
            root, name, summary["menu"], packet, spec, parent, scoring=True
        )
        if transfer is not None:
            result[name]["transfer_review"] = transfer
        if step.get("decay_trial"):
            test = sealed_read(root / "timing" / f"{name}.json")
            detail = runner.decay_refit.summary(test["result"])
            if test["result"]["status"] == "review_child":
                check = sealed_read(root / "indirect" / f"{name}.json")
                digest = detail["result_sha256"]
                if (
                    check["upstream"] != content_hash([summary["menu"], digest])
                    or check["result"]["timing_sha256"] != digest
                ):
                    raise ValueError("Indirect revision receipt mismatch")
                detail["indirect"] = runner.indirect_summary(
                    root,
                    name,
                    packet,
                    spec,
                    test["result"],
                    check["result"],
                    scoring=True,
                )
            if test["upstream"] != summary["menu"] or detail != summary["timing"][name]:
                raise ValueError("Timing receipt mismatch")
            result[name]["timing_review"] = summary["timing"][name]
    if summary.get("transfer") != {
        k: case["transfer_review"]
        for k, case in result.items()
        if "transfer_review" in case
    }:
        raise ValueError("Unexpected transfer records")
    if set(summary.get("timing", {})) != {
        k for k, case in result.items() if "timing_review" in case
    }:
        raise ValueError("Unexpected timing records")
    if rows or len(summary["rows"]) != sum(len(x["trials"]) for x in result.values()):
        raise ValueError("Extra fitting records")
    return sealed_write(
        root / "decisions.json",
        {
            "summary": summary["artifact_sha256"],
            "scorer": content_hash(Path(__file__).read_text()),
            "training_only": True,
            "cases": result,
        },
    )


def _show_transfer(review: dict) -> None:
    """Distinguish a passing training challenge from model selection."""
    for entry in review["paths"]:
        path = entry["path"]
        print(
            "  delayed transfer",
            path["upstream"],
            "->",
            path["downstream"],
            entry["action"],
            entry["passing"],
            "conflicts",
            entry["analysis"].get("conflicts", []),
            "promoted",
            review["promoted"],
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    with _lock(args.root):
        decisions = score(args.source, args.root)
    for name, case in decisions["cases"].items():
        print(name, case["action"], case["selected"] or "original")
        if review := case.get("transfer_review"):
            _show_transfer(review)
        if timing := case.get("timing_review"):
            print("  timing", timing["status"], timing["relative_errors"])
            if indirect := timing.get("indirect"):
                print("  indirect", indirect["status"], indirect["passing_arms"])
                if evidence := indirect.get("feedback"):
                    print(
                        "  response area",
                        evidence["action"],
                        "flagged",
                        indirect["compensating_arms"],
                    )
                if review := indirect.get("transfer"):
                    _show_transfer(review)
        for row in case["trials"]:
            print(
                " ",
                row["id"],
                row["driver"],
                row["nmse"],
                row["action"],
                row["audit"]["reasons"],
            )


if __name__ == "__main__":
    main()
