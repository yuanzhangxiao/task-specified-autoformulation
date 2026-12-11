"""Continue a staged construction run with a training-only directional repair."""

from __future__ import annotations

from functools import partial
from importlib.metadata import version
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import directional_equation_repair as edits
from autoformalism.research import fitted_direction_audit as direction
from autoformalism.research import trajectory_shape_revision as shapes
from autoformalism.staged_topology import content_hash
from scripts import run_public_freeze_rehearsal as staged

PROTOCOL = "staged-fitted-direction-repair-1"


def original_fit(path: Path, upstream: str, support: dict) -> dict:
    """Verify a receipt is an initial fit of the exact registered support."""
    record = sealed_read(path)
    if record["upstream"] != content_hash([upstream, support, "fit"]):
        raise ValueError(f"Original fit provenance differs for {support['id']}")
    return record["result"] | {"receipt_sha256": record["artifact_sha256"]}


def first_fits(
    source: Path, upstream: str, fitting: list, contract: dict, scales: dict, cfg: dict
) -> tuple[dict, dict]:
    """Recover the original fitting-partition receipts using their construction keys."""
    supports = {}
    for name in ("bases-0", "bases-1", "revision-roster"):
        path = source / f"{name}.json"
        if name == "revision-roster" and not path.exists():
            continue
        receipt = sealed_read(path)
        if name != "revision-roster" and receipt["upstream"] != upstream:
            raise ValueError("Base roster belongs to a different construction plan")
        for item in receipt["result"]:
            if name != "revision-roster" or item["id"] not in supports:
                supports[item["id"]] = item
    recorded = {path.stem for path in (source / "fits").glob("*.json")}
    if recorded - supports.keys():
        raise ValueError("Fitting receipts missing their original roster entries")
    models, records = {}, {}
    for key, support in sorted(supports.items()):
        path = source / "fits" / f"{key}.json"

        checked = staged.screened_fit(
            support,
            fitting,
            contract,
            scales,
            cfg,
            partial(original_fit, path, upstream, support),
        )
        model = checked.get("model")
        entry = {"receipt_sha256": checked.get("receipt_sha256"), "eligible": False}
        if model is not None:
            if model["id"] != key or not model["fitted"]:
                raise ValueError(f"Incorrect fitted model identity for {key}")
            entry["routes"] = staged.pathway_structure(model, contract)
            panel = staged.panel(model, fitting, contract, scales, cfg)
            entry["fit_mean"] = panel["mean"]
            if (
                entry["routes"]["valid"]
                and not panel["hard_issues"]
                and panel["mean"] is not None
            ):
                entry["eligible"] = True
                models[key] = model
        else:
            entry["reason"] = checked.get("failure")
        records[key] = entry
    return models, records


def assess(
    row: dict,
    partition: str,
    rows: list,
    contract: dict,
    scales: dict,
    settings: dict,
    rules: list,
    dir_scales: dict,
    parent_panel: dict | None,
) -> dict:
    """Keep exact direction, sampled forecast, path and feature decisions separate."""
    model = row["model"]
    predictions, errors = staged.forecasts(model, rows, contract)
    panel = staged.policy.score_panel(
        predictions,
        rows,
        scales,
        contract["target_domains"],
        settings["sampled_domain_tolerance"],
    ) | {"numerical_errors": errors}
    row["panels"][partition] = panel
    audit = direction.audit_directions(model, rows, rules, scales=dir_scales)
    row["directions"][partition] = audit
    issues = staged.panel_issues(panel, partition, settings["max_mean_nmse"])
    if not row["structure"]["valid"]:
        issues.extend(row["structure"]["violations"])
    if audit["status"] != "pass":
        issues.append("The reviewed directional checks did not all pass")
    if parent_panel is not None:
        try:
            protection = shapes.compare_protected_features(
                staged.panel_evidence(parent_panel, contract["targets"]),
                staged.panel_evidence(panel, contract["targets"]),
            )
        except (ValueError, KeyError) as exc:
            protection = {"eligible": False, "reason": str(exc), "lost": []}
        if not protection["eligible"]:
            issues.append(
                "Previously correct shapes or per-target error were not preserved"
            )
        row["protection"][partition] = protection
    row["eligible"][partition] = not issues
    row["reasons"][partition] = issues
    return predictions


def candidate(
    label: str,
    kind: str,
    model: dict | None,
    contract: dict,
    constrained: bool,
) -> dict:
    return {
        "id": label,
        "kind": kind,
        "model": model,
        "added_term": None,
        "removed_term": None,
        "constrained": constrained,
        "panels": {},
        "protection": {},
        "directions": {},
        "structure": staged.pathway_structure(model, contract) if model else None,
        "eligible": {},
        "reasons": {},
    }


def choose_on_diagnosis(rows: list[dict], rule_id: str, margin: float) -> dict:
    """Lock eligible and diagnostic choices before confirmation."""
    eligible, diagnostics = [], []
    for row in rows:
        if not row["constrained"] or row["model"] is None:
            continue
        panel = row["panels"]["diagnosis"]
        if panel["mean"] is None:
            continue
        target_passed = any(
            f["id"] == rule_id and f["status"] == "pass"
            for f in row["directions"]["diagnosis"]["findings"]
        )
        diagnostics.append(
            (not target_passed, bool(panel["hard_issues"]), panel["mean"], row["id"])
        )
        if all(row["eligible"][p] for p in ("fit", "diagnosis")):
            eligible.append(
                (
                    sum(map(len, row["model"]["terms"].values())),
                    panel["mean"],
                    row["id"],
                )
            )
    if eligible:
        cutoff = min(loss for _, loss, _ in eligible) + margin
        eligible = [x for x in eligible if x[1] <= cutoff]
    return {
        "selected": min(eligible)[-1] if eligible else None,
        "diagnostic_id": min(diagnostics)[-1] if diagnostics else None,
    }


def fit_option(
    parent: dict, fitting: list, rule: dict, op: dict, constrained: bool
) -> dict:
    """Return a numerical receipt, including unsupported or unidentifiable fits."""
    try:
        model = edits.fit_repair(
            parent,
            fitting,
            source=rule["source"],
            target=rule["target"],
            expected_sign=rule["expected_sign"] if constrained else None,
            **op,
        )
    except staged.NUMERIC_ERRORS as exc:
        return {"failure": str(exc)}
    return {"model": model}


def run(root: Path, public: Path, parent_run: Path, task: str) -> dict:
    """Use public training partitions and original first-fit receipts exclusively."""
    old = sealed_read(parent_run / "plan.json")
    cfg = old["settings"]
    if cfg["protocol"] != staged.PATHWAY or task not in cfg["tasks"]:
        raise ValueError("Expected a staged pathway run containing the requested task")
    packet = public / cfg["tasks"][task]
    contract = staged.load_pathway_contract(packet, cfg["reviewed_profiles"][task])
    hashes = {
        n: staged.digest(packet / n)
        for n in ("train.json", "proposer_prompt.txt", "specification.json")
    }
    if (
        hashes != old["public_training"][task]
        or content_hash(contract) != old["reviewed_contracts"][task]
    ):
        raise ValueError("Staged public training inputs or reviewed contract changed")
    rules = direction.load_direction_rules(contract)
    data = staged.release.load_events(packet, "train", contract)
    ids = sorted(data)
    split = {"fit": ids[::2], "diagnosis": ids[1::4], "confirmation": ids[3::4]}
    groups = {p: [data[k] for k in keys] for p, keys in split.items()}
    if min(map(len, groups.values())) < 2:
        raise ValueError("At least two whole training events per partition required")
    fitting = groups["fit"]
    scales = staged.policy.fitting_scales(fitting, contract["targets"])
    upstream = content_hash([old["artifact_sha256"], task, contract, split])
    dir_scales = direction.direction_scales(fitting)
    models, records = first_fits(
        parent_run / task, upstream, fitting, contract, scales, cfg
    )
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": PROTOCOL,
            "task": task,
            "parent_plan": old["artifact_sha256"],
            "inputs": hashes,
            "rules": rules,
            "settings": cfg,
            "split": split,
            "first_fits": records,
            "source": staged.runtime_source_hash(),
            "runner": staged.digest(Path(__file__)),
            "staged_runner": staged.digest(Path(staged.__file__)),
            "checkpoint": staged.digest(
                Path(__file__).with_name("run_public_cstr_discovery.py")
            ),
            "packages": {k: version(k) for k in ("numpy", "scipy")},
            "family": (
                "Refit the receiving equation, optionally adding or removing one term. "
                "Bound its direct input gain using the reviewed sign."
            ),
        },
    )
    summary = {
        "protocol": PROTOCOL,
        "plan_sha256": plan["artifact_sha256"],
        "task": task,
        "split": split,
        "scales": scales,
        "accepted": False,
        "selected": None,
        "diagnostic_id": None,
        "anchor_id": None,
        "candidates": [],
        "rule": None,
        "direction_scales": dir_scales,
        "validation_opened": False,
        "test_opened": False,
        "llm_calls": 0,
    }
    if not models:
        return sealed_write(
            root / "summary.json",
            summary | {"decision_reasons": ["No eligible original first fit"]},
        )
    key = min(models, key=lambda k: (records[k]["fit_mean"], k))
    parent = models[key]
    anchor = candidate(key, "original", parent, contract, False)
    rows = [anchor]
    summary.update(anchor_id=key, candidates=rows)
    for p in ("fit", "diagnosis"):
        assess(anchor, p, groups[p], contract, scales, cfg, rules, dir_scales, None)
    findings = anchor["directions"]["diagnosis"]["findings"]
    failed = {f["id"] for f in findings if f["status"] == "fail"}
    # First try the shortest declared failing route with a supported repair.
    paths = {r["requirement_id"]: r["path"] for r in parent["pathway_routes"]}
    attempts = []
    summary["attempts"] = attempts
    rule = None
    for item in sorted(
        (r for r in rules if r["id"] in failed),
        key=lambda r: (len(paths.get(r["id"], [])), r["id"]),
    ):
        args = {
            "source": item["source"],
            "target": item["target"],
            "expected_sign": item["expected_sign"],
        }
        try:
            nominations = edits.nominate_repairs(
                parent, fitting, **args, finalists=cfg["max_revisions"]
            )
        except ValueError as exc:
            attempts.append({"rule": item["id"], "reason": str(exc)})
            continue
        rule = item
        break
    if rule is None:
        return sealed_write(
            root / "summary.json",
            summary
            | {
                "decision_reasons": [
                    "No failed reviewed direction with a supported equation edit"
                ]
            },
        )
    summary["rule"] = rule
    summary["nominations"] = nominations
    options = [("unrestricted", {}, False), ("sign_only", {}, True)]
    for nomination in nominations:
        op = {k: nomination[k] for k in ("added_term", "removed_term")}
        label = "add" if op["added_term"] else "drop"
        options.append((f"{label}_{content_hash(op)[:8]}", op, True))
    for label, op, constrained in options:
        support = edits.prepare_repair(parent, target=rule["target"], **op)
        fit = partial(fit_option, parent, fitting, rule, op, constrained)
        receipt = staged.checkpoint(
            root,
            f"fits/{label}",
            content_hash([plan["artifact_sha256"], rule, label, support]),
            partial(staged.screened_fit, support, fitting, contract, scales, cfg, fit),
        )
        row = candidate(
            label,
            label.split("_")[0] if op else label,
            receipt.get("model"),
            contract,
            constrained,
        )
        row.update(
            op,
            fit_requested=receipt["fit_requested"],
            prefit_status=receipt["prefit"]["status"],
            failure=receipt.get("failure"),
        )
        rows.append(row)
        if row["model"]:
            for p in ("fit", "diagnosis"):
                assess(
                    row,
                    p,
                    groups[p],
                    contract,
                    scales,
                    cfg,
                    rules,
                    dir_scales,
                    anchor["panels"][p],
                )
    choice = sealed_write(
        root / "selection.json",
        {
            "plan_sha256": plan["artifact_sha256"],
            "rule": rule["id"],
            "evaluations_sha256": content_hash(rows),
            **choose_on_diagnosis(rows, rule["id"], cfg["practical_nmse_margin"]),
        },
    )
    summary.update(
        selected=choice["selected"],
        diagnostic_id=choice["diagnostic_id"],
        selection_sha256=choice["artifact_sha256"],
    )
    predictions = {}
    for row in rows:
        if row["model"]:
            predictions[row["id"]] = assess(
                row,
                "confirmation",
                groups["confirmation"],
                contract,
                scales,
                cfg,
                rules,
                dir_scales,
                None if row is anchor else anchor["panels"]["confirmation"],
            )
    selected = next((r for r in rows if r["id"] == choice["selected"]), None)
    curves = sealed_write(
        root / "curves.json",
        {
            "selection_sha256": choice["artifact_sha256"],
            "events": {
                r["id"]: {k: r[k] for k in ("time", "targets")}
                for r in groups["confirmation"]
            },
            "predictions": predictions,
        },
    )
    summary.update(
        curves_sha256=curves["artifact_sha256"],
        accepted=bool(selected and selected["eligible"]["confirmation"]),
        decision_reasons=(
            selected["reasons"]["confirmation"]
            if selected
            else ["No repair passed fitting and diagnosis"]
        ),
    )
    return sealed_write(root / "summary.json", summary)
