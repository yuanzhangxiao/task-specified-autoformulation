"""Replay six archived T2 structures and report sealed public development results."""

from __future__ import annotations

import argparse
import base64
from html import escape
from pathlib import Path
from unittest.mock import Mock, patch

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import run_public_freeze_rehearsal as runner
from scripts.report_bounded_rehearsal import STYLE, link, number
from scripts.report_public_freeze_rehearsal import _figure, _lines, verify_curves
from scripts.report_t2_meal_revision_policy import _table
from scripts.run_bounded_rehearsal import linked

ARCHIVE = Path("output/public-freeze-rehearsal-20261206")
ROOT = Path("output/pathway-construction-rehearsal-20261211-r2")

# Pin the original pre-fit nominations, including both original revision nominees.
ARCHIVED_NOMINATIONS = {
    "bases-0": "887bc5a25fcd5ab6c727e7b2261eed49a38fe525a129f0ec143e370ba07375dc",
    "bases-1": "8c6609a062e0c101cf731de9c84e451a76f777d23e5925e30b6be69211edbe04",
    "revision-roster": (
        "9864e9191577692a8e81b98ef909978b0f636d7a6ccd86c34f10264dc5599547"
    ),
}
ARCHIVED_TRAINING = "997fed385fa766d01338b16672b44d6c82ad7679e958a045f050cbd4ee950fa5"


def _violations(structure: dict) -> set[str]:
    """Compare equivalent path failures even when public requirement IDs changed."""
    meaning = {}
    for claim in structure["mechanisms"]:
        for path in claim["path_evidence"]:
            issue = f"{path['requirement_id']}: {path['status']}"
            meaning[issue] = f"{path['source']} → {path['target']} ({path['status']})"
    return {meaning.get(issue, issue) for issue in structure["violations"]}


def replay_archive(root: Path, archive: Path, public: Path) -> dict:
    """Dispatch the immutable unfitted proposals through the current pre-fit gate."""
    plan = sealed_read(root / "plan.json")
    original = linked(
        archive / "t2-easy" / "training.json", artifact_sha256=ARCHIVED_TRAINING
    )
    historical_plan = linked(archive / "plan.json", artifact_sha256=original["plan"])
    public_inputs = historical_plan["public_training"]["t2-easy"]
    packet = public / original["contract"]["benchmark_id"]
    if plan["public_training"]["t2-easy"] != public_inputs or any(
        runner.digest(packet / name) != val for name, val in public_inputs.items()
    ):
        raise ValueError(
            "Public prompt, specification or training data differs from December 6"
        )
    profile = plan["settings"]["reviewed_profiles"]["t2-easy"]
    contract = runner.load_pathway_contract(packet, profile)
    if (
        content_hash(contract) != plan["reviewed_contracts"]["t2-easy"]
        or runner.runtime_source_hash() != plan["source"]
        or runner.digest(Path(runner.__file__)) != plan["runner"]
    ):
        raise ValueError(
            "Public contract or screening implementation differs from fresh run"
        )
    data = runner.release.load_events(packet, "train", contract)
    fitting = [data[k] for k in original["split"]["fit"]]
    scales = runner.policy.fitting_scales(fitting, contract["targets"])

    cases = {}
    fit = Mock(
        side_effect=AssertionError("Archived invalid candidate reached optimizer")
    )
    with patch.object(
        runner.generator, "_simulate", side_effect=AssertionError("Unexpected rollout")
    ) as rollout:
        for stem, digest in ARCHIVED_NOMINATIONS.items():
            saved = linked(archive / "t2-easy" / f"{stem}.json", artifact_sha256=digest)
            for candidate in saved["result"]:
                key = candidate["id"]
                if key in cases or candidate["fitted"]:
                    raise ValueError("Expected distinct original unfitted nominations")
                result = runner.screened_fit(
                    candidate, fitting, contract, scales, plan["settings"], fit
                )
                evidence = [
                    path
                    for claim in result["structure"]["mechanisms"]
                    for path in claim["path_evidence"]
                ]
                if (
                    result["fit_requested"]
                    or not result.get("failure")
                    or not any(
                        p["source"] == "meal_rate_g_per_min"
                        and p["target"] == "Gp"
                        and p["status"] == "missing_required_path"
                        for p in evidence
                    )
                ):
                    raise ValueError(f"Missing pre-fit meal-path rejection for {key}")
                desc = runner.generator.describe(candidate)
                historical = _violations(original["rows"][key]["structure"])
                current = _violations(result["structure"])
                cases[key] = {
                    "nomination": stem,
                    "stage": original["rows"][key]["stage"],
                    "equations": desc["equations"],
                    "rhs_sources": desc["rhs_sources"],
                    "failure": result["failure"],
                    "historical_violations": sorted(historical),
                    "current_violations": sorted(current),
                    "additional_violations": sorted(current - historical),
                    "prefit": result["prefit"],
                    "fit_requested": result["fit_requested"],
                    "path_evidence": evidence,
                }
    if set(cases) != set(original["rows"]) or len(cases) != 6:
        raise ValueError("Replayed candidates differ from the six archived decisions")
    return sealed_write(
        root / "archived-replay.json",
        {
            "plan": plan["artifact_sha256"],
            "archive_training": original["artifact_sha256"],
            "nominations": ARCHIVED_NOMINATIONS,
            "fitting_events": original["split"]["fit"],
            "training_sha256": public_inputs["train.json"],
            "cases": cases,
            "optimizer_calls": fit.call_count,
            "rollout_calls": rollout.call_count,
        },
    )


def _counts(training: dict, development: dict) -> list[int]:
    """Count distinct nominations, actual fit dispatches and numerical admissions."""
    rows = training["rows"].values()
    first_fits = sum(r["fit_requested"] for r in rows)
    refits = training["refits_requested"]
    if first_fits + refits != training["fits_requested"]:
        raise ValueError("Fit dispatches do not reconcile with training receipt")
    return [
        sum(r["stage"] == "base" for r in rows),
        sum(r["stage"] == "revision" for r in rows),
        sum(not r["fit_requested"] for r in rows),
        first_fits,
        sum(r["admission"]["eligible"] for r in rows),
        refits,
        len(training["shortlist"]),
        len(development["scores"]),
        int(development["primary"] is not None),
    ]


def _linear_rate_gain(model: dict, source: str, receiver: str) -> float | None:
    """Read a signed rate coefficient, including both sides of a contrast."""
    gain = 0.0
    for term in model["terms"][receiver]:
        args = term["channels"]
        if source not in args or term["kind"] == "increment":
            continue
        if term["kind"] not in ("level", "contrast"):
            return None
        gain += term["coefficient"] * (1 if source == args[0] else -1)
    return gain


def _t2_signs(training: dict, key: str) -> str:
    """Expose the signs of rate terms supporting the three public routes."""
    model = training.get("models", {}).get(key)
    if not model or not {"Gp", "I", "U"} <= set(model["targets"]):
        return ""
    memory = model["memory"]
    edges = [("meal_rate_g_per_min", "Gp"), ("Uii", "U")]
    if memory and memory["driver"] == "I" and memory["receiver"] == "U":
        edges.insert(1, (memory["name"], "U"))
    gains = [_linear_rate_gain(model, src, dst) for src, dst in edges]
    text = (
        "<p>These coefficients describe the rate equation with the other terms fixed. "
        "The supplied Uii channel enters a disposal rate-of-change equation. "
        "Physiological separation of disposal into its two components remains open.</p>"
    )
    if gains[0] is not None and gains[0] < 0:
        text += (
            "<p>The negative fitted meal coefficient makes ingestion lower the "
            "glucose rate at fixed supplied auxiliaries. This sign conflicts with a "
            "positive meal-appearance contribution.</p>"
        )
        supplied = set(model.get("supplied", ()))
        if all(set(term["channels"]) <= supplied for term in model["terms"]["Gp"]):
            # With no generated state driving this rate, the conditional change
            # integrates exactly. Other supplied histories and shift endpoints agree.
            text += (
                "<p>For an added 90 g meal pulse, the integrated coefficient gives "
                f"a final Gp change of {90 * gains[0]:.4f} mg/kg with initial "
                "readings and every other supplied trajectory held fixed. This "
                "calculation holds EGP and Gt fixed throughout the intervention. "
                "Their physiological responses require separate equations.</p>"
            )
    if len(edges) == 3 and gains[1] is not None and gains[1] < 0:
        text += (
            "<p>An increase in the insulin-driven memory lowers the fitted "
            "disposal rate of change with other terms fixed.</p>"
        )
    return (
        _table(
            ["Driver", "Receiving rate equation", "Fitted signed coefficient"],
            [
                [src, dst, number(gain) if gain is not None else "Variable"]
                for (src, dst), gain in zip(edges, gains, strict=True)
            ],
        )
        + text
    )


def _candidate_section(training: dict, dev: dict) -> str:
    """Show outcomes for every nomination and equations of every plotted candidate."""
    primary = dev["primary"]
    forecast_ids = list(dict.fromkeys(k for k in (primary, dev["diagnostic"]) if k))
    result = []
    for k, row in training["rows"].items():
        admission = row["admission"]
        if k == primary:
            status = "Primary forecast"
        elif k == dev["diagnostic"]:
            status = "Diagnostic forecast · " + ", ".join(admission["reasons"])
        elif k in dev["scores"]:
            status = "Compared on validation"
        elif k in training["refits"]:
            status = ", ".join(training["refits"][k]["reasons"]) or "Admitted to refit"
        else:
            status = row.get("failure") or ", ".join(admission["reasons"])
        result.append(
            [
                k,
                row["stage"],
                row["prefit"]["status"].replace("_", " "),
                number(row.get("fit", {}).get("mean")),
                number(row.get("confirmation", {}).get("mean")),
                number(dev["scores"].get(k, {}).get("mean")),
                status,
            ]
        )
    html = _table(
        [
            "Candidate",
            "Stage",
            "Pre-fit decision",
            "Fit NMSE",
            "Confirmation NMSE",
            "Validation NMSE",
            "Outcome",
        ],
        result,
    )
    diagnosis = training.get("diagnosis", {})
    if diagnosis.get("target"):
        why = diagnosis.get("feature") or diagnosis["status"].replace("_", " ")
        html += (
            f"<p>Training selected {escape(training['parent'])} for revision. "
            f"The diagnosis concerned {escape(diagnosis['target'])} "
            f"({escape(why.replace('_', ' '))}).</p>"
        )
    shape_rows = []
    for key, row in training["rows"].items():
        if "protected_revision" in row:
            check = row["protected_revision"]
            regressions = ", ".join(
                f"{item['event']} {item['target']} {item['feature'].replace('_', ' ')}"
                for item in check["lost"]
            )
            shape_rows.append(
                [
                    key,
                    ", ".join(check["fixed_events"]) or "—",
                    regressions or "—",
                    "Passed" if check["eligible"] else "Failed",
                ]
            )
    if shape_rows:
        html += "<h3>Revision checks on confirmation events</h3>" + _table(
            [
                "Candidate",
                "Events fixing the diagnosed shape",
                "Previously passing checks lost",
                "Protected shape decision",
            ],
            shape_rows,
        )
    witnesses = [
        [
            k,
            stage,
            w.get("kind", "equal upstream histories").replace("_", " "),
            w["target"],
            ", ".join(w["events"]),
            number(w.get("max_error_lower_bound", w.get("minimum_one_event_error"))),
            number(w["pointwise_tolerance"]),
        ]
        for stage, rows in (
            ("Initial", training["rows"]),
            ("Refit", training["refits"]),
        )
        for k, row in rows.items()
        for w in row.get("prefit", {}).get("witnesses", [])
    ]
    if witnesses:
        html += "<h3>Pre-fit evidence from training events</h3>" + _table(
            [
                "Candidate",
                "Fit stage",
                "Contradiction",
                "Target",
                "Training events",
                "Lower bound on pointwise error",
                "Registered tolerance",
            ],
            witnesses,
        )
    if not forecast_ids and training.get("parent"):
        # Show the latest stage reached, including a rejected all-training refit.
        parent = next(iter(sorted(training["refits"])), training["parent"])
        row = training["rows"][parent]
        label = "Fitting-partition equations" if "fit" in row else "Proposed equations"
        html += f"<h3>{label} · {escape(parent)}</h3>"
        html += f"<pre>{escape(_lines(row['description']['equations']))}</pre>"
    for key in forecast_ids:
        desc = dev["descriptions"][key]
        equations = "\n".join(_lines(desc[k]) for k in ("equations", "initializations"))
        html += (
            f"<h3>Fitted equations · {escape(key)}</h3><pre>{escape(equations)}</pre>"
        )
        stru = training["refits"][key]["structure"]
        paths = []
        assigned = {
            p["requirement_id"]: " → ".join(p["path"])
            for p in stru.get("assigned_routes", {}).get("routes", [])
        }
        for claim in stru["mechanisms"]:
            evidence = claim["path_evidence"]
            summary = ", ".join(
                f"{p['source']} → {p['target']} ({p['status'].replace('_', ' ')})"
                for p in evidence
            )
            witnesses = ", ".join(
                " → ".join(p["witness"]) for p in evidence if p["witness"]
            )
            paths.append(
                [
                    claim["text"],
                    summary or "No executable path check",
                    assigned.get(claim["id"]) or witnesses or "—",
                    claim["assessment"].replace("_", " "),
                ]
            )
        html += _table(
            [
                "Public requirement",
                "Graph check",
                "Assigned or witnessed path",
                "Attribution",
            ],
            paths,
        )
        html += _t2_signs(training, key)
        scores = dev["scores"][key]
        html += _table(
            ["Target", "Validation NMSE"],
            [[k, number(v)] for k, v in scores["by_target"].items()],
        )
        issues = scores.get("hard_issues", [])
        if issues:
            html += "<p>Validation domain or rollout issues</p>" + _table(
                ["Event", "Target", "Issue", "Minimum if sampled"],
                [(*issue, "—") if len(issue) == 3 else issue for issue in issues],
            )
    return html


def _validation_plot(root: Path, name: str, training: dict, dev: dict) -> str:
    """Keep an exportable PNG and embed it so the report also opens by itself."""
    if not (dev["primary"] or dev["diagnostic"]):
        return "<p>No model advanced to a validation trajectory comparison.</p>"
    path = root / f"{name}-validation.png"
    _figure(path, training, dev)
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        "<figure><img alt='Observed and forecast public validation curves' "
        f"src='data:image/png;base64,{encoded}'></figure>"
    )


def render(root: Path) -> Path:
    """Verify the sealed barrier and derive the entire report from result receipts."""
    plan = sealed_read(root / "plan.json")
    rosters = linked(root / "rosters.json", plan=plan["artifact_sha256"])
    summary = linked(root / "summary.json", rosters=rosters["artifact_sha256"])
    replay = linked(root / "archived-replay.json", plan=plan["artifact_sha256"])
    if summary["test_data_opened"] is not False:
        raise ValueError("Report requires a public development rehearsal")
    settings = plan["settings"]
    counts, sections = [], []
    for name in ("t2-easy", "cstr-hard"):
        train = linked(
            root / name / "training.json",
            artifact_sha256=rosters["tasks"][name],
            plan=plan["artifact_sha256"],
        )
        dev = linked(
            root / name / "development.json",
            training=train["artifact_sha256"],
            artifact_sha256=summary["tasks"][name]["development"],
        )
        verify_curves(train, dev)
        title = {"t2-easy": "T2-easy", "cstr-hard": "CSTR-hard"}[name]
        counts.append([title, *_counts(train, dev)])
        primary, diagnostic = dev["primary"], dev["diagnostic"]
        detail = ""
        if not primary and diagnostic:
            row = train["rows"][diagnostic]
            score = dev["scores"][diagnostic]["mean"]
            confirm = row["confirmation"]["mean"]
            detail = (
                f"<p>The diagnostic had validation NMSE {number(score)}. "
                f"Its confirmation NMSE was {number(confirm)} against the registered "
                f"ceiling of {number(settings['max_mean_nmse'])}. "
            )
            lost = row.get("protected_revision", {}).get("lost", [])
            if lost:
                lost_checks = ", ".join(
                    f"{c['target']} {c['feature'].replace('_', ' ')} on {c['event']}"
                    for c in lost
                )
                detail += f"It lost the previously passing {escape(lost_checks)} check."
            detail += "</p>"
        elif not primary:
            for refit in train["refits"].values():
                for w in refit.get("prefit", {}).get("witnesses", [])[:1]:
                    if "max_error_lower_bound" in w:
                        unit = train["contract"]["units"].get(w["target"], "")
                        detail += (
                            "<p>Before the all-training refit, the recorded training "
                            f"events forced a pointwise error of at least "
                            f"{number(w['max_error_lower_bound'])} {escape(unit)} "
                            f"on {escape(w['target'])} for at least one event. "
                            f"The tolerance was {number(w['pointwise_tolerance'])} "
                            f"{escape(unit)}. This blocked the refit.</p>"
                        )
        decision = f"Primary forecast · {primary}" if primary else "Abstained"
        if diagnostic and diagnostic != primary:
            decision += f". Diagnostic forecast · {diagnostic}"
        sections.append(
            f"<section id='{escape(name)}'><h2>{escape(title)}</h2>"
            f"<p><b>{escape(decision)}</b></p>"
            + detail
            + _validation_plot(root, name, train, dev)
            + _candidate_section(train, dev)
            + f"<p>{link(name + '/training.json', 'Training decisions')} · "
            + f"{link(name + '/development.json', 'Validation receipt')}"
            + "</p></section>"
        )
    stages = _table(
        [
            "Task",
            "Base",
            "Revision",
            "Rejected pre-fit",
            "Initial fits",
            "Training admissions",
            "All-training refits",
            "Primary-eligible after refit",
            "Validation models",
            "Primaries",
        ],
        counts,
    )
    regression = _table(
        [
            "Archived candidate",
            "Stage",
            "Rejected paths",
            "Additional violations",
            "Gate decision",
        ],
        [
            [
                key,
                r["stage"],
                ", ".join(
                    f"{p['source']} → {p['target']}"
                    for p in r["path_evidence"]
                    if p["status"].startswith("missing")
                ),
                ", ".join(r["additional_violations"]) or "—",
                r["failure"],
            ]
            for key, r in replay["cases"].items()
        ],
    )
    page = (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width">'
        f"<title>Public pathway rehearsal</title><style>{STYLE}</style><main>"
        "<h1>Public pathway rehearsal</h1>"
        "<p>Public validation NMSE weights targets and events equally, "
        "using target scales fixed on the fitting events. The development validation "
        "events have appeared in earlier studies. Physiological attribution of T2 "
        "components and attribution of CSTR reaction heat remain unresolved.</p>"
        "<h2>Construction and selection counts</h2>"
        f"<p>The budget was {settings['max_fits_per_task']} fits per task, including "
        "all-training refits. Numerical admission required complete forecasts within "
        "the sampled target domains and mean NMSE at most "
        f"{number(settings['max_mean_nmse'])} on both fitting and confirmation.</p>"
        f"{stages}"
        + "".join(sections)
        + f"<h2>December 6 regression</h2><p>The pre-fit gate rejected "
        f"{len(replay['cases'])} archived T2 nominations. Replay recorded "
        f"{replay['optimizer_calls']} optimizer calls and {replay['rollout_calls']} "
        f"trajectory rollouts. Each candidate omitted the meal input from every "
        f"causal path to plasma glucose.</p>{regression}"
        f"<p>{link('archived-replay.json', 'Archived equations and gate decisions')}"
        f" · {link('summary.json', 'Sealed run summary')}</p></main></html>"
    )
    path = root / "REPORT.html"
    path.write_text(page)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--public", type=Path, default=runner.PUBLIC)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay-only", action="store_true")
    mode.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    if not args.render_only:
        receipt = replay_archive(args.root, args.archive, args.public)
    print(receipt["artifact_sha256"] if args.replay_only else render(args.root))
