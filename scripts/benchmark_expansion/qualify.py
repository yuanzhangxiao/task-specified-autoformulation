"""Qualify the design and write the review package (development only).

Run from the repository root with ``PYTHONPATH=src:.``. Writes only into a new
``--output`` folder, reads no official benchmark data and fits no candidate model.

    python -m scripts.benchmark_expansion.qualify --output OUT \
        --template QUALIFICATION.csv [--draft qualify_draft.py] \
        [--odebench strogatz_equations.py] [--workers 10]

``training/`` is computed from the 16 training events only. ``QUALIFICATION.csv``,
``design/`` and the example's ``custodian/`` folder use held-out schedules, laws or
scoring keys and stay on the design side. ``example/learner/`` shows exactly what a
learner receives; nothing else in the package may reach one.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.benchmarks.expansion import (
    answer_key,
    consequences,
    release,
    scoring,
    submission,
    text,
)
from autoformalism.benchmarks.expansion.candidates import project_replay
from autoformalism.benchmarks.expansion.diagnostics import design_report
from autoformalism.benchmarks.expansion.events import training
from autoformalism.benchmarks.expansion.grid import Condition, load
from autoformalism.benchmarks.expansion.holdout import development
from autoformalism.benchmarks.expansion.qualify import training_report
from autoformalism.benchmarks.expansion.simple_controls import forecast
from autoformalism.benchmarks.expansion.simulate import integrate
from autoformalism.benchmarks.expansion.systems import LAWS, ODEBENCH, SYSTEMS
from autoformalism.fitting.public_fitting import _write, content_sha256
from scripts.benchmark_expansion import package

DEVELOPMENT_NOISE_SEED = 20261225  # smoke only; evaluation seeds stay private
EXAMPLES = ("A1_canonical_named_hard", "A1_canonical_named_hard_s4")
PAIRS = [(key, law) for key in SYSTEMS for law in LAWS]


def _json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _write(path, value)


def _csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# -------------------------------------------------------------- independent sources
def draft_check(path: Path) -> dict:
    """Compare training targets with the separately written draft audit (A1-A6)."""
    spec = importlib.util.spec_from_file_location("qualify_draft_review_copy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = {}
    for key in module.SPECS:
        system = SYSTEMS[key]
        mine = integrate(system, "canonical", training(system)).outputs[system.hard[0]]
        gap = np.abs(mine - module.simulate(module.SPECS[key], "DOP853")).max()
        out[key] = {
            "events": len(mine),
            "max_over_training_sd": float(gap / mine.std()),
        }
    return out


def provenance_check(path: Path) -> dict:
    """Every quoted ODEBench entry must equal the pinned source, word for word."""
    if release.file_sha256(path) != ODEBENCH["file_sha256"]:
        raise ValueError("this is not the pinned ODEBench file")
    source, out = path.read_text(), {}
    for key, system in SYSTEMS.items():
        entry = system.provenance["odebench_entry"]
        if entry is None:
            out[key] = "not an ODEBench entry"
            continue
        block = source[source.index(f"'id': {entry},") :]
        eq = re.search(r"'eq': '([^']*)'", block)[1]
        labels = re.search(r"'var_description': '([^']*)'", block)[1]
        constants = json.loads(re.search(r"'consts': (\[.*?\]\])", block)[1])[0]
        p = system.provenance
        same = (p["original"], p["original_labels"], p["original_constants"])
        if same != (eq, labels, constants):
            raise ValueError(f"{key}: provenance differs from entry {entry}")
        out[key] = f"entry {entry} quoted verbatim"
    return out


# --------------------------------------------------------------------- workers
def _training(pair):
    return pair, training_report(SYSTEMS[pair[0]], pair[1])


def _design(pair):
    system = SYSTEMS[pair[0]]
    return pair, design_report(system, pair[1], development(system))


def check_condition(c: Condition, run, scratch: Path) -> dict:
    """Build one planned learner packet and check it as a reader would."""
    system = SYSTEMS[c.system]
    clean = package.clean_training(system, run, c.tier)
    packet = package.learner_packet(c, run, DEVELOPMENT_NOISE_SEED)
    again = package.learner_packet(c, run, DEVELOPMENT_NOISE_SEED)
    folder = release.write_learner(scratch / "learner", packet)
    data = release.training_data(release.read_learner(folder))
    leaks = release.leaks(system, packet, c.naming)
    row = {
        "condition": c.name,
        "stage": c.stage,
        "system": c.system,
        "law": c.law,
        "naming": c.naming,
        "tier": c.tier,
        "noise_percent": c.percent,
        "replicate": c.replicate if c.percent else "",
        "target_stride": c.stride,
        "packet": packet.packet_id,
        "events": len(data.rows),
        "clock_samples": len(data.rows[0].time),
        "readings_per_target": len(next(iter(data.rows[0].targets.values()))),
        "reproducible": packet == again,
        "design_words_in_packet": ";".join(leaks) or "none",
        "replay_max_sd": "",
        "noise_realized_over_declared": "",
        "starts_inputs_clock_exact": "",
    }
    good = packet == again and not leaks
    if c.percent:
        measured, law = package.measured_training(c, clean, DEVELOPMENT_NOISE_SEED)
        found = package.acquisition_check(clean, measured, law)
        ratios = found["realized_over_declared_sd"]
        row["noise_realized_over_declared"] = ";".join(f"{v:.4f}" for v in ratios)
        row["starts_inputs_clock_exact"] = found["starts_inputs_clock_exact"]
        good &= found["starts_inputs_clock_exact"]
        good &= all(0.95 < v < 1.05 for v in ratios)
    else:
        replay = project_replay(system, c.law, c.tier, c.naming, data)
        names = package.rendering(system, c.tier, c.naming)
        worst = max(
            replay["max_abs_difference"][names[k]] / run.outputs[k].std()
            for k in package.tier_outputs(system, c.tier)
        )
        row["replay_max_sd"] = f"{worst:.3g}"
        good &= not replay["failed_rows"] and worst < 1e-5
    view = package.intake_view(folder, scratch / "intake")
    try:
        found = package.frozen_intake(view, packet.task)
        row["frozen_intake"] = found["interface"]
        row["search_assumptions"] = "; ".join(found["assumptions"]) or "none"
        good &= c.stride == 1
    except ValueError:  # the frozen reader has no mask and must not guess
        row["frozen_intake"] = "refused: needs a mask-aware reader"
        row["search_assumptions"] = "not reached"
        good &= c.stride > 1
    row["status"] = "pass" if good else "FAIL"
    return row


def _conditions(key: str) -> list[dict]:
    rows, runs = [], {}
    system = SYSTEMS[key]
    with tempfile.TemporaryDirectory() as tmp:
        for c in load():
            if c.system != key:
                continue
            if c.law not in runs:
                runs[c.law] = integrate(system, c.law, training(system))
            rows.append(check_condition(c, runs[c.law], Path(tmp)))
    return rows


# --------------------------------------------------------------------- the example
def example(root: Path) -> dict:
    """Two learner packets and one custodian folder, verified from disk."""
    grid = {c.name: c for c in load()}
    system, rows = SYSTEMS["A1"], development(SYSTEMS["A1"])
    train = integrate(system, "canonical", training(system))
    held = integrate(system, "canonical", rows)
    out, folders = {}, {}
    for name in EXAMPLES:
        packet = package.learner_packet(grid[name], train, DEVELOPMENT_NOISE_SEED)
        folder = release.write_learner(root / "learner", packet)
        folders[name] = folder
        data = release.training_data(release.read_learner(folder))
        replay = project_replay(system, "canonical", "hard", "named", data)
        out[name] = {
            "folder": folder.name,
            "files": sorted(p.name for p in folder.iterdir()),
            "replay_from_disk": replay,
        }
    custodian = root / "custodian" / EXAMPLES[0]
    key = release.custodian_key(system, "canonical", "named", "hard", train, held, rows)
    seal(custodian / "key.json", key)
    checks = {}
    for phase in package.FUTURE:
        ask, answers = package.future_requests(
            system, held, rows, phase, "hard", "named", folders[EXAMPLES[0]].name
        )
        seal(custodian / "requests" / f"{phase}.json", ask)
        seal(custodian / "answers" / f"{phase}.json", answers)
        ask, answers = (
            read_seal(custodian / kind / f"{phase}.json")
            for kind in ("requests", "answers")
        )
        verified = answer_key.verify(
            ask,
            text.formal_reading(system, "named", "hard"),
            answers,
            packet=folders[EXAMPLES[0]].name,
            phase=phase,
            roles=package.roles(rows, phase),
        )
        fields = {k for r in ask["batch"] for k in r["schedule"]}
        words = {e.event_id for e in rows} | {"canonical", phase}
        checks[phase] = {
            "events": len(ask["batch"]),
            "schedule_fields": sorted(fields),
            "design_words": sorted(w for w in words if w in json.dumps(ask)),
        }
    out["requests"] = checks
    out["scoring"] = scoring_probes(system, train, held, rows, verified)
    receipt = {
        p.relative_to(root).as_posix(): release.file_sha256(p)
        for p in sorted(root.rglob("*.json")) + sorted(root.rglob("*.txt"))
    }
    seal(custodian / "receipt.json", receipt)
    return out


def scoring_probes(system, train, held, rows, key) -> dict:
    """Check and score a perfect, an empty, a failed and a model-free forecast."""
    lookup = {e.event_id: e for e in rows}
    perfect = {
        slot: {"time": a.schedule["time"], "targets": a.targets}
        for slot, a in key.answers.items()
    }
    failed = {slot: {"failed": "solver"} for slot in perfect}
    submissions = {"perfect": perfect, "empty": {}, "all_failed": failed}
    out = {}
    for name, submitted in submissions.items():
        checked = submission.check(key.contract, submitted)
        curves = package.by_event(system, "hard", "named", key, checked)
        out[name] = _tally(system, train, held, rows, lookup, lambda c, f=curves: f)

    def model_free(claim):
        raw = forecast(system, claim, lookup[claim.event], train, training(system))
        needed = consequences.contract(system, held, raw, [claim.output])
        return submission.check(needed, raw)

    out["simple_control"] = _tally(system, train, held, rows, lookup, model_free)
    return out


def _tally(system, train, held, rows, lookup, submitted) -> dict:
    records = []
    for claim in consequences.claims(system):
        sd = float(train.outputs[claim.output].std())
        ref = consequences.reference(system, claim, held, rows, sd)
        simple = forecast(system, claim, lookup[claim.event], train, training(system))[
            claim.event
        ]["targets"][claim.output]
        records += scoring.score(claim, ref, submitted(claim), simple, system.scale)
    return scoring.tally(records)


def optional_presentations(scratch: Path) -> dict:
    """Presentations off the grid: a fixed-count sensor swap and pure renaming."""
    options = [("A8", "named", "swap"), *((k, "renamed", "hard") for k in SYSTEMS)]
    out = {}
    for key, naming, tier in options:
        system = SYSTEMS[key]
        run = integrate(system, "canonical", training(system))
        c = Condition(
            f"{key}_canonical_{naming}_{tier}",
            0,
            key,
            "canonical",
            naming,
            tier,
            0,
            0,
            1,
            False,
        )
        out[c.name] = check_condition(c, run, scratch / c.name)["status"]
    return out


def full_intake(scratch: Path) -> tuple[dict, dict]:
    """Prepare the whole clean roster with the unmodified frozen command."""
    from scripts.formal_tasks import prepare

    clean, runs = [c for c in load() if c.clean], {}
    for c in clean:
        system = SYSTEMS[c.system]
        if (c.system, c.law) not in runs:
            runs[c.system, c.law] = integrate(system, c.law, training(system))
        packet = package.learner_packet(c, runs[c.system, c.law], 0)
        folder = release.write_learner(scratch / "learner", packet)
        package.intake_view(folder, scratch / "public")
    catalog = text.catalog([(SYSTEMS[c.system], c.naming, c.tier) for c in clean])
    (scratch / "catalog.json").write_text(json.dumps(catalog))
    record = prepare.prepare(
        scratch / "prepared", scratch / "public", scratch / "catalog.json"
    )
    kept = {k: record[k] for k in ("documents", "semantics", "events", "curves")}
    return {"presentations": len(record["tasks"]), **kept}, catalog


# ---------------------------------------------------------------------- the sheets
def _num(v: float) -> str:
    return f"{v:.3g}"


def _observed(o: dict) -> str:
    power = ", ".join(f"{k} {v:.3f}" for k, v in o["power"].items() if k[0] in "51")
    if "minimum_gap" in o:
        size = f"minimum gap {o['minimum_gap']:.4g} at t={o['time_of_minimum']:.3g}"
    elif "peak_time" in o:
        size = f"rise {o['rise']:.4g}, fall {o['fall']:.4g}, peak {o['peak_time']:.4g}"
    else:
        size = f"later difference {np.round(o['difference_later_sd'], 3).tolist()} SD"
    return f"{o['check']}: {size}. Excludes: {o['class_excluded']}. Power: {power}"


def _claim_status(claims: list[dict]) -> str:
    """Counts of reference statuses only; no held-out value leaves design/."""
    parts = []
    for c in claims:
        scores = c["scores_of_simple_control"]
        found = Counter(s["reference_status"] for s in scores)
        text_ = ", ".join(f"{v} {k}" for k, v in found.items())
        parts.append(f"{c['claim']}: {text_}")
    return " | ".join(parts)


def sheet_row(template: dict, t: dict, d: dict, draft: dict, conditions) -> dict:
    """One qualification row. The supplied draft columns are kept as they are."""
    s = SYSTEMS[t["system"]]
    op, rng = t["operating_point"], t["input_range"]
    if op["kind"] == "transient":
        stable = "transient experiment (common seed)"
    else:
        stable = (
            f"{op['kind']} at nominal, max Re {op['max_real']:+.3f}; over the input "
            f"range max Re {rng['max_real_eigenvalue']:+.3f}, "
            f"{rng['root_failures']} root failures"
        )
    prior = f"{t['events_in_domain']}/16 training events in domain; {stable}"
    if draft and t["law"] == "canonical" and t["system"] in draft:
        gap = draft[t["system"]]["max_over_training_sd"]
        prior += f"; independent draft agrees within {gap:.1e} SD"
    p = s.provenance
    source = f"{p['source']}. " + "; ".join((*p["corrections"], *p["changes"]))
    start = ", ".join(f"{k}={v:.6g}" for k, v in t["preparation"].items())
    if t["shift_unit"]:
        start += "; start shifts in units of " + ", ".join(
            f"{k}={v:.4g}" for k, v in t["shift_unit"].items()
        )
    mine = [c for c in conditions if (c["system"], c["law"]) == (s.key, t["law"])]
    clean = [c for c in mine if not c["noise_percent"] and c["target_stride"] == 1]
    worst = max(float(c["replay_max_sd"]) for c in clean)
    status = "development; training qualified; not released"
    if "changed_effect" in t:
        e = t["changed_effect"]
        status += (
            f". Law change {e['strength']}: {e['events_peak_above_0.1']}/16 events "
            f"exceed 0.1 SD at some time, {e['events_rms_above_0.1']}/16 in RMS "
            f"(medians {e['median_peak_sd']:.3f} and {e['median_rms_sd']:.3f} SD)"
        )
    weakest = t["excitation"]["smallest_peak_sd"]
    contrasts = Counter(e["contrast"] for e in t["excitation"]["events"])
    note = t["assessment"]["note"]
    linear = d["linear_model"]
    filled = template | {
        "prior_design_check": prior,
        "source_and_changes": source,
        "public_permissions": (
            f"learner gets prompt, task, observation law and training data; targets "
            f"{', '.join(s.hard)}; inputs {', '.join(q.key for q in s.inputs)}"
        ),
        "initialization": f"common hidden preparation: {start}",
        "solver_export_roundtrip": (
            f"DOP853 vs LSODA {_num(t['solver_agreement_max_sd'])} SD; project replay "
            f"of {len(clean)} grid presentations {_num(worst)} SD"
        ),
        "observed_only_control": _observed(t["observed_only_control"]),
        "forecast_observation_manifest": (
            f"{len(mine)} grid conditions, "
            f"{sum(c['status'] == 'pass' for c in mine)} pass; 5% noise SD "
            + ", ".join(f"{k} {_num(t['noise_sd']['5%'][k])}" for k in s.hard)
        ),
        "withheld_consequence": _claim_status(d["claims"]),
        "held_input_assessment_eligibility": t["assessment"]["status"]
        + (f"; {note}" if note else ""),
        "paired_design_and_power": t["assessment"]["paired_design_and_power"],
        "release_status": status,
    }
    rk4 = t["fixed_step_rk4_max_error_sd"]
    return filled | {
        "qualified_training_sd": "; ".join(
            f"{k} {t['training_sd'][k]:.9g}" for k in s.hard
        ),
        "smallest_training_contrast_sd": _num(weakest),
        "training_contrasts": ", ".join(f"{v} {k}" for k, v in contrasts.items()),
        "rk4_one_step_per_sample_error_sd": _num(rk4["1_steps_per_sample"]),
        "coarse_forcing_stride4_error_sd": _num(
            t["coarse_forcing_adapter"]["stride_4_max_error_sd"]
        ),
        "linear_model_heldout_test_nmse": "; ".join(
            f"{k} {_num(v['test_nmse'])}" for k, v in linear.items()
        ),
        "equation_family": s.family,
        "simple_control_outcomes": ", ".join(
            f"{v} {k}"
            for k, v in Counter(
                s_["outcome"]
                for c in d["claims"]
                for s_ in c["scores_of_simple_control"]
            ).items()
        ),
        "clause_statements_needing_separate_evidence": "; ".join(
            f"{x['says']} [{x['kind']}]"
            for c in t["clause_audit"]["clauses"]
            for x in c["conditions_stated_by_the_text"]
        ),
    }


def withheld_rows(designs: dict) -> list[dict]:
    """One line per scored component, with the simple control beside the truth."""
    rows = []
    for (key, law), d in designs.items():
        for c in d["claims"]:
            for s in c["scores_of_simple_control"]:
                unit = c["training_sd"] if s["unit"] == "output" else 1.0

                def shown(v, unit=unit):
                    return "" if v is None else f"{v / unit:.6g}"

                rows.append(
                    {
                        "system": key,
                        "law": law,
                        "claim": c["claim"],
                        "withheld": c["withheld"],
                        "sentence": c["sentence"],
                        "event": c["event"],
                        "control": c["control"],
                        "component": s["component"],
                        "rule": s["rule"],
                        "unit": {
                            "output": "training SD",
                            "time": SYSTEMS[key].time_unit,
                        }.get(s["unit"], s["unit"]),
                        "reference": shown(s["reference"]),
                        "reference_status": s["reference_status"],
                        "simple_control": shown(s["forecast"]),
                        "simple_control_outcome": s["outcome"],
                    }
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--odebench", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out: Path = args.output
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"use a new output folder: {out}")
    out.mkdir(parents=True, exist_ok=True)

    verification = {
        "generator": release.generator_record(),
        "independent_draft": draft_check(args.draft) if args.draft else "not run",
        "provenance": provenance_check(args.odebench) if args.odebench else "not run",
    }
    with ProcessPoolExecutor(args.workers) as pool:
        trainings = dict(pool.map(_training, PAIRS))
        print("training reports", len(trainings), flush=True)
        designs = dict(pool.map(_design, PAIRS))
        print("design reports", len(designs), flush=True)
        conditions = [r for part in pool.map(_conditions, SYSTEMS) for r in part]
        print("grid conditions", len(conditions), flush=True)

    order = {c.name: i for i, c in enumerate(load())}
    conditions.sort(key=lambda r: order[r["condition"]])
    if [r["condition"] for r in conditions] != list(order):
        raise RuntimeError("the condition table does not cover the grid")
    _csv(out / "training" / "CONDITIONS.csv", conditions)
    _json(
        out / "training" / "report.json",
        {f"{k}_{law}": v for (k, law), v in trainings.items()},
    )
    _json(
        out / "design" / "diagnostics.json",
        {f"{k}_{law}": v for (k, law), v in designs.items()},
    )
    _csv(out / "design" / "WITHHELD.csv", withheld_rows(designs))
    for system in SYSTEMS.values():
        m = release.training_manifest(system)
        _json(out / "design" / "manifests" / f"{m['condition']}.json", m)

    with args.template.open(newline="") as stream:
        template = list(csv.DictReader(stream))
    draft = verification["independent_draft"] if args.draft else {}
    _csv(
        out / "QUALIFICATION.csv",
        [
            sheet_row(
                t,
                trainings[t["system"], t["law"]],
                designs[t["system"], t["law"]],
                draft,
                conditions,
            )
            for t in template
        ],
    )
    verification["example"] = example(out / "example")
    with tempfile.TemporaryDirectory() as tmp:
        verification["optional_presentations"] = optional_presentations(Path(tmp))
        roster, catalog = full_intake(Path(tmp) / "roster")
    verification["frozen_intake_of_clean_roster"] = roster
    _json(out / "design" / "formal_catalog.json", catalog)
    records = [
        s
        for d in designs.values()
        for c in d["claims"]
        for s in c["scores_of_simple_control"]
    ]
    verification["simple_control"] = {
        name: scoring.tally(
            r
            for r in records
            if r["withheld"] == withheld
            and (r["component"] == scoring.RESPONSE) == response
        )
        for name, withheld, response in (
            ("withheld_features", True, False),
            ("withheld_responses", True, True),
            ("stated_features", False, False),
            ("stated_responses", False, True),
        )
    }
    verification["conditions"] = dict(Counter(r["status"] for r in conditions))
    _json(out / "verification.json", verification)
    _json(
        out / "files.json",
        {
            p.relative_to(out).as_posix(): release.file_sha256(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
    )
    print(json.dumps(verification["conditions"]), content_sha256(conditions)[:12])


if __name__ == "__main__":
    main()
