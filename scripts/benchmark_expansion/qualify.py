"""Training-only qualification, manifests and one verified public/private example.

Run from the repository root with ``PYTHONPATH=src:.``. Writes only into
``--output``; it reads no official benchmark data, validation or test files of
the frozen suite, and calls no fitted model.

    python -m scripts.benchmark_expansion.qualify --output OUT \
        --template QUALIFICATION.csv [--draft PATH/qualify_draft.py]
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.benchmarks.expansion import consequences
from autoformalism.benchmarks.expansion.candidates import project_replay, tier_outputs
from autoformalism.benchmarks.expansion.events import events
from autoformalism.benchmarks.expansion.qualify import qualify
from autoformalism.benchmarks.expansion.release import (
    condition,
    file_sha256,
    public_split,
    source_identity,
    training_manifest,
    write_example,
)
from autoformalism.benchmarks.expansion.simulate import integrate
from autoformalism.benchmarks.expansion.systems import LAWS, SYSTEMS
from autoformalism.fitting.public_fitting import _write, content_sha256
from autoformalism.schemas.public_fitting import PublicSplit

EXAMPLE = ("A1", "canonical", "named", "hard")
DEVELOPMENT_NOISE_SEED = (
    20261225  # development smoke only; evaluation seeds stay private
)


def _json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _write(path, value)


def independent_draft_check(path: Path) -> dict:
    """Compare training targets with the separately written draft audit (A1-A6)."""
    spec = importlib.util.spec_from_file_location("qualify_draft_review_copy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = {}
    for key in ("A1", "A2", "A3", "A4", "A5", "A6"):
        system = SYSTEMS[key]
        manifest = events(system)
        run = integrate(system, "canonical", manifest)
        train = [run.column(e.event_id) for e in manifest if e.split == "train"]
        mine = run.outputs[system.hard[0]][train]
        theirs = module.simulate(module.SPECS[key], "DOP853")
        out[key] = {
            "max_abs_difference": float(np.abs(mine - theirs).max()),
            "max_over_training_sd": float(np.abs(mine - theirs).max() / mine.std()),
            "events": len(train),
        }
    return out


def example(root: Path) -> dict:
    """Write the sealed example, then verify it from disk with the project reader."""
    from scripts.benchmark_observations import Draw, training_condition

    system = SYSTEMS[EXAMPLE[0]]
    law, naming, tier = EXAMPLE[1:]
    manifest = events(system)
    run = integrate(system, law, manifest)
    clean = public_split(system, run, manifest, "train", tier, naming)
    _, observation = training_condition(
        clean, Draw(condition(system, law, naming, tier), 0, 0, 0)
    )
    receipt = write_example(root, system, observation, law, naming, tier)
    again = write_example(
        root, system, observation, law, naming, tier
    )  # resume must be identical
    if again != receipt:
        raise RuntimeError("example resume changed")

    # Reader round trip from the files on disk.
    checks = {}
    for name in ("train", "val"):
        split = PublicSplit.model_validate(read_seal(root / "public" / f"{name}.json"))
        if split.fingerprint != content_sha256(
            read_seal(root / "public" / f"{name}.json")["rows"]
        ):
            raise RuntimeError("fingerprint differs from rows")
        checks[name] = project_replay(system, law, tier, naming, split)
    key = read_seal(root / "private" / "key.json")
    test = read_seal(root / "private" / "test.json")
    ids = [e.event_id for e in manifest if e.split == "test"]
    stored = np.array([r["targets"][system.hard[0]] for r in test["rows"]])
    fresh = np.array([key["trajectories"][i]["outputs"][system.hard[0]] for i in ids])
    public_text = "".join(
        (root / "public" / n).read_text()
        for n in ("specification.json", "task.json", "proposer_prompt.txt")
    )
    hidden = [q.key for q in system.states if q.key not in tier_outputs(system, tier)]
    hidden_arrays = [
        np.asarray(key["trajectories"][e.event_id]["states"][h])
        for e in manifest
        for h in hidden
    ]
    rows_ok, arrays_ok = True, True
    for name in ("train", "val"):
        for r in read_seal(root / "public" / f"{name}.json")["rows"]:
            rows_ok &= (
                set(r["targets"]) == set(tier_outputs(system, tier))
                and not r["auxiliaries"]
            )
            rows_ok &= set(r["external_inputs"]) == {q.key for q in system.inputs}
            for values in (*r["targets"].values(), *r["external_inputs"].values()):
                arrays_ok &= not any(
                    np.array_equal(np.asarray(values), h) for h in hidden_arrays
                )
    public_checks = {
        "rows_carry_only_declared_channels": bool(rows_ok),
        "no_hidden_trajectory_in_public_arrays": bool(arrays_ok),
        "law_constants_absent_from_public_text": not any(
            c in public_text for c in ("0.15", "tanh", "0.64")
        ),
        "withheld_sentence_absent_from_prompt": consequences.DEFINITIONS[system.key][
            "sentence"
        ]
        not in public_text,
        "test_targets_absent_from_public_folder": not any(
            (root / "public" / n).exists() for n in ("test.json", "key.json")
        ),
    }
    return {
        "condition": condition(system, law, naming, tier),
        "receipt": receipt,
        "resume_identical": True,
        "project_replay_from_disk": checks,
        "private_test_matches_key": float(np.abs(stored - fresh).max()),
        "public_files": sorted(p.name for p in (root / "public").iterdir()),
        "private_files": sorted(p.name for p in (root / "private").iterdir()),
        "public_checks": public_checks,
    }


def noise_smoke(example_root: Path, scratch: Path) -> dict:
    """5% condition via the shared generator: SD, exact starts, resume, refusal."""
    from scripts.benchmark_observations import Draw, generate

    source = example_root / "public" / "train.json"
    draw = Draw(
        condition(SYSTEMS[EXAMPLE[0]], *EXAMPLE[1:]), DEVELOPMENT_NOISE_SEED, 0, 5
    )
    out = scratch / "noise_5pct_r0"
    first = generate(source, out, draw)
    second = generate(source, out, draw)
    clean = PublicSplit.model_validate(read_seal(source))
    noisy = PublicSplit.model_validate(read_seal(out / "public" / "train.json"))
    law = read_seal(out / "public" / "observation.json")
    name = next(iter(clean.rows[0].targets))
    residual = np.concatenate(
        [
            np.asarray(n.targets[name][1:]) - np.asarray(c.targets[name][1:])
            for n, c in zip(noisy.rows, clean.rows, strict=True)
        ]
    )
    exact_starts = all(
        n.targets[name][0] == c.targets[name][0]
        for n, c in zip(noisy.rows, clean.rows, strict=True)
    )
    exact_inputs = all(
        n.external_inputs == c.external_inputs and n.time == c.time
        for n, c in zip(noisy.rows, clean.rows, strict=True)
    )
    try:
        generate(source, out, Draw(draw.system, draw.seed, 0, 10))
        refused = False
    except ValueError:
        refused = True
    return {
        "declared_sd": law["target_sd"][name],
        "realized_sd": float(residual.std()),
        "realized_over_declared": float(residual.std() / law["target_sd"][name]),
        "exact_starts": exact_starts,
        "exact_inputs_and_clock": exact_inputs,
        "resume_identical": first == second,
        "changed_plan_refused": refused,
        "seed_note": "development smoke seed; evaluation draws use private seeds",
    }


def _fmt(v: float) -> str:
    return f"{v:.3g}"


def row(template: dict, q: dict, draft: dict | None) -> dict:
    """Fill one qualification row; keep the draft columns as supplied."""
    s = SYSTEMS[q["system"]]
    op, rng, obs = q["operating_point"], q["input_range"], q["observed_only_control"]
    names = ", ".join(s.hard)
    hidden = ", ".join(k.key for k in s.states if k.key not in s.hard)
    rt = q.get("export_roundtrip", {})
    w = q["withheld_consequence"]
    if op.get("kind") == "transient":
        stab = "transient experiment (common seed)"
    else:
        stab = (
            f"{op['kind']} at nominal, max Re {op['max_real']:+.3f}; over input range "
            "max "
            f"Re {rng['max_real_eigenvalue']:+.3f}, root failures "
            f"{rng['root_failures']}"
        )
    prior = (
        "requalified from frozen manifest "
        f"({q['events']['train']}/{q['events']['validation']}/{q['events']['test']} "
        f"+ {q['events']['control']} private control); "
        f"{q['domain_valid_events']}/{q['domain_total_events']} "
        f"events finite and in domain; {stab}"
    )
    if draft and q["law"] == "canonical":
        prior += (
            "; independent draft implementation agrees to "
            f"{draft['max_over_training_sd']:.1e} "
            "SD"
        )
    changes = "; ".join(s.provenance["changes"])
    perm = (
        f"targets {names} (full clock, exact starts); inputs "
        f"{', '.join(i.key for i in s.inputs)} "
        f"(knots); hidden {hidden}; auxiliaries none"
    )
    init = "common hidden preparation " + ", ".join(
        f"{k}={v:.6g}" for k, v in q["preparation"].items()
    )
    if q["shift_unit"]:
        init += "; observed start shifts in units " + ", ".join(
            f"{k}={v:.4g}" for k, v in q["shift_unit"].items()
        )
    solver = f"DOP853 vs LSODA {_fmt(q['solver_agreement']['max_over_training_sd'])} SD"
    if rt:
        parts = [f"{k} {_fmt(v['max_over_training_sd'])} SD" for k, v in rt.items()]
        solver += (
            "; project reader+simulator replay of exported train split: "
            + ", ".join(parts)
        )
    if obs["check"].startswith("order"):
        oc = (
            f"order reversal: min gap {obs['minimum_gap']:.4g} at "
            f"t={obs['time_of_minimum']:.3g} "
            f"(start gap {obs['initial_gap']:.4g}); power at 5% "
            f"{obs['power']['5%_stride1']:.3f}, "
            f"10% {obs['power']['10%_stride1']:.3f}, 5% stride 4 "
            f"{obs['power']['5%_stride4']:.3f}"
        )
        if not obs["reversed"]:
            oc = "NO reversal beyond numerical precision; " + oc
    elif obs["check"].startswith("monotonicity"):
        oc = (
            f"monotonicity under constant contact: rise {obs['rise']:.4g}, fall "
            f"{obs['fall']:.4g}, "
            f"peak day {obs['peak_time']:.0f}; power at 5% "
            f"{obs['power']['5%_stride1']:.3f}, "
            f"10% stride 4 {obs['power']['10%_stride4']:.3f}"
        )
    else:
        oc = f"not applicable: {obs['reason']}"
    sd = q["training_sd"]
    fom = (
        "clean; target noise 1/5/10% of clean training SD (5% SD: "
        + ", ".join(f"{k} {_fmt(q['noise_sd']['5%'][k])}" for k in s.hard)
        + (
            "); strides 2 and 4 keep start and end (301/151 samples); mask "
            "representation "
            "pending"
        )
    )
    ref = w["reference"]
    if w.get("reference_in_training_sd") is not None:
        wc = (
            f"{w['sentence']} [{w['event']} vs {w['control']}: {ref['value']:.4g} = "
            f"{w['reference_in_training_sd']:+.3f} "
            f"SD{'; WEAK' if w['weak_design'] else ''}]"
        )
    else:
        wc = (
            f"{w['sentence']} [{w['event']} vs {w['control']}: peak delay "
            f"{ref['value']:.0f} "
            f"{ref['unit']}, rise after release {ref['rise_after_release']:.3g}]"
        )
    status = "development: qualified training-only; not released"
    if q["law"] == "changed":
        ce = q["changed_effect"]
        status += (
            f"; changed law moves {ce['events_above_0.1_sd']}/16 training events by "
            ">0.1 "
            f"SD (median {ce['median']:.3f} SD)"
        )
    note = q["assessment"]["note"]
    eligibility = q["assessment"]["status"] + (f"; {note}" if note else "")
    filled = dict(template)
    filled.update(
        {
            "prior_design_check": prior,
            "source_and_changes": f"{s.provenance['source']}. {changes}",
            "public_permissions": perm,
            "initialization": init,
            "solver_export_roundtrip": solver,
            "observed_only_control": oc,
            "forecast_observation_manifest": fom,
            "withheld_consequence": wc,
            "held_input_assessment_eligibility": eligibility,
            "paired_design_and_power": q["assessment"]["paired_design_and_power"],
            "release_status": status,
        }
    )
    extra = {
        "qualified_training_sd": "; ".join(f"{k} {sd[k]:.6g}" for k in s.hard),
        "qualified_gap_min": f"{obs['minimum_gap']:.6g}"
        if "minimum_gap" in obs
        else "",
        "observed_only_power_p5": f"{obs['power']['5%_stride1']:.4f}"
        if "power" in obs
        else "",
        "observed_only_power_p5_stride4": f"{obs['power']['5%_stride4']:.4f}"
        if "power" in obs
        else "",
        "solver_max_over_sd": _fmt(q["solver_agreement"]["max_over_training_sd"]),
        "roundtrip_max_over_sd": _fmt(
            max(v["max_over_training_sd"] for v in rt.values())
        )
        if rt
        else "",
        "changed_vs_canonical_median_sd": f"{q['changed_effect']['median']:.3f}"
        if q["law"] == "changed"
        else "",
        "weak_events": ";".join(q["excitation"]["weak"]) or "none",
        "withheld_reference_sd": f"{w['reference_in_training_sd']:+.3f}"
        if w.get("reference_in_training_sd") is not None
        else "",
    }
    return {**filled, **extra}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--template",
        required=True,
        type=Path,
        help="QUALIFICATION.csv from the review packet",
    )
    parser.add_argument(
        "--draft",
        type=Path,
        help="review copy of qualify_draft.py for the independent check",
    )
    args = parser.parse_args()
    out: Path = args.output
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"use a new output folder: {out}")
    out.mkdir(parents=True, exist_ok=True)

    draft = independent_draft_check(args.draft) if args.draft else {}
    _json(out / "independent_draft_check.json", draft)

    results = {}
    for key, system in SYSTEMS.items():
        for law in LAWS:
            results[f"{key}_{law}"] = qualify(system, law)
            print(f"qualified {key} {law}", flush=True)
    _json(
        out / "qualification.json",
        {"source_sha256": source_identity(), "results": results},
    )

    for system in SYSTEMS.values():
        m = training_manifest(system)
        _json(out / "manifests" / f"{m['condition']}.json", m)

    ex = example(out / "example" / condition(SYSTEMS[EXAMPLE[0]], *EXAMPLE[1:]))
    with tempfile.TemporaryDirectory() as tmp:
        ex["noise_smoke_5pct"] = noise_smoke(
            out / "example" / condition(SYSTEMS[EXAMPLE[0]], *EXAMPLE[1:]), Path(tmp)
        )
    _json(out / "example_verification.json", ex)

    with args.template.open(newline="") as stream:
        template = list(csv.DictReader(stream))
    rows = []
    for t in template:
        q = results[f"{t['system']}_{t['law']}"]
        rows.append(row(t, q, draft.get(t["system"])))
    with (out / "QUALIFICATION.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    shutil.copy(args.template, out / "QUALIFICATION_template.csv")
    _json(
        out / "files.json",
        {
            p.relative_to(out).as_posix(): file_sha256(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
    )
    print(
        json.dumps(
            {"rows": len(rows), "example": ex["condition"], "output": str(out)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
