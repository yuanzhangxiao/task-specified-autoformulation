"""Test failure-directed equation expansion on a partially observed forced sensor."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from scipy.signal import lfilter

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import witness_revision as revision
from scripts.check_equation_shape_nomination import filtered

DEFAULT = Path(__file__).resolve().parents[1] / "output/t2-witness-revision-v1"
NAMES = ("a", "b")
LAWS = ("linear", "gate_a", "gate_b", "aliased", "hidden_gate")
EVENTS = {"fit": 8, "select": 4, "held": 4}
N_SEEDS = 12
N_TIME = 145
NOISE = 0.012
SATURATION = (0, 0.0625, 0.125, 0.25, 0.5, 1, 2, 4, 16)
MODULATION = tuple(np.linspace(-1.0, 1.0, len(SATURATION)).tolist())


def events(law: str, seed: int, role: str) -> tuple[np.ndarray, np.ndarray]:
    """Draw three input pulses per driver with overlapping or shifted exposure."""
    if law not in LAWS or role not in EVENTS or seed < 0:
        raise ValueError("Unknown observation law, role or seed")
    rng = np.random.default_rng(
        np.random.SeedSequence([9081, seed, list(EVENTS).index(role)])
    )
    x = np.zeros((2, EVENTS[role], N_TIME))
    for group in x:
        for xs in group:
            for center in (20, 57, 95):
                onset = center + rng.integers(-9, 6)
                duration = rng.integers(9, 24)
                amplitude = rng.uniform(0.2, 4.5)
                xs[onset : onset + duration] = amplitude
    if law == "aliased":
        x[1] = x[0]
    first = int(law == "gate_b")
    drive = x[first].copy()
    factor = x[1 - first]
    if law == "hidden_gate":
        # An additional, unobserved modifier memory falls outside either grammar level.
        f = np.exp(-1 / 20.0)
        factor = lfilter([1 - f], [1, -f], factor, axis=-1)
    if law != "linear":
        drive *= 1 - 0.90 * factor / (1 + factor)
    # 4 z' = input - z, 9 y' = z - y. Observe post-interval y; z stays hidden.
    y = filtered(2.4 * drive + 0.55 * x[1 - first])
    return x, y + rng.normal(0, NOISE, size=y.shape)


def columns(x: np.ndarray, model: dict) -> np.ndarray:
    """Integrate each unit-gain drive through the known, causal sensor filters."""
    inputs = x.copy()
    if model["edit"] is not None:
        edit = revision.Edit(**model["edit"])
        j = NAMES.index(edit.source)
        inputs[j] = edit.apply(dict(zip(NAMES, x, strict=True)), model["coefficient"])
    return filtered(inputs)


def fit_gains(x: np.ndarray, y: np.ndarray, edit: dict | None, coef: float) -> tuple:
    """Solve the nonnegative gains exactly for each proposed nonlinear coefficient."""
    model = {"edit": edit, "coefficient": float(coef)}
    cols = columns(x, model)
    design = cols.reshape(2, -1).T
    gains = nnls(design, y.ravel())[0]
    model["gains"] = gains.tolist()
    return model, np.einsum("i,iet->et", gains, cols)


def scores(y, predicted, variance):
    """Use the unchanged peak scorer, plus a level and a final-window guard."""
    result = []
    time = np.arange(1.0, N_TIME + 1)
    for observed, simulated in zip(y, predicted, strict=True):
        witness = revision.peak_witness(
            time,
            observed,
            simulated,
            onset=1.0,
            prominence=0.24,
            timing=4.0,
            height=max(0.1, 0.10 * np.ptp(observed)),
        )
        tail = (
            abs(simulated[-1] - observed[-1]) <= 0.15
            and abs((simulated[-1] - simulated[-21]) - (observed[-1] - observed[-21]))
            <= 0.15
        )
        result.append(
            {
                "loss": float(witness["loss"]),
                "peak_pass": bool(witness["passed"]),
                "recovery_pass": bool(tail),
                "counts": witness["counts"],
                "nmse": float(np.mean((observed - simulated) ** 2) / variance),
                "witness": witness,
            }
        )
    return result


def rank(results: list[dict]) -> tuple:
    """Compare complete event matches first, then discrepancy size and curve error."""
    return (
        sum(not (v["peak_pass"] and v["recovery_pass"]) for v in results),
        float(np.mean([v["loss"] for v in results])),
        float(np.mean([v["nmse"] for v in results])),
    )


def evidence(parent: list[dict], trial: list[dict]) -> dict:
    """Require a witness improvement while protecting curve quality and recovery."""
    supported = revision.support(
        [v["loss"] for v in parent], [v["loss"] for v in trial]
    )
    supported["supported"] = bool(
        supported["supported"]
        and rank(trial)[0] <= rank(parent)[0]
        and sum(v["recovery_pass"] for v in trial)
        >= sum(v["recovery_pass"] for v in parent)
        and rank(trial)[2] <= rank(parent)[2] + 1e-12
    )

    return supported


def fit_profiles(x, y, variance, parent_scores) -> tuple[dict, dict]:
    """Supply an analytic two-gain fit and event scores to the shared controller."""
    witnesses = [s["witness"] for s in parent_scores]
    fitted = {}

    def profile(edit):
        values = SATURATION if edit.kind == "saturate" else MODULATION
        best = None
        for val in values:
            spec = {"kind": edit.kind, "source": edit.source, "modifier": edit.modifier}
            model, simulated = fit_gains(x, y, spec, val)
            result = scores(y, simulated, variance)
            key = (*rank(result), abs(val))
            if best is None or key < best[0]:
                best = key, model, result
        key, model, result = best
        fitted[edit.key] = model
        return {
            "support": evidence(parent_scores, result),
            "rank": list(key[:-1]),
            "resolved": key[0] == 0,
        }

    decisions = revision.expand_and_rank(NAMES, witnesses, profile, width=2)
    return fitted, decisions


def measure_models(models, x, y, variance) -> dict:
    return {
        name: scores(y, np.einsum("i,iet->et", m["gains"], columns(x, m)), variance)
        for name, m in models.items()
    }


def decision(law: str, seed: int) -> dict:
    """Fit on eight events, then decide the restricted and expanded policies on four."""
    x, y = events(law, seed, "fit")
    variance = float(np.var(y))
    parent, pred = fit_gains(x, y, None, 0)
    parent_scores = scores(y, pred, variance)
    models, controller = fit_profiles(x, y, variance, parent_scores)
    models["linear"] = parent
    shortlists = {
        "restricted": controller["stages"][0]["shortlist"]
        if controller["stages"]
        else [],
        "expanded": controller["shortlist"],
    }
    choices, aliases = {}, {}
    select_x, select_y = events(law, seed, "select")
    used = {"linear"}.union(*(set(s) for s in shortlists.values()))
    selection = measure_models(
        {k: models[k] for k in sorted(used)}, select_x, select_y, variance
    )
    for policy, branch in shortlists.items():
        passing = [
            k
            for k in branch
            if evidence(selection["linear"], selection[k])["supported"]
        ]
        best = min(passing, key=lambda k: (rank(selection[k]), k), default="linear")
        tied = [
            k
            for k in passing
            if np.allclose(
                rank(selection[k]), rank(selection[best]), rtol=1e-10, atol=1e-12
            )
        ]
        choices[policy] = sorted(tied)[0] if tied else best
        aliases[policy] = sorted(tied)
    return {
        "law": law,
        "seed": seed,
        "variance": variance,
        "models": models,
        "choices": choices,
        "tied": aliases,
        "shortlists": shortlists,
        "controller": controller,
        "generated": sorted(k for k in models if k != "linear"),
        "gain_fits": 1 + 9 * (len(models) - 1),
        "fit_parent_counts": [s["counts"] for s in parent_scores],
        "selection": {k: list(rank(v)) for k, v in selection.items()},
    }


def assess(dec: dict) -> dict:
    """Open held forcing only after both policies and coefficient vectors freeze."""
    x, y = events(dec["law"], dec["seed"], "held")
    names = {"linear": "linear", **dec["choices"]}
    vals = measure_models(
        {k: dec["models"][k] for k in sorted(set(names.values()))},
        x,
        y,
        dec["variance"],
    )
    return {
        policy: {
            "joint_passes": sum(v["peak_pass"] and v["recovery_pass"] for v in vals[k]),
            "nmse": rank(vals[k])[2],
            "peak_failures": [v["counts"] for v in vals[k]],
        }
        for policy, k in names.items()
    }


def summarize(cases):
    by_law = {}
    for law in LAWS:
        chosen = [v for v in cases if v["law"] == law]
        by_law[law] = {
            "seeds": len(chosen),
            "held_events": len(chosen) * EVENTS["held"],
            "expanded_seeds": sum(
                any(k.startswith("gate:") for k in v["generated"]) for v in chosen
            ),
            "gain_fits_total": sum(v["gain_fits"] for v in chosen),
            "restricted_gain_fits_total": sum(
                1 + 9 * sum(k.startswith("saturate:") for k in v["generated"])
                for v in chosen
            ),
            "tied_choices": sum(len(v["tied"]["expanded"]) > 1 for v in chosen),
            "arms": {
                a: {
                    "joint_passes": sum(v["held"][a]["joint_passes"] for v in chosen),
                    "nmse": float(np.mean([v["held"][a]["nmse"] for v in chosen])),
                    "choices": dict(
                        Counter(v["choices"].get(a, "linear") for v in chosen)
                    ),
                }
                for a in ("linear", "restricted", "expanded")
            },
        }
    return by_law


def run(root: Path, seeds: int = N_SEEDS):
    """Checkpoint individual fits and choose all models before scoring held events."""
    if type(seeds) is not int or seeds < 1:
        raise ValueError("Positive number of seeds required")
    folder = root / "transfer-cases"
    code_files = (
        Path(__file__),
        Path(revision.__file__),
        Path(__file__).with_name("check_equation_shape_nomination.py"),
    )
    plan = sealed_write(
        folder / "plan.json",
        {
            "protocol": "synthetic-forced-sensor-witness-expansion-v1",
            "code": {p.name: sha256(p.read_bytes()).hexdigest() for p in code_files},
            "laws": list(LAWS),
            "seeds": seeds,
            "events": EVENTS,
            "time_points": N_TIME,
            "input_protocol": "Three block pulses per driver with random overlap.",
            "observed": "final filtered signal only",
            "known_filter_times": [4, 9],
            "true_modulation": -0.90,
            "hidden_modifier_time": 20,
            "noise_sd": NOISE,
            "peak_tolerance": {
                "prominence": 0.24,
                "time": 4,
                "height": "max(0.1, 10% observed range)",
            },
            "recovery_tolerance": 0.15,
            "recovery_window": 20,
            "max_selected_branches": 2,
            "saturation_grid": list(SATURATION),
            "gate_grid": list(MODULATION),
        },
    )
    decisions = {}
    for law in LAWS:
        for seed in range(seeds):
            case = f"{law}-{seed}"
            p = folder / "decisions" / f"{case}.json"
            if p.exists():
                d = sealed_read(p)
                if (d["plan"], d["law"], d["seed"]) != (
                    plan["artifact_sha256"],
                    law,
                    seed,
                ):
                    raise ValueError("Changed experiment plan or case")
            else:
                d = sealed_write(
                    p, decision(law, seed) | {"plan": plan["artifact_sha256"]}
                )
            decisions[case] = d
    ledger = sealed_write(
        folder / "choices.json",
        {
            "plan": plan["artifact_sha256"],
            "decisions": {k: d["artifact_sha256"] for k, d in decisions.items()},
        },
    )
    cases = []
    for name, d in decisions.items():
        p = folder / "held" / f"{name}.json"
        if p.exists():
            held = sealed_read(p)
            if (
                held["choices"] != ledger["artifact_sha256"]
                or held["decision"] != d["artifact_sha256"]
            ):
                raise ValueError("Inconsistent held-event evidence")
        else:
            held = sealed_write(
                p,
                {
                    "choices": ledger["artifact_sha256"],
                    "decision": d["artifact_sha256"],
                    "value": assess(d),
                },
            )
        cases.append(
            {
                k: d[k]
                for k in ("law", "seed", "choices", "tied", "generated", "gain_fits")
            }
            | {"held": held["value"]}
        )
    return sealed_write(
        root / "transfer.json",
        {
            "plan": plan["artifact_sha256"],
            "choices": ledger["artifact_sha256"],
            "summary": summarize(cases),
            "cases": cases,
            "scope": (
                "Controlled sensor with known filter structure and rates. "
                "Only fitting and selection events determine choices."
            ),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    args = parser.parse_args()
    print(run(args.output, args.seeds)["artifact_sha256"])
