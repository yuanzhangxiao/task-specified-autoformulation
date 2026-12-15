"""Supplement the frozen constant-gain audit with a conditional sign proof."""

from __future__ import annotations

import argparse
import hashlib
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.research import staged_fitted_direction as direction
from autoformalism.research import trajectory_function_fitting as solver
from scripts import fit_cascade_disposal as study
from scripts import report_cascade_disposal as plot
from scripts import run_double_peak as f

ROOT = study.ROOT / "products"
SOURCE = "ed8fadd6a7d2f3598b422e3fa3d949bde2a503b8fc91f422447321397c2c6742"


def positive_sum(ca, node) -> bool:
    """Accept only sums of symbols scaled by strictly positive constants."""
    if node.is_symbolic():
        return True
    if node.is_op(ca.OP_ADD):
        return all(positive_sum(ca, node.dep(j)) for j in (0, 1))
    if node.is_op(ca.OP_DIV) or node.is_op(ca.OP_MUL):
        for j in (1,) if node.is_op(ca.OP_DIV) else (0, 1):
            scale = node.dep(j)
            if scale.is_constant() and 0 < float(scale) < np.inf:
                return positive_sum(ca, node.dep(1 - j))
    return False


def gain_weights(flow, params, source: str, target: str, memory: str) -> dict:
    """Find a homogeneous linear first gain through a single assigned memory.

    This deliberately rejects direct effects, competing order-one paths and
    nonlinear operating-point dependence. Never extrapolate a sampled sign.
    """
    ca = flow.ca
    x = ca.SX.sym("state", len(flow.states))
    u = ca.SX.sym("input", len(flow.forcings))
    dt = ca.SX.sym("dt")
    p = [params[k] for k in flow.parameters]
    field = ca.substitute(ca.jacobian(flow.step(x, p, u, u, dt), dt), dt, 0)
    y = flow.observe(x, p, u)[flow.targets.index(target)]
    i = flow.states.index(source)
    j = flow.states.index(memory)
    read = ca.jacobian(y, x)
    drive = ca.jacobian(field, x)[:, i]
    if (
        i == j
        or not read[i].is_zero()
        or any(
            not (read[k] * drive[k]).is_zero()
            for k in range(len(flow.states))
            if k != j
        )
    ):
        raise ValueError("Expected an isolated first-order delayed effect")
    gain = ca.simplify(read[j] * drive[j])
    z = ca.vertcat(x, u)
    # Inspect the expression too. A piecewise function can have constant slopes.
    weights = ca.simplify(ca.jacobian(gain, z))
    if not weights.is_constant() or not positive_sum(ca, gain):
        raise ValueError("Unsupported gain dependence")
    result = {
        key: float(weights[k])
        for k, key in enumerate(flow.states + flow.forcings)
        if not weights[k].is_zero()
    }
    if not result or not all(0 < v < np.inf for v in result.values()):
        raise ValueError("Positive direction unproven")
    return result


def diagnose(job, family, record, curves):
    """Bind the symbolic claim to the full fitted model and generated trajectories."""
    data, _ = job
    contract, _, rows = data
    spec, fit = record["spec"], record["fit"]
    if spec != study.model.revise(data[1]["spec"], family) or (
        f.content_hash(spec["formula"]) != fit["formula_sha256"]
        or f.content_hash(spec["graph"]) != fit["graph_sha256"]
    ):
        raise ValueError("Different product model")
    (rule,) = [r for r in contract["directions"] if r["kind"] == "delayed_action"]
    (binding,) = spec["evidence"]["assignments"]
    if rule["expected_sign"] != 1 or binding["requirement_id"] != rule["id"]:
        raise ValueError("Unexpected delayed action")
    (memory,) = binding["memory_states"]
    replay = study.checks.replay(spec, fit, rows, "train", contract)
    if replay["reasons"] or replay["curves"] != curves:
        raise ValueError("Different product trajectories")
    flow = solver._Rollout(spec["graph"], spec["formula"], sorted(fit["scales"]), 1)
    terms = gain_weights(
        flow, fit["parameters"], rule["driver"], rule["target"], memory
    )
    if set(terms) != set(study.model.PRODUCTS[family]):
        raise ValueError("Unexpected dependence")
    gains = []
    for r, c in zip(rows, curves, strict=True):
        if r["trajectory_id"] != c["trajectory_id"] or not np.all(
            np.diff(c["time"]) == 1
        ):
            raise ValueError("Changed training clock")
        signals = {
            "Gt": np.asarray(r["auxiliaries"]["Gt"]),
            "Gp": np.asarray(c["predicted"]["Gp"]),
        }
        if any(not np.all(v > 0) for v in signals.values()):
            raise ValueError("Outside positive glucose domain")
        gains.extend(sum(w * signals[k] for k, w in terms.items()))
    scaled = np.asarray(gains) * fit["scales"]["I"] / fit["scales"]["U"]
    return {
        "conditional_on_positive": sorted(terms),
        "coefficients": terms,
        "samples": len(gains),
        "min_scaled_gain": float(min(scaled)),
        "max_scaled_gain": float(max(scaled)),
        "resolved_at_training_samples": bool(min(scaled) > direction.DETECTION),
        "original_issues": record["issues"],
        "detection": direction.DETECTION,
    }


def run(root: Path):
    """Audit every product probe. Do not alter the frozen assessment or ranking."""
    source = f.sealed_read(study.ROOT / "summary.json")
    if source["artifact_sha256"] != SOURCE:
        raise ValueError("Different disposal receipt")
    panels, jobs, _ = study.inputs()
    display = dict(panels)
    with f._lock(root):
        plan = f.sealed_write(
            root / "plan.json",
            {
                "source": SOURCE,
                "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
        )
        results = {}
        for family in study.model.PRODUCTS:
            for name, job in jobs.items():
                key = family + "-" + name.replace(" ", "-")
                saved = f.sealed_read(study.ROOT / "trials" / f"{key}.json")
                review = saved["result"]["review"]
                curves = review.pop("curves")
                if review != source["results"][family][name]["review"] or not curves:
                    raise ValueError("Inconsistent replay")
                if family == "both" and name in study.STARTS:
                    display[name.replace("Cascade", "Repaired")] = curves
                results[key] = f.checkpoint(
                    root / "signs",
                    key,
                    f.content_hash([plan, key, saved["artifact_sha256"]]),
                    partial(diagnose, job, family, review, curves),
                )
        result = f.sealed_write(
            root / "summary.json", {"plan": plan["artifact_sha256"], "checks": results}
        )
        plot.render(display, root)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    print(run(parser.parse_args().root)["artifact_sha256"])
