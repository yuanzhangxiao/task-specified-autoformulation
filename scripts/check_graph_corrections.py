"""Measure one local correction for each flagged output after the training lock.

Compare the full set of free coefficients with those that provably isolate the
output. The experiment checks the nonlinear replay and never exports a model.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import candidate_fitting as fit
from autoformalism.research import feature_sensitivity, fit_information, fit_protection
from autoformalism.staged_topology import content_hash
from scripts import analyze_revision_graph as graph
from scripts import matched_locks, protected_response
from scripts.run_public_cstr_discovery import checkpoint


def _values(engine, curves: list) -> np.ndarray:
    predictions = {e["trajectory_id"]: e["predicted"] for e in curves}
    return np.concatenate(
        [
            np.array([predictions[r.trajectory_id][y] for y in engine.names])
            for r in engine.rows
        ],
        axis=1,
    )


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)))


def block_floor(loss: dict, support: dict, selected: list[str]) -> dict:
    """Retain the full contribution of every unreachable target to mean NMSE."""
    touched = set().union(*(support[k] for k in selected))
    fixed = sorted(loss.keys() - touched)
    return {
        "unchanged_outputs": fixed,
        "nmse_floor": sum(loss[n] for n in fixed) / len(loss),
    }


def _trial(engine, baseline, observed, columns, indices, support, selected):
    """Change one block once. No line search or tuning against the replay."""
    report = baseline["report"]
    floor = block_floor(report["per_target"], support, selected)
    if not selected:
        return floor | {"status": "no_reachable_parameters"}
    x = engine.vector(baseline["parameters"])
    dense = np.array(
        [i for i in np.flatnonzero(engine.free) if engine.keys[i] in selected]
    )
    a = np.column_stack([columns[engine.keys[i]][indices] for i in dense])
    error = ((observed - engine.obs) / engine.scale[:, None])[indices]
    delta = feature_sensitivity._step(a, error)
    x[dense] += np.maximum(abs(x[dense]), engine.units[dense]) * delta
    result = floor | {
        "parameters": sorted(selected),
        "step_norm": float(np.linalg.norm(delta)),
        "before": _rms(error),
        "linear": _rms(error + a @ delta),
    }
    trial = {"parameters": dict(zip(engine.keys, x.tolist(), strict=True))}
    # Retain the actual independently replayed curves as well as the usual checks.
    verified = engine.replay(trial)
    if verified is None:
        return result | {"status": "unverified", "reasons": trial["replay_reasons"]}
    after = _values(engine, verified[1]["curves"])
    trial["report"] = fit._describe(engine, *verified)
    trial["interval"] = fit.guarded_fit.check(engine, trial["parameters"])
    fit.guarded_fit.describe(trial, verified[1]["curves"])
    shift = np.max(abs(after - observed) / engine.scale[:, None], axis=1)
    other = [float(q) for i, q in enumerate(shift) if i not in set(indices[0])]
    if any(shift[engine.names.index(n)] > 1e-12 for n in floor["unchanged_outputs"]):
        raise ValueError("Observed change outside the declared graph")
    if trial["training_nmse"] + 1e-12 < floor["nmse_floor"]:
        raise ValueError("Replay contradicts fixed-output floor")
    return result | {
        "status": "replayed",
        "after": _rms(((after - engine.obs) / engine.scale[:, None])[indices]),
        "max_other_change": max(other, default=0.0),
        "nmse": trial["training_nmse"],
        "violations": fit_protection.violations(report, trial["report"]),
    }


def probe(engine, parameters: dict, support: dict, locations: list) -> dict:
    """Inspect only frozen warning indices, in fitting-standard-deviation units."""
    offsets = {}
    offset = 0
    for row in engine.rows:
        offsets[row.trajectory_id] = (offset, len(row.time))
        offset += len(row.time)
    target, sample = [], []
    for name, event, index in locations:
        start, size = offsets[event]
        if not 0 <= index < size:
            raise ValueError("Outside recorded event")
        target.append(engine.names.index(name))
        sample.append(start + index)
    x = engine.vector(parameters)
    if not np.array_equal(x[~engine.free], engine.start[~engine.free]):
        raise ValueError("Changed fixed parameters")
    audit = {"calls": 0, "agreement": {}, "reasons": []}
    if not engine.free.any():
        return {"status": "fixed"}
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            values = fit_information._columns(
                engine, x, np.maximum(abs(x), engine.units), audit
            )
    except (RuntimeError, ArithmeticError, np.linalg.LinAlgError):
        audit["reasons"].append("numerical_or_domain_failure")
    if audit["reasons"]:
        return {"status": "derivatives_unresolved", "audit": audit}
    weights = fit.weights(engine.rows, engine.names, [], [])
    # _columns gives weighted derivatives in normalized output units. Count
    # each distinct flagged observation once, regardless of event length.
    columns = {
        engine.keys[i]: v / weights
        for i, v in zip(np.flatnonzero(engine.free), values, strict=True)
    }
    for key, dy in columns.items():
        for n, values_at_target in zip(engine.names, dy, strict=True):
            if n not in support[key] and np.any(values_at_target):
                raise ValueError("Nonzero sensitivity outside graph support")
    baseline = {"parameters": parameters}
    original = engine.replay(baseline)
    if original is None:
        raise ValueError("Changed baseline")
    baseline["report"] = fit._describe(engine, *original)
    baseline["interval"] = fit.guarded_fit.check(engine, parameters)
    fit.guarded_fit.describe(baseline, original[1]["curves"])
    observed = _values(engine, original[1]["curves"])
    target, sample = np.asarray(target), np.asarray(sample)
    groups = []
    for focus in [
        sorted(set(target)),
        *([[j] for j in sorted(set(target))] if len(set(target)) > 1 else []),
    ]:
        pick = np.isin(target, focus)
        names = [engine.names[j] for j in focus]
        all_keys = [k for k in columns if set(support[k]).intersection(names)]
        isolated = [k for k in all_keys if set(support[k]).issubset(names)]
        attempt = partial(
            _trial,
            engine,
            baseline,
            observed,
            columns,
            (target[pick], sample[pick]),
            support,
        )
        unrestricted = attempt(all_keys)
        groups.append(
            {
                "targets": names,
                "count": int(pick.sum()),
                "reachable": unrestricted,
                "isolated": unrestricted if isolated == all_keys else attempt(isolated),
            }
        )
    return {
        "status": "measured",
        "nmse": baseline["training_nmse"],
        "per_target": baseline["report"]["per_target"],
        "audit": audit,
        "groups": groups,
    }


def run(root: Path, structural: Path, out: Path) -> dict:
    """Only read the fitting complements of the previously selected warning models."""
    for src in (root, structural):
        if src.resolve().is_relative_to(out.resolve()) or out.resolve().is_relative_to(
            src.resolve()
        ):
            raise ValueError("Keep assessment and inputs separate")
    prior = graph.run(root, structural)
    with _lock(out):
        plan = sealed_write(
            out / "plan.json",
            {
                "protocol": "warning-direction-check-2",
                "training_only": True,
                "graph": prior["artifact_sha256"],
                "runtime": _runtime(),
                "src": _source_identity(),
                "scripts": {
                    p.name: content_hash(p.read_text())
                    for p in map(
                        Path,
                        (
                            __file__,
                            matched_locks.__file__,
                            protected_response.__file__,
                            graph.__file__,
                        ),
                    )
                },
            },
        )
        rows = {}
        for arm, cases in prior["arms"].items():
            for label, item in cases.items():
                if not item["readings"]:
                    continue
                folder = root / arm / label
                data = sealed_read(structural / arm / label / "analysis.json")
                choice = sealed_read(folder / "choice.json")
                cover = sealed_read(folder / "coverage.json")
                model = choice["model"]
                c, train = matched_locks._input(
                    label.split("/")[0], cover["input"], cover["screen"]
                )
                if (
                    data["artifact_sha256"] != item["record"]
                    or choice["artifact_sha256"] != data["choice"]
                    or cover["artifact_sha256"] != choice["coverage"]
                    or model["contract"] != c
                ):
                    raise ValueError("Changed graph or fitting rows")
                e = protected_response._engine(
                    c, model["spec"], train, 100, model["fit"]["rk4_substeps"]
                )
                if e.scales != model["fit"]["scales"]:
                    raise ValueError("Changed training scales")
                row = checkpoint(
                    out / arm / label,
                    "result",
                    content_hash([plan["artifact_sha256"], item["record"]]),
                    partial(
                        probe,
                        e,
                        model["fit"]["parameters"],
                        data["outputs_by_parameter"],
                        data["rows"],
                    ),
                )
                rows[arm + "/" + label] = row
                print(arm, label, row["status"], flush=True)
        return sealed_write(
            out / "summary.json", {"plan": plan["artifact_sha256"], "rows": rows}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "structural", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    args = cli.parse_args()
    print(run(args.root, args.structural, args.out)["artifact_sha256"])
