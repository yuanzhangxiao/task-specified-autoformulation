"""Try all supported private coefficients if affine repair leaves an event worse."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import fit_protection
from autoformalism.staged_topology import content_hash
from scripts import orion_crossfit as joint
from scripts import orion_isolated_response as isolated
from scripts import orion_shape_refinement as shape
from scripts.graph_release import locks

from . import (
    audit,
    isolation,
    measure,
    pair_levels_score,
    parents,
    policy,
    strict,
    structure,
    timing,
)

EPS = fit_protection.ROUND_OFF
RETRY = {"no_affine_block", "excluded_in_matrix_problem", "unresolved"}
KEEP = {"no_same_graph_repair", "already_preserved", "replayed_alternative"}


def excess(error: np.ndarray, limit: float) -> np.ndarray:
    """Second-order expansion of squared positive relative loss on a tangent."""
    if not np.isfinite(limit) or limit <= 0 or error.ndim != 2 or not len(error):
        raise ValueError("Expected event errors and a positive scale")
    a = (error.T @ error) / (len(error) * limit)
    if not np.isfinite(a).all():
        raise ArithmeticError("Non-finite event objective")
    gap = a[0, 0] - 1
    if gap <= 0:
        return np.zeros_like(a)
    value = 2 * gap * a
    value[0, 0] = gap**2
    value[1:, 1:] += 4 * np.outer(a[1:, 0], a[1:, 0])
    return value


class _Levels(shape._Shape):
    """Inherit the response guards, optimize individual errors on both events."""

    def original_guards(self):
        """Use the exact choice's acceptance limits without locking its extra slack."""
        self.constrain(True)
        p = self.focus_output
        self.wave_limit = (
            isolated.POLICY["max_relative_rmse"] * p.event["rms"] / self.height
        ) ** 2
        self.margins = {p.peak: isolated.POLICY["max_relative_peak_error"]}

    def system(self, y, jac=None):
        _, caps = super().system(y, jac)
        p = self.focus_output
        j, name = p.target, p.event["target"]
        width = 1 if jac is None else jac.shape[2] + 1
        cost = np.zeros((width, width))
        for side in ("on", "off"):
            key = p.event[side]
            span = self.spans[key]
            take = slice(span.start + 1, span.stop)
            a = (y[j, take] - self.e.obs[j, take])[:, None]
            if jac is not None:
                a = np.column_stack([a, jac[j, take, :]])
            # Reserve half the numerical allowance for replay and optimizer error.
            cost += excess(
                a / self.e.scale[j], self.reference["events"][key][name] + EPS * 0.5
            )
        return cost, caps


def needed(record: dict) -> bool:
    """Treat a failed assumption or an inconsistent prior as a hard error."""
    status = record["status"]
    if status in KEEP:
        return False
    if status not in RETRY:
        raise ValueError("Ambiguous affine decision")
    return True


def _one(
    model: dict,
    seed: dict,
    rows: list[dict],
    pair: dict,
    budget: int,
    guards: str = "landmarks",
) -> dict:
    """Use one bounded search, then replay at finer resolution."""
    if guards not in {"landmarks", "original"}:
        raise ValueError("Unknown response guard")
    if type(budget) is not int or not 1 <= budget <= policy.LIMIT:
        raise ValueError("Invalid rate budget")
    joint.solver._rows(rows, "train")
    reference, curves = audit.baseline(model, rows)
    if pair != next(iter(measure.priorities(reference)), None) or not pair:
        raise ValueError("Wrong failure for this fit")
    reference["curves"] = list(curves.values())
    target = pair["target"]
    events = [pair[k] for k in ("on", "off")]
    private = structure.isolated(model, rows, target)
    fixed = isolated._fixed_predictions(model, rows, target)
    _, qualified = shape._start(model, seed, rows, reference, pair, private, fixed)
    if not qualified:
        raise ValueError("Unqualified response correction")
    engine = joint._engine(model, rows)
    engine.free &= np.array([k in private for k in engine.keys])
    limits = [reference["events"][key][target] for key in events]
    start, _ = audit.baseline(seed, rows)
    initial = [start["events"][key][target] for key in events]
    info = dict.fromkeys(
        (
            "evaluations",
            "jacobians",
            "local_solves",
            "local_nonterminal",
            "restorations",
            "guard_rejections",
            "numerical_rejections",
            "domain_rejections",
            "selective_steps",
        ),
        0,
    )
    info.update(
        pin=content_hash(
            [
                "pair-rates-2",
                guards,
                model["artifact_sha256"],
                seed["artifact_sha256"],
                rows,
                budget,
            ]
        ),
        checks=[],
    )
    result = {
        "status": "unresolved",
        "events": events,
        "target": target,
        "reference": limits,
        "initial": initial,
        "seed": seed["artifact_sha256"],
        "budget": budget,
        "guards": guards,
        "diagnostics": info,
        "active": [k for k, free in zip(engine.keys, engine.free, strict=True) if free],
    }

    def adequate(values):
        return all(a <= b + EPS for a, b in zip(values, limits, strict=True))

    if adequate(initial):
        return result | {"status": "already_preserved"}
    if not engine.free.any():
        return result | {"status": "no_adjustable_parameters"}
    try:
        anchor = engine.replay({"parameters": model["fit"]["parameters"]})
        begin = engine.replay({"parameters": seed["fit"]["parameters"]})
        if not anchor or not begin:
            return result | {"reason": "failed starting replay"}
        ref = joint.fitting._describe(engine, *anchor)
        y0 = joint._predictions(anchor[1], engine.names)
        y1 = joint._predictions(begin[1], engine.names)
        geom = _Levels(engine, ref, y0, 0, pair)
        if guards == "landmarks":
            geom.protect(y1)
        else:
            geom.original_guards()
        info["initial_fine_loss"] = float(geom.system(y1)[0][0, 0])
        search = joint._Search(engine, ref, geom, 0, budget, info)
        search.initial = engine.vector(seed["fit"]["parameters"])
        search.units = 4 * np.maximum(search.units, abs(search.initial))
        info["stop"] = search.run()
    except isolated.NUMERIC as err:
        return result | {"reason": str(err)}
    info["accepted_losses"] = [p.loss for p in search.history]
    n = len(search.history) - 1
    choices = []
    for i in sorted({n, n - 1, (n + 1) // 2}, reverse=True):
        if i <= 0:
            continue
        try:
            item = isolated._check(
                model,
                search,
                (i, False, search.history[i]),
                reference,
                pair,
                private,
                fixed,
            )
        except isolated.NUMERIC as err:
            info["checks"][-1]["violations"] = [str(err)]
            continue
        if not item:
            continue
        rank, candidate = item
        report = audit.assess(candidate, rows, model, reference, pair)
        replay, _ = audit.baseline(candidate, rows)
        values = [replay["events"][key][target] for key in events]
        info["checks"][-1]["levels"] = values
        if (
            report["eligible"]
            and adequate(values)
            and isolation.unchanged_except(model, candidate, private)
            and isolation.verify(model, candidate, report, target)["passed"]
        ):
            choices.append(
                (
                    rank,
                    {"index": i, "check": report, "trial": values, "model": candidate},
                )
            )
    if choices:
        result.update(
            min(choices, key=lambda x: x[0])[1], status="replayed_alternative"
        )
    return result


def run(
    root: Path, base: Path, paths: list[Path], affine: Path, out: Path, guards: str
):
    """Recompute eligibility from sealed training receipts, without reading scores."""
    stamp, saved = pair_levels_score.verified(root, paths, affine)
    lookup = {p.name: p for p in paths}
    code = {
        "earlier": timing.implementation(),
        "stage": content_hash(Path(__file__).read_text()),
        "verifier": content_hash(Path(pair_levels_score.__file__).read_text()),
    }
    with _lock(out):
        pin = locks.pin(
            out,
            {
                "affine": saved["artifact_sha256"],
                "budget": policy.LIMIT,
                "guards": guards,
            },
            code,
        )
        decisions = {}
        for key, r in sorted(saved["cases"].items()):
            if not needed(r):
                decisions[key] = {"status": r["status"], "retried": False}
                continue
            name, fold = key.split("/")
            prior = sealed_read(affine / name / fold / "audit.json")
            if prior["plan"] != saved["plan"] or prior["value"] != r:
                raise ValueError("Mismatched affine receipt")
            decision = sealed_read(root / "study" / name / fold / "decision.json")
            extra = sealed_read(root / "strict" / name / fold / "isolated.json")
            export = sealed_read(base / name / fold / "export.json")
            if (
                decision["parent"] != export["artifact_sha256"]
                or stamp["decisions"][name][fold] != decision["artifact_sha256"]
            ):
                raise ValueError("Mismatched parent")
            split = stamp["cases"][name][fold]
            _, rows = parents.complement(lookup[name], split)
            model = export["payload"]["choice"]["model"]
            item = strict.compare(model, decision, extra)["strict"]
            if (
                not item
                or item["id"] != r["start"]
                or model["spec"] != item["model"]["spec"]
            ):
                raise ValueError("Changed starting model")
            folder = out / name / fold
            folder.mkdir(parents=True, exist_ok=True)
            result = locks.stage(
                folder,
                "fit",
                pin,
                lambda m=model, s=item["model"], data=rows, a=extra["primary"]: _one(
                    m, s, data, a, policy.LIMIT, guards
                ),
            )
            if (
                result["guards"] != guards
                or result["seed"] != item["model"]["artifact_sha256"]
                or result["reference"] != r["reference"]
            ):
                raise ValueError("Different level problem")
            decisions[key] = result | {"retried": True, "omitted": split["omit"]}
        return sealed_write(
            out / "summary.json", locks.plain({"plan": pin, "cases": decisions})
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "parents", "affine", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--guards", choices=("landmarks", "original"), required=True)
    cli.add_argument("paths", type=Path, nargs="+")
    args = cli.parse_args()
    result = run(
        args.root, args.parents, args.paths, args.affine, args.out, args.guards
    )
    print(Counter((r["retried"], r["status"]) for r in result["cases"].values()))
