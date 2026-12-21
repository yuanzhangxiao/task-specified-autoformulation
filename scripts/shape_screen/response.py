"""Audit changes inside the original intervention pass band.

No assumption that every increase matters equally to the user. Report
both possible harm and improvements, conditioned on the training pairs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import fit_contrasts
from autoformalism.staged_topology import content_hash
from scripts.curve_families import parents, search
from scripts.graph_release import locks

from . import assemble, audit, safeguards


def _pairs(box, spec, steps):
    engine = parents.engine(box, spec, steps)
    forecasts = engine.model.run(
        engine.records, engine.vector(spec["formula"]["parameters"])
    )
    curves = [
        {
            "trajectory_id": r.trajectory_id,
            "time": r.time,
            "observed": r.targets,
            "predicted": dict(zip(engine.names, y, strict=True)),
        }
        for r, (y, _) in zip(engine.rows, forecasts, strict=True)
    ]
    return fit_contrasts.assess(box["contract"], box["rows"], curves, engine.scales)


def direction(before, after, scale):
    """Require disjoint error ranges across the two resolutions."""
    if (
        len(before) != 2
        or len(after) != 2
        or min(*before, *after, scale) < 0
        or not np.all(np.isfinite([*before, *after, scale]))
    ):
        raise ValueError("Invalid error ranges")
    tol = 64.0 * np.finfo(float).eps * max(*before, *after, scale)
    if min(after) > max(before) + tol:
        return "worse"
    if max(after) < min(before) - tol:
        return "better"
    return "overlap"


def compare(old, new):
    """Check every originally adequate informative training contrast."""
    all_data = (*old, *new)
    if (
        len(old) != 2
        or len(new) != 2
        or len({entry["scope"] for entry in all_data}) != 1
    ):
        raise ValueError("Mismatched intervention replay")
    rows = []
    for values in zip(*(entry["pairs"] for entry in all_data), strict=True):
        fixed = (
            "driver",
            "target",
            "on",
            "off",
            "start",
            "observed",
            "peak_time",
            "rms",
            "mandatory",
        )
        if any(len({row[k] for row in values}) != 1 for k in fixed):
            raise ValueError("Mismatched intervention")
        a, b = values[1], values[-1]
        if not (a["informative"] and a["adequate"]):
            continue
        amplitude = [abs(z["predicted"] - z["observed"]) for z in values]
        rms = [z["rmse"] for z in values]
        rows.append(
            {k: a[k] for k in fixed}
            | {
                "parent": a["predicted"],
                "candidate": b["predicted"],
                "parent_rmse": a["rmse"],
                "candidate_rmse": b["rmse"],
                "still_adequate": b["adequate"],
                "peak_error": direction(
                    amplitude[:2], amplitude[2:], abs(a["observed"])
                ),
                "response_error": direction(rms[:2], rms[2:], a["rms"]),
            }
        )
    return {
        "comparable": len(rows),
        "worse": sum("worse" in (r["peak_error"], r["response_error"]) for r in rows),
        "better": sum("better" in (r["peak_error"], r["response_error"]) for r in rows),
        "pairs": rows,
    }


def _audit_one(parent, box, steps, sites):
    meshes = (steps, steps * 2)
    old = [_pairs(box, box["spec"], s) for s in meshes]
    aliases = {alias: key for key, alias in parent["equations"]["symbols"].items()}
    cases = []
    for site, arms in sites.items():
        for tag, output in arms.items():
            if not output["passed"]:
                continue
            stepsizes = []
            for row in output["attempts"]:
                if "change" not in row:
                    continue
                edit = row["change"]
                spec, key = search.append(box["spec"], aliases[site], edit["new_term"])
                if key != edit["coefficient"]:
                    raise ValueError("Changed gain name")
                spec["formula"]["parameters"][key] = edit["value"]
                metrics = compare(old, [_pairs(box, spec, s) for s in meshes])
                stepsizes.append(
                    {
                        "fraction": row["fraction"],
                        "nmse": row["loss"],
                        "status": row["status"],
                        **metrics,
                    }
                )
            if not stepsizes or stepsizes[-1]["status"] != "eligible for refit":
                raise ValueError("Missing accepted gain")
            cases.append({"location": site, "family": tag, "tests": stepsizes})
    return {"parts": steps, "cases": cases}


def run(
    root: Path, source: Path, public: Path, archive: Path, checked: Path, trials: Path
):
    parents_ref = assemble.index(source)
    decisions = sealed_read(archive / "summary.json")
    selection = sealed_read(archive / "plan.json")
    proposals = sealed_read(trials / "summary.json")
    design = sealed_read(trials / "plan.json")
    review = sealed_read(checked / "summary.json")
    record = sealed_read(checked / "plan.json")
    if (
        record["artifact_sha256"] != review["plan"]
        or record["code"] != audit.identity()
        or record["config"]["checks"] != proposals["artifact_sha256"]
        or proposals["plan"] != design["artifact_sha256"]
        or decisions["artifact_sha256"] != design["config"]["screen"]
        or decisions["plan"] != selection["artifact_sha256"]
        or parents_ref["artifact_sha256"] != selection["config"]["parents"]
        or not all(q["training_only"] for q in [record, design, selection])
    ):
        raise ValueError("Changed training evidence")
    with _lock(root):
        pin = locks.pin(
            root,
            {"audit": review["artifact_sha256"]},
            {
                "driver": content_hash(Path(__file__).read_text()),
                "source": content_hash(record["code"]),
            },
        )
        findings = {}
        for name, data in review["tasks"].items():
            if not any(
                v["passed"]
                for arms in data.get("sites", {}).values()
                for v in arms.values()
            ):
                continue
            ref = parents_ref["tasks"][name]
            model, rows, _ = assemble.load(source, public, name, ref)
            text, _ = assemble.read_public(public / name, ref["public"])
            box = safeguards.case(model, rows, text)
            report = sealed_read(archive / ref["public"] / "report.json")
            if report["artifact_sha256"] != decisions["tasks"][name]["digest"]:
                raise ValueError("Screen changed")
            n = report["value"]["screens"][-1]["parts"]
            findings[name] = locks.stage(
                root,
                ref["public"],
                pin,
                lambda model=model, box=box, n=n, data=data: _audit_one(
                    model, box, n, data["sites"]
                ),
            )
            print(name, len(findings[name]["cases"]), flush=True)
        return sealed_write(root / "summary.json", {"plan": pin, "tasks": findings})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ("root", "source", "public", "archive", "checked", "trials"):
        cli.add_argument("--" + opt, type=Path, required=True)
    print(run(**vars(cli.parse_args()))["artifact_sha256"])
