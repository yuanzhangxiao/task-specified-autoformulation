"""Suggest physical comparisons from sealed fitted equations and the original inputs."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.feedback_paths import integrate
from scripts.formal_evaluation import identity as ids
from scripts.verification_feedback import revise

from . import channels, comparisons, contrast_design, explain, forecast


def inventory(reports: dict) -> dict:
    """Represent a retained fit only once, preserving every selection label."""
    models = {}
    for pin, report in sorted(reports.items()):
        for strategy, d in report["mapping"].items():
            for role, key in d.items():
                item = report["models"][key]
                if item["mathematical_grade"] != "supported":
                    continue
                fit = item["fit"]
                code = ids.content_hash([fit["option"], fit["result"]["theta"]])
                proposed = {"fit": fit, "findings": item["findings"], "labels": []}
                row = models.setdefault(code, proposed)
                if row["findings"] != proposed["findings"]:
                    raise ValueError("Conflicting readings for the same equations")
                row["labels"].append(
                    {
                        "interpretation": pin,
                        "key": key,
                        "strategy": strategy,
                        "role": role,
                    }
                )
    return models


def candidates(t, items: dict, lengths: list[int]) -> dict:
    """Only a uniquely witnessed required role can propose measurements."""
    linked = {}
    for code, fit in sorted(items.items()):
        traces = None
        for e in fit["findings"]:
            c = e["claim"]
            if (
                c.get("actor") != "internal"
                or c["role"] != "required"
                or c["status"] != "consistent"
            ):
                continue
            signature = {
                k: c[k]
                for k in ("citation", "kind", "role", "source", "target", "actor")
            }
            row = linked.setdefault(
                ids.content_hash(signature),
                {"claim": signature, "options": {}, "excluded": {}},
            )
            if len(e["participants"]) != 1:
                row["excluded"][code] = "ambiguous_actor"
                continue
            if traces is None:
                try:
                    traces = [
                        channels.trace(t, fit["fit"], p)
                        for p in (integrate.FINE, 2 * integrate.FINE)
                    ]
                except (ArithmeticError, RuntimeError):
                    traces = []
            actor = e["participants"][0]
            if not traces or not all(actor in x for x in traces):
                row["excluded"][code] = "trajectory_unavailable"
                continue
            row["options"][code] = (
                actor,
                contrast_design.intervals(*(x[actor] for x in traces), lengths),
            )
    return linked


def _plans(items: dict, pairs: list, t) -> list:
    events = [r["trajectory_id"] for r in t.rows]
    rows = []
    for a, b in combinations(sorted(items), 2):
        result = contrast_design.design(items[a][1], items[b][1], pairs)
        for question in result.get("comparisons", {}).values():
            i, j = question["i"], question["j"]
            question.update(
                events=[events[i], events[j]],
                time=t.rows[i]["time"][question["sample"]],
            )
        rows.append({"models": [a, b], "actors": [items[a][0], items[b][0]], **result})
    return rows


def plan(t, reports: dict) -> dict:
    """This step has no sensor packet or development data argument."""
    if (
        not reports
        or len(
            {ids.content_hash([v["reading"], v["limits"]]) for v in reports.values()}
        )
        != 1
    ):
        raise ValueError("Require the same interpretation of the task")
    pool = inventory(reports)
    lengths = [len(r["time"]) for r in t.rows]
    pairs = comparisons.design(t.brief, t.rows)
    linked = candidates(t, pool, lengths)
    roles = []
    for _, item in sorted(linked.items()):
        options = item["options"]
        roles.append(
            {
                "claim": item["claim"],
                "excluded": item["excluded"],
                "eligible": sorted(options),
                "comparisons": _plans(options, pairs, t),
            }
        )
    return {
        "events": [r["trajectory_id"] for r in t.rows],
        "lengths": lengths,
        "schedule_pairs": len(pairs),
        "models": {k: v["labels"] for k, v in pool.items()},
        "roles": roles,
    }


def run(
    packet: Path, dossiers: list[tuple], dest: Path, *, verify: bool = False
) -> str:
    """Require pins for each interpretation. Never change the selection roster."""
    reports = {}
    if (
        not dossiers
        or dest.is_symlink()
        or any(
            dest.resolve().is_relative_to(Path(k).resolve())
            for k in [packet, *(p for p, _ in dossiers)]
        )
    ):
        raise ValueError("Need decisions and a separate design directory")
    for path, pin in dossiers:
        root = Path(path)
        report = ids.read(root / "interpretation.json", pin)
        if report["method"] != explain.source() or root.is_symlink() or pin in reports:
            raise ValueError("Duplicate or incompatible interpretation")
        t, selection = forecast.model(packet, root, report["selection"])
        chosen = explain.chosen(selection)
        expected = {
            k: {r: ids.content_hash(z) for r, z in v.items()} for k, v in chosen.items()
        }
        if expected != report["mapping"] or any(
            report["models"][expected[k][r]]["fit"] != z["fit"]
            for k, v in chosen.items()
            for r, z in v.items()
        ):
            raise ValueError("Different selections")
        reports[pin] = report
    with _lock(dest):
        body = plan(t, reports)
        return revise.record(
            dest,
            "design",
            {
                "method": {
                    Path(p).name: ids.sha(Path(p))
                    for p in (__file__, contrast_design.__file__)
                },
                "interpretations": sorted(reports),
                "packet": packet.name,
                **body,
            },
            verify,
        )


def command(args) -> dict:
    return {"design": run(args.packet, args.dossier, args.dest, verify=args.verify)}
