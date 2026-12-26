"""Score all selectors after closing the complete selection and forecast ledgers."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import fmean, median

from scripts.efficient_assessment import pilot_check, transfer
from scripts.feedback_paths import score, trials
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.ordered_assessment.storage import read

from . import release, selection
from .release import LABELS

PREVIOUS = "9efde116714de04ced2b35dd70bbb7ec5a5643b57e60f3b7232b2356ef43ea22"


def verify(study: trials.Study, out: Path, choices: str, issued: str) -> dict:
    """Complete all coverage, alignment and integrity checks before opening outcomes."""
    decisions = selection.decision_book(study, out, choices)
    reg, briefs, _ = study.load()
    root = out / "issued"
    index = ids.read(root / "manifest.json", issued)
    ids.read(root / "plan.json", index["plan"])
    base = ids.read(study.folder / "issued/manifest.json", release.ORIGINAL)
    if index["plan"] != ids.content_hash(release.plan(choices)) or set(
        index["tasks"]
    ) != set(decisions):
        raise ValueError("Incomplete or changed forecast roster")
    for key, pin in index["tasks"].items():
        entry = reg["tasks"][key]
        rec = ids.read(root / key / "forecasts.json", pin)
        req = ids.read(study.pilot / "requests" / (key + ".json"), entry["request"])
        old = ids.read(
            study.folder / "issued" / key / "forecasts.json", base["tasks"][key]
        )
        if (
            rec["key"] != key
            or rec["decision"] != decisions[key][ids.DIGEST]
            or rec["indices"] != entry["request_indices"]
            or rec["plan"] != index["plan"]
        ):
            raise ValueError("Different deployment or measurement assignment")
        release.validate(
            briefs[key.split("/")[0]],
            req["schedules"],
            old["forecasts"],
            rec["forecasts"],
            decisions[key]["selected"],
        )
    return index


def aggregate(events: list[dict], selected: dict) -> dict:
    """Separate an available ODE, use of a fallback and supported claims."""
    if not events or any(set(e["scores"]) != set(LABELS) for e in events):
        raise ValueError("Incomplete comparison")
    out = {}
    for label in LABELS:
        rule, arm = label.split("/")
        d = selected[rule][arm]
        rows = [e["scores"][label] for e in events]
        vals = [r["nmse"] for r in rows]
        if any(not 0 <= v < float("inf") for v in vals):
            raise ValueError("Invalid event score")
        primary = sum(r["scientific_eligible"] and not r["fallback"] for r in rows)
        out[label] = {
            "n": len(rows),
            "nmse": fmean(vals),
            "worst": max(vals),
            "eligible": sum(r["scientific_eligible"] for r in rows),
            "primary": primary,
            "fallbacks": sum(r["fallback"] for r in rows),
            "routes": dict(Counter(r["origin"] for r in rows)),
            "selection": d["key"],
            "changed": d["changed"],
            "outside_band": not d["in_original_band"] and d["loss"] is not None,
            "all_vetoed": d["all_vetoed"],
            "checks": d["common"],
            "checks_complete": d["common_checks_complete"],
            "primary_with_checks": primary if d["common_checks_complete"] else 0,
        }
    return out


def summary(systems: dict, groups: dict) -> dict:
    """Group related systems for a sensitivity estimate only."""
    if (
        not systems
        or not groups.keys() <= systems.keys()
        or not set(groups.values()) <= systems.keys()
    ):
        raise ValueError("Unknown reporting group")
    reports = {}
    for part in ("A", "B", "omitted", "full"):
        folds = ("A", "B") if part == "omitted" else (part,)
        panel = {}
        for label in LABELS:
            values = {
                name: fmean(system[f][label]["nmse"] for f in folds)
                for name, system in systems.items()
            }
            grouped = defaultdict(list)
            for name, v in values.items():
                grouped[groups.get(name, name)].append(v)
            a = [s[f][label] for s in systems.values() for f in folds]
            panel[label] = {
                "systems": values,
                "mean": fmean(values.values()),
                "median": median(values.values()),
                "worst_event": max(r["worst"] for r in a),
                "mean_by_group": fmean(fmean(v) for v in grouped.values()),
                "groups": len(grouped),
                "selections": len(a),
                "grades": dict(Counter(r["checks"] for r in a)),
                **{
                    k: sum(r[k] for r in a)
                    for k in (
                        "n",
                        "eligible",
                        "primary",
                        "fallbacks",
                        "changed",
                        "outside_band",
                        "all_vetoed",
                        "checks_complete",
                        "primary_with_checks",
                    )
                },
            }
        reports[part] = panel
    return reports


def contrast(left: dict, right: dict) -> dict:
    """All changes are paired by system. Lower forecast error is better."""
    a, b = left["systems"], right["systems"]
    if a.keys() != b.keys() or len(a) < 2:
        raise ValueError("Require matched systems")
    diffs = {k: a[k] - b[k] for k in a}
    omit = [fmean(v for s, v in diffs.items() if s != k) for k in diffs]
    return {
        "differences": diffs,
        "delta": fmean(diffs.values()),
        "lower": sum(d < -1e-12 for d in diffs.values()),
        "tied": sum(abs(d) <= 1e-12 for d in diffs.values()),
        "higher": sum(d > 1e-12 for d in diffs.values()),
        "leave_one_system": [min(omit), max(omit)],
    }


def compare(panel: dict) -> dict:
    pairs = [
        (f"{r}/{a}", f"original/{a}")
        for a in selection.ARMS
        for r in selection.RULES[1:]
    ]
    pairs.extend(
        (f"{r}/{left}", f"{r}/{right}")
        for r in selection.RULES
        for left, right in (("D", "F"), ("H", "D"), ("H", "F"))
    )
    return {f"{x} - {y}": contrast(panel[x], panel[y]) for x, y in pairs}


def run(
    study: trials.Study, out: Path, choices: str, issued: str, groups: dict
) -> dict:
    """Request the enrolled training rows only after verification succeeds."""
    ledger = verify(study, out, choices, issued)
    old = ids.read(study.folder / "scores.json", PREVIOUS)
    if old["protocol"]["groups"] != groups:
        raise ValueError("Different reporting groups")
    index, briefs, _ = study.load()
    catalog = read(study.pilot / "intake.json", index["intake"])["packets"]
    systems = {}
    for code, b in sorted(briefs.items()):
        token = index["tasks"][code + "/full"]["intake"]
        record = catalog[token]
        task, rows = transfer.packet(study.pilot / "intake", token, record["files"])
        name = record["system"]
        if task != b.task or name in systems:
            raise ValueError("Different public role or duplicate")
        panel = {"code": code}
        for fold in ("A", "B", "full"):
            key = f"{code}/{fold}"
            design = index["tasks"][key]
            if pilot_check._positions(len(rows), fold) != (
                design["fit_indices"],
                design["request_indices"],
            ):
                raise ValueError("Different training split")
            batch = ids.read(
                out / "issued" / key / "forecasts.json", ledger["tasks"][key]
            )
            decision = ids.read(
                out / "selected" / key / "selection.json", batch["decision"]
            )
            req = ids.read(
                study.pilot / "requests" / (key + ".json"), design["request"]
            )["schedules"]
            events = score.events(rows, b, design, req, batch["forecasts"])
            comp = aggregate(events, decision["selected"])
            for label, values in comp.items():
                r, a = label.split("/")
                if (
                    r == "original"
                    and values["nmse"] != old["systems"][name][fold][a]["nmse"]
                ):
                    raise ValueError("Original score changed")
                if fold == "full" and values["primary"] == values["n"]:
                    expected = decision["selected"][r][a]["loss"]
                    if not isclose(
                        values["nmse"], expected, abs_tol=1e-10, rel_tol=1e-8
                    ):
                        raise ValueError("Reconstruction disagrees with the sealed fit")
            detail = ids.write(
                out / "scores" / key / "events.json",
                locks.plain(
                    {
                        "key": key,
                        "verified": issued,
                        "issued": batch[ids.DIGEST],
                        "decision": batch["decision"],
                        "events": events,
                    }
                ),
            )
            panel[fold] = {**comp, "detail": detail[ids.DIGEST]}
        systems[name] = panel
    figures = summary(systems, groups)
    return ids.write(
        out / "scores.json",
        locks.plain(
            {
                "plan": {
                    "source": ids.sha(Path(__file__)),
                    "prior": PREVIOUS,
                    "selection": choices,
                    "issued": issued,
                    "groups": groups,
                    "metrics": ids.sha(Path(score.__file__)),
                    "checks": ids.sha(Path(pilot_check.__file__)),
                },
                "systems": systems,
                "summary": figures,
                "comparisons": {k: compare(v) for k, v in figures.items()},
            }
        ),
    )


if __name__ == "__main__":
    cli = trials.cli()
    cli.add_argument("out", type=Path)
    cli.add_argument("choices")
    cli.add_argument("issued")
    cli.add_argument("--groups", type=json.loads, required=True)
    a = cli.parse_args()
    res = run(
        trials.Study(a.pilot, a.replay, a.folder), a.out, a.choices, a.issued, a.groups
    )
    print({k: v["mean"] for k, v in res["summary"]["omitted"].items()})
    print(res[ids.DIGEST])
