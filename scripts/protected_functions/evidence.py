"""Recount physical starts, per-policy work and protections using training only."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import trials
from scripts.scratch_transfer import evidence as prior
from scripts.scratch_transfer import training

from . import arms, issue, statistics


def _prior(j, original):
    checked = prior.audit_job(j, original)
    for i, tag in enumerate(training.arm_names(j.rep)):
        row = checked["rows"][tag]
        extra = None
        if i:
            folder = j.home / ("library" if i == 1 else "successor")
            previous = ids.read(folder / "result.json", row["model"])
            extra = previous["effort"]
            row.update(
                proposed=bool(
                    previous["selected"]
                    and previous["selected"]["source"] == "proposal"
                ),
                decision=previous["selected"]["slot"] if previous["selected"] else None,
            )
        row.update(
            starts=row["initial_starts"] + row["revision_starts"] + row["extra_starts"],
            calls=row["initial_calls"] + row["revision_calls"] + row["extra_calls"],
            function_audits=extra["audits"] if extra else 0,
            language_calls=extra["logical_calls"] if extra else 0,
            language_attempts=extra["http_attempts"] if extra else 0,
            more_starts=0,
            more_calls=0,
            admitted=0,
        )
    return checked


def _support(original, selection):
    if original is None:
        if selection is not None:
            raise ValueError("Extra trial without an original")
    elif selection is None or selection["result"]["loss"] > original["result"]["loss"]:
        raise ValueError("Lost complete library selection")


def _extension(row, covered, baseline, record, selected, model, route):
    """Compute exposure per policy separately from calls physically shared."""
    nominal = record["decisions"][selected]
    chosen = nominal["selected"]
    _support(baseline, chosen)
    terms = [record["slots"][name] for name in nominal["slots"]]
    reply = record["response"] if route == "language" else None
    work = arms.efforts(terms, reply)
    if (
        work != nominal["extra"]
        or work["starts"] > 3
        or work["calls"] > 108 * work["starts"]
        or nominal["group"] != route
        or (baseline is not None and trials.best(baseline, terms) != chosen)
        or nominal["changed"] != (baseline != chosen)
    ):
        raise ValueError("Unexpected protected decision or term budget")
    reported = (reply or {}).get("draws", [{}])[0]
    lang = [r for r in terms if r["source"] == "language"]
    admitted = [r for r in lang if r["admissible"]]
    selected_language = bool(chosen and chosen["source"] == "language")
    if (
        (row["formal"] and not nominal["supported"])
        or (selected_language != (chosen in admitted))
        or any(
            r["addition"]["term"]["operation"] not in reported["operations"]
            for r in lang
        )
    ):
        raise ValueError("Unsupported change to authorization or support")
    return {
        "model": model,
        "training_nmse": chosen["result"]["loss"] if chosen else None,
        "source": chosen["source"] if chosen else None,
        "decision": chosen["slot"] if chosen else None,
        "changed": nominal["changed"],
        "group": route,
        "starts": row["starts"] + len(terms),
        "calls": row["calls"] + work["calls"],
        "function_audits": row["function_audits"] + work["audits"],
        "more_starts": len(terms),
        "more_calls": work["calls"],
        "language_calls": work["logical_calls"],
        "language_attempts": work["http_attempts"],
        "proposal_starts": len(lang),
        "proposal_admitted": len(admitted),
        "proposal_qualified": sum(r["result"] is not None for r in lang),
        "proposed": selected_language,
        "admitted": sum(v["admissible"] for v in terms),
        "selected_operation": chosen["addition"]["term"]["operation"]
        if chosen and chosen.get("addition")
        else None,
        "closest": chosen["nomination"]["closest_library_cosine"]
        if selected_language
        else None,
        "rejections": dict(Counter(reason for r in lang for reason in r["reasons"])),
        **prior._assessment(
            chosen["review"] if chosen else None, covered, nominal["supported"]
        ),
    }


def _reconcile(j, root, job, prior_job, details):
    ext = job["extension"]
    current = root / "fits" / j.name
    prepared = p.load(current / "assignment.json", ext["assignment"])
    screen = p.load(current / "screen.json", prepared["screen"])["details"]
    record = p.load(current / "result.json", ext["result"])
    timer = p.load(current / "work/comparison/complete.json", ext["work"])
    label = training.arm_names(j.rep)[1]
    library = ids.read(j.home / "library/result.json", job["models"][label])
    if (
        timer["result"] != {k: ext[k] for k in ("assignment", "result", "models")}
        or prepared["previous"] != prior_job["receipt"]
        or library[p.SEAL] != record["library"]
        or record["registration"] != ext["assignment"]
        or record["physical_extra"]
        != arms.efforts(list(record["slots"].values()), record["response"])
    ):
        raise ValueError("Broken protected receipt chain")
    if screen["scope"] == "ordinary":
        third = training.arm_names(j.rep)[2]
        other = ids.read(j.home / "successor/result.json", job["models"][third])
        if record["response"] != other["language"]:
            raise ValueError("Different ordinary answer")
    elif screen["scope"] == "broader":
        if record["response"]["plan"] != prepared["request"]:
            raise ValueError("Different exploratory answer")
        details["requests"].extend(prior._requests(record["response"], "function"))
    elif record["response"]:
        raise ValueError("Uninvited call")
    group = arms.groups(screen)
    for key in arms.ADDITIONAL:
        name = f"{key}.s{j.rep}"
        pin = job["models"][name]
        result = p.load(current / "models" / (key + ".json"), pin)
        if (
            result["result"] != ext["result"]
            or result["selected"] != record["decisions"][key]["selected"]
            or result["supported"] != record["decisions"][key]["supported"]
        ):
            raise ValueError("Changed exported fit")
        details["rows"][name] = _extension(
            details["rows"][label],
            library["covered"],
            library["selected"],
            record,
            key,
            pin,
            group[key],
        )
    details["work"]["protected"] = {
        k: timer[k] for k in ("cpu_ns", "wall_ns", "interrupted")
    }
    response = (record["response"] or {}).get("draws", [{}])[0]
    lang = (record["terms"] or {}).get("profile", {}).get("language", {})
    diagnostics = {
        "scope": screen["scope"],
        "stage": screen["original"]["stage"],
        "diagnostic": screen["diagnostic"],
        "bound": (screen.get("bound") or {}).get("bound"),
        "witness": bool((screen.get("bound") or {}).get("witnesses")),
        "locations": screen["original"].get("locations", 0),
        "within_sample": screen["original"].get("within_sample", 0),
        "operations": response.get("operations", []),
        "expressions": dict(Counter(response.get("slots", {}).values())),
        "finish": response.get("finish"),
        "parsed": response.get("status"),
        "new_terms": {
            k: v for k, v in lang.items() if k not in ("shortlist", "normalized")
        },
        "physical_extra": record["physical_extra"],
    }
    return diagnostics


def costs(cases: dict, arm: str) -> dict:
    rows = [v[a] for v in cases.values() for a in statistics.labels(arm)]
    totals = (
        "starts",
        "calls",
        "function_audits",
        "language_calls",
        "language_attempts",
        "more_starts",
        "more_calls",
        "proposal_starts",
        "proposal_admitted",
        "proposal_qualified",
        "proposed",
        "changed",
        "admitted",
        "formal",
    )
    return {
        "fits": len(rows),
        **{k: sum(r.get(k, 0) for r in rows) for k in totals},
        "novel_selected": sum(
            r.get("closest") is not None and r["closest"] < 0.99 for r in rows
        ),
        "denied_reasons": dict(
            sum((Counter(r.get("rejections", {})) for r in rows), Counter())
        ),
        "sources": dict(Counter(r["source"] or "none" for r in rows)),
        "choices": dict(
            Counter(r["selected_operation"] for r in rows if r.get("proposed"))
        ),
    }


def run(panel: Path, reference: Path, root: Path, pin: str):
    lock, original, jobs = issue.load_lock(panel, reference, root, pin)
    cells, screen, requests, clocks = {}, {}, [], {}
    for j in jobs:
        init = original["jobs"][j.name]
        data = _prior(j, init)
        if j.rep is not None:
            screen[j.name] = _reconcile(j, root, lock["jobs"][j.name], init, data)
        cells.setdefault(j.case, {}).update(data["rows"])
        requests.extend(data["requests"])
        clocks[j.name] = data["work"]
    if any(set(v) != set(lock["arms"]) for v in cells.values()):
        raise ValueError("Incomplete receipts")
    service = prior.language_summary(requests)
    profile = {k: costs(cells, k) for k in (*statistics.SIMPLE, *statistics.HYBRID)}
    collection = {}
    for stage, source, tag in (
        ("initial", reference, "initial"),
        ("function", reference, "function"),
        ("extra", root, "function"),
    ):
        folder = source / "transfers" / stage
        roster = (
            p.load(folder / "bundle.json")["roster"]
            if (folder / "bundle.json").is_file()
            else {}
        )
        used = {v["plan"] for v in requests if v["stage"] == tag}
        if not set(roster) <= used:
            raise ValueError("Extra response outside the record")
        timers = [p.load(folder / "cache" / k / "timing.json") for k in roster]
        collection[stage] = {
            "requests": len(roster) * (4 if tag == "initial" else 1),
            "seconds": sum(v["wall_ns"] for v in timers) / 1e9,
        }
    if sum(v["requests"] for v in collection.values()) != service["physical"]:
        raise ValueError("Unmatched physical draws")
    payload = {
        "training": pin,
        "method": ids.sha(Path(__file__)),
        "cases": cells,
        "diagnostics": screen,
        "costs": profile,
        "cpu_s": {
            k: sum(v.get(k, {}).get("cpu_ns", 0) for v in clocks.values()) / 1e9
            for k in sorted({s for v in clocks.values() for s in v})
        },
        "interrupted": sum(
            w["interrupted"] for v in clocks.values() for w in v.values()
        ),
        "service": service,
        "collector": collection,
    }
    digest = ids.write(root / "analysis/training.json", payload)[ids.DIGEST]
    return {
        "evidence": digest,
        "jobs": len(jobs),
        "models": sum(len(v) for v in cells.values()),
        "requests": service["physical"],
        "interrupted": payload["interrupted"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("panel", "reference", "root"):
        parser.add_argument(name, type=Path)
    parser.add_argument("training")
    a = parser.parse_args()
    print(json.dumps(run(a.panel, a.reference, a.root, a.training), sort_keys=True))


if __name__ == "__main__":
    main()
