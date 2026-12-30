"""Read-only audit of fitting costs, language use and protected scientific checks."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids

from . import paired, registry, study, training

FIELDS = ("citation", "kind", "role", "source", "target", "actor")
COUNTERS = ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens")


def _check(rows: list[dict]) -> dict:
    """Preserve unresolved, conflicting and absent evidence as distinct statuses."""
    values = {}
    for row in rows:
        if not row.get("citation"):
            continue
        key = "|".join(str(row.get(f, "")) for f in FIELDS)
        if key in values:
            raise ValueError("Ambiguous duplicate claim")
        values[key] = row["status"]
    return values


def _assessment(review: dict | None, covered: bool, support: bool) -> dict:
    grade = review["grade"] if review else "no_fit"
    if bool(covered and grade == "supported") != support:
        raise ValueError("Unexpected promotion")
    return {
        "formal": support,
        "grade": grade,
        "claims": _check(review["checks"] if review else []),
    }


def _requests(row: dict | None, stage: str) -> list:
    if not row:
        return []
    return [
        {
            "stage": stage,
            "plan": row["plan"],
            "slot": v["slot"],
            "attempts": v["attempts"],
            "status": v["status"],
            "finish": v["finish"],
            "usage": v["usage"],
            "profile": v.get("fingerprint"),
            "service_id": v.get("response_id", v.get("id")),
        }
        for v in row["draws"]
    ]


def _base(record: dict) -> tuple[dict, list]:
    choice = record["strategies"].get(record["primary"], {})
    winner = choice.get("selected", {}).get(choice.get("forecast"))
    language = record.get("language", {})
    draws = _requests((language.get("turns") or [None])[0], "initial")
    starts = record["charged"]
    calls = record["numerical_calls"]
    revision = choice.get("charged", 0)
    rcalls = choice.get("numerical_calls", 0)
    if (
        starts > 40
        or revision > 20
        or calls > 108 * starts
        or rcalls > 108 * revision
        or len(draws) != record["sketch_requests"]
        or sum(v["attempts"] for v in draws) != language.get("attempts", 0)
    ):
        raise ValueError("Unregistered graph effort")
    origins = language.get("initial_sources", {})
    sources = choice.get("source_slots", [])
    result = {
        "model": record[p.SEAL],
        "source": "graph",
        "training_nmse": winner["fit"]["result"]["loss"] if winner else None,
        "initial_starts": starts,
        "initial_calls": calls,
        "revision_starts": revision,
        "revision_calls": rcalls,
        "extra_starts": 0,
        "extra_calls": 0,
        "action": choice.get("action"),
        "graph_changed": choice.get("changed", False),
        "before": choice.get("before", {}).get("grade"),
        "before_claims": _check(choice.get("before", {}).get("checks", [])),
        "initial_origins": sorted(origins.get(key, "algorithm") for key in sources),
        "initial_nominations": dict(Counter(origins.values())),
        "draws": len(draws),
        "parsed": sum(v["status"] == "parsed" for v in draws),
        **_assessment(
            winner["assessment"] if winner else None,
            record["covered"],
            choice.get("forecast_supported", False),
        ),
    }
    return result, draws


def _continued(base: dict, record: dict) -> tuple[dict, list]:
    efforts = record["effort"]
    baseline = record["base_effort"]
    slots = record["slots"]
    winner = record["selected"]
    draws = _requests(record["language"], "function")
    proposed = [s for s in slots if s["source"] == "proposal"]
    if (
        any(
            baseline[k] != base[k]
            for k in (
                "initial_starts",
                "revision_starts",
                "initial_calls",
                "revision_calls",
            )
        )
        or baseline["sketch_requests"] != base["draws"]
        or record["before_nmse"] != base["training_nmse"]
        or record["parent"] != base["model"]
        or efforts["starts"] != len(slots)
        or len(slots) > 7
        or any(s["work"]["calls"] > 108 for s in slots)
        or sum(s["work"]["calls"] for s in slots) != efforts["calls"]
        or len(draws) != efforts["logical_calls"]
        or sum(v["attempts"] for v in draws) != efforts["http_attempts"]
        or len(proposed) != efforts["proposed_starts"]
        or len(proposed) > 3
    ):
        raise ValueError("Unmatched fit or parent cost")
    gate = record["gate"]
    answer = record["language"]["draws"][0] if draws else {}
    operations = answer.get("operations", [])
    admitted = [s for s in proposed if s["admissible"]]
    if (
        bool(draws) != (record["mode"] == "auto" and gate["ask"])
        or any(s["addition"]["term"]["operation"] not in operations for s in proposed)
        or bool(winner and winner["source"] == "proposal") != (winner in admitted)
    ):
        raise ValueError("Unexpected nomination or admission")
    result = {
        k: base[k]
        for k in (
            "initial_starts",
            "initial_calls",
            "revision_starts",
            "revision_calls",
        )
    }
    result.update(
        {
            "model": record[p.SEAL],
            "source": winner["source"] if winner else None,
            "training_nmse": winner["result"]["loss"] if winner else None,
            "invitation": gate["ask"],
            "reason": gate["reason"],
            "recheck": record.get("recheck"),
            "extra_starts": efforts["starts"],
            "extra_calls": efforts["calls"],
            "slots": dict(Counter(s["source"] for s in slots)),
            "operations": operations,
            "parse_status": answer.get("status"),
            "expressions": dict(Counter(answer.get("slots", {}).values())),
            "eligible_directions": sum(
                bool(s["eligible"])
                for s in (record.get("extra_directions") or {}).get("ranked", [])
            ),
            "proposal_starts": len(proposed),
            "proposal_qualified": sum(bool(s["result"]) for s in proposed),
            "proposal_admitted": len(admitted),
            "proposal_terms": [s["addition"]["term"]["operation"] for s in proposed],
            "rejections": dict(Counter(r for s in proposed for r in s["reasons"])),
            "selected_operation": (
                winner["addition"]["term"]["operation"]
                if winner and winner.get("addition")
                else None
            ),
            **_assessment(
                winner["review"] if winner else None,
                record["covered"],
                record["supported"],
            ),
        }
    )
    return result, draws


def audit_job(j: paired.Job, expected: dict) -> dict:
    done = p.load(j.home / "done.json", expected["receipt"])
    _, actions = paired.cached(j, done["source"])
    keys = training.arm_names(j.rep)
    models = done["models"]
    if models != expected["models"] or set(models) != set(keys):
        raise ValueError("Unknown service model")
    graph = ids.read(j.home / "frozen/result.json", models[keys[0]])
    base, draws = _base(graph)
    reports = {keys[0]: base}
    stages = {k: v for k, v in actions.items() if k != "prefix"}
    if "continuation" in done:
        stages["answer"] = done["continuation"]
    for label, folder in zip(
        keys[1:], ("library", "successor")[: len(keys) - 1], strict=True
    ):
        record = ids.read(j.home / folder / "result.json", models[label])
        reports[label], turn = _continued(base, record)
        draws.extend(turn)
    return {
        "rows": reports,
        "requests": draws,
        "work": {
            name: {k: v[k] for k in ("cpu_ns", "wall_ns", "interrupted")}
            for name, v in stages.items()
        },
    }


def language_summary(requests: list[dict]) -> dict:
    ids_used = [v["service_id"] for v in requests if v["service_id"]]
    unique = {(v["plan"], v["slot"]): v for v in requests}
    fresh = [v["service_id"] for v in unique.values() if v["service_id"]]
    result = {
        "logical": len(requests),
        "physical": len(unique),
        "service_ids_given": len(ids_used),
        "reused_ids": len(fresh) - len(set(fresh)),
    }
    for phase in ("initial", "function"):
        rows = [v for v in unique.values() if v["stage"] == phase]
        result[phase] = {
            "requests": len(rows),
            "attempts": sum(v["attempts"] for v in rows),
            "finish": dict(Counter(v["finish"] for v in rows)),
            "parse": dict(Counter(v["status"] for v in rows)),
            "tokens": {k: sum(v["usage"].get(k) or 0 for v in rows) for k in COUNTERS},
            "reported": {
                k: sum(v["usage"].get(k) is not None for v in rows) for k in COUNTERS
            },
        }
    return result


def run(panel: Path, root: Path, pin: str) -> dict:
    record = p.load(root / "training/lock.json", pin)
    _, jobs = study.schedule(panel, root, record["enrollment"])
    if {j.name for j in jobs} != set(record["jobs"]):
        raise ValueError("Incomplete training enrollment")
    cells = {}
    requests = []
    work = {}
    for job in jobs:
        details = audit_job(job, record["jobs"][job.name])
        cells.setdefault(job.case, {}).update(details["rows"])
        work[job.name] = details["work"]
        requests += details["requests"]
    if any(set(v) != set(registry.ARMS) for v in cells.values()):
        raise ValueError("Incomplete policy roster")
    service = language_summary(requests)
    seconds = sum(r["cpu_ns"] for v in work.values() for r in v.values()) / 1e9
    messages = {}
    for stage in ("initial", "function"):
        folder = root / "transfers" / stage
        tags = {v["plan"] for v in requests if v["stage"] == stage}
        messages[stage] = (
            sum(
                p.load(folder / "cache" / tag / "timing.json")["wall_ns"]
                for tag in tags
            )
            / 1e9
        )
    body = {
        "training": pin,
        "cases": cells,
        "service": service,
        "work": work,
        "cpu_s": seconds,
        "collector_s": messages,
    }
    tag = p.save(root / "analysis/training.json", body)
    return {
        "evidence": tag,
        "cpu_s": seconds,
        "service": service,
        "collector_s": messages,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("panel", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("training")
    args = parser.parse_args()
    print(json.dumps(run(args.panel, args.root, args.training), sort_keys=True))


if __name__ == "__main__":
    main()
