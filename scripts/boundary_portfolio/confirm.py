"""Reconstruct a primary change on training records and counterexample inputs.

The challenger and the reference are independently integrated from their
serialized flows, with no domain clipping and no changes to the estimator.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths.integrate import inputs
from scripts.graph_completion import validate
from scripts.graph_release import locks
from scripts.information_revision import comparison, tables, upstream
from scripts.joint_admission import replay
from scripts.model_discovery import inputs as problem_input

from . import choose, forecast, method, panel, single


def _expect(value):
    if not value:
        raise ValueError("Unreconciled mechanism, displacement or delivery")


def movement(t, point, q, first, second):
    """Compare raw primaries at equal elapsed times. No substitution credit."""
    scales, duration = validate.units(t.rows)
    var = comparison.variances(t.rows)
    cert = point["boundary"]
    target = t.brief.keys[cert["target"]]
    clock = np.asarray(q["time"], float)
    h = (clock - clock[0]) / duration
    n = cert["extra_term"]
    delta = point["result"]["theta"][n]
    _expect(
        delta == cert["offset"]
        and cert["verified"]
        and len(point["model"]["flows"]) == n + 1
    )
    jump = delta * scales[target] / cert["decay"]
    _expect(
        np.isclose(
            jump / np.sqrt(var[target]), cert["maximum_sd"], atol=1e-14, rtol=1e-11
        )
    )
    analytic = jump * (-np.expm1(-cert["decay"] * h))
    predicted = {
        k: np.asarray(y, float) + (analytic if k == target else 0.0)
        for k, y in first.items()
    }
    errors = validate.discrepancy(predicted, second, var)
    actual = validate.discrepancy(first, second, var)
    return {
        "terminal_movement_sd": actual["max_sd"],
        "displacement_error_sd": errors["max_sd"],
        "all_time_bound_sd": cert["maximum_sd"],
    }


def independent(t, service, q, cache):
    key = p.digest([service, q, t.brief.keys, validate.units(t.rows)])
    if key not in cache:
        y = validate.replay(
            validate.system(t.brief.keys, service["selected"]),
            validate.units(t.rows),
            q,
        )
        answer, bad = forecast.answer(t, service, q)
        err = None
        if not bad:
            err = validate.discrepancy(
                answer["curve"]["targets"], y, comparison.variances(t.rows)
            )["max_sd"]
        cache[key] = y, answer, bad, err
    return cache[key]


def check(t, old, new, q, cache, *, witness=None):
    a, first, refused, err_a = independent(t, old, q, cache)
    b, second, rejected, err_b = independent(t, new, q, cache)
    chosen = new["selected"]
    if witness:
        role, prior = witness
        _expect(prior["minimum"] == min(a[role]) and prior["served"] == first["served"])
    else:
        role = None
        _expect(not refused and not rejected)
    shift = movement(t, chosen, q, a, b) if chosen["source"] == "terminal" else None
    return locks.plain(
        {
            "design": p.digest(q),
            "prior_min": float(min(a[role])) if role else None,
            "new_min": float(min(b[role])) if role else None,
            "prior_fallback": bool(refused),
            "new_fallback": bool(rejected),
            "prior_delivered": first["served"],
            "new_delivered": second["served"],
            "prior_discrepancy_sd": err_a,
            "new_discrepancy_sd": err_b,
            "terminal_movement_sd": None,
            "displacement_error_sd": None,
            "all_time_bound_sd": None,
            **(shift or {}),
        }
    )


def run(
    root: Path,
    public: Path,
    prior: Path,
    pin: str,
    dest: Path,
    *,
    history=None,
    index=None,
    verify=False,
):
    code = method.version()
    lock = p.load(root / "training/lock.json", pin)
    plan = p.load(root / "plan.json", lock["plan"])
    jobs, expected = panel.roster(public, prior, plan["training"], code)
    _expect(
        plan == expected
        and p.digest(code) == lock["method"]
        and set(lock["jobs"]) == set(expected["assignments"])
    )
    if bool(history) != bool(index):
        raise ValueError("Need the original record and its witness digest")
    archive = p.load(history / "index.json", index) if index else None
    token = p.save(
        dest / "plan.json",
        {
            "training": pin,
            "witness": index,
            "source": p.sha(Path(__file__)),
            "solver": p.sha(Path(validate.__file__)),
            "reconstruction": p.sha(Path(replay.__file__)),
        },
        verify=verify,
    )
    states = Counter()
    cache = {}
    records = {}
    ledgers = []
    for job in sorted(jobs, key=lambda j: j.name, reverse=verify):
        entry = lock["jobs"][job.name]
        home = root / "jobs" / job.name
        data = p.load(home / "case.json", entry["decision"])
        old, services = panel.inherited(job)
        problem = problem_input.load(job.packet, job.request)
        _expect(
            not problem.records and problem.identity == data["inputs"] == job.inputs
        )
        decisions, summary = choose.apply(problem, services, old["completion"])
        t = problem.data
        _expect(
            summary == data["completion"] and data["previous"] == job.entry["decision"]
        )
        for arm, m in decisions.items():
            _expect(m == upstream.model(home, data, arm))
        info = p.load(home / "work/study/complete.json", entry["work"])
        _expect(info["result"]["decision"] == entry["decision"])
        states[(summary["pool"], summary["terminal"]["status"])] += 1
        if not summary["invited"]:
            continue
        baseline = decisions[choose.COPIED[0]]
        final = decisions[choose.PRIMARY]
        point = final["selected"]
        rows = []
        for k, r in enumerate(t.rows):
            v = check(t, baseline, final, inputs(r), cache)
            rows.append({"type": "training", "row": k, **v})
        if archive and job.name in archive["jobs"]:
            group = p.load(
                history / job.name / "boundaries.json", archive["jobs"][job.name]
            )
            _expect(
                group["job"] == job.name
                and group["registration"] == archive["plan"]
                and group["input"] == p.digest([baseline, problem.identity])
            )
            for k, (q, target, answer) in enumerate(replay.witnesses(t, group)):
                v = check(t, baseline, final, q, cache, witness=(target, answer))
                rows.append({"type": "constant", "row": k, **v})
        ledgers.extend({"job": job.name, **q} for q in rows)
        records[job.name] = {
            "selected": final["primary"],
            "support": final["supported"],
            "original": baseline["primary"],
            "pool": summary["pool"],
            "terminal": summary["terminal"]["status"],
            "equations": single.equations(t, point),
            "sign": single.safety(t, point),
            "decision": entry["decision"],
            "cpu_ns": info["cpu_ns"],
        }
    if archive:
        _expect(set(archive["jobs"]).issubset(records))
    ledgers.sort(key=lambda a: (a["job"], a["type"], a["row"]))
    table = tables._csv(dest / "events.csv", ledgers, verify) if ledgers else None
    _expect(
        method.version() == code and p.load(root / "training/lock.json", pin) == lock
    )
    return p.save(
        dest / "index.json",
        {
            "plan": token,
            "counts": {"/".join(k): v for k, v in states.items()},
            "admissions": records,
            "events": table,
            "distinct_integrations": len(cache),
        },
        verify=verify,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("root", "prior", "public", "pin", "dest", "history", "index"):
        parser.add_argument(
            "--" + key,
            type=str if key in {"pin", "index"} else Path,
            required=key not in {"history", "index"},
        )
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
