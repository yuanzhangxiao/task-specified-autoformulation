"""Freeze clean estimates first. Isolate the informed diagnostic from prediction."""

from __future__ import annotations

from pathlib import Path
from statistics import fmean
from time import perf_counter

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_extrapolation import train
from scripts.graph_findings import replay
from scripts.graph_release import locks, release
from scripts.orion_grouped import panel as grouped
from scripts.orion_grouped.panel import _record

from . import measure, solve
from . import run as fit


def revision():
    """Extend the solver identity with every measurement and replay helper."""
    paths = [
        Path(__file__),
        Path(measure.__file__),
        Path(replay.__file__),
        Path(grouped.__file__),
    ]
    return content_hash([fit.identity(), [p.read_text() for p in paths]])


def forecasts(a, key, jobs, ledger):
    """Evaluate only unlabelled requests. Each decision is already sealed."""
    requests = {r["trajectory_id"]: inputs(r) for r in release.packet(a.public)[1]}
    records = {}
    for tag, (meta, rows, _) in jobs.items():
        if not meta["omit"]:
            continue
        decision, pool, _ = ledger[tag]
        records[tag] = {}
        for idx in meta["omit"]:
            q = requests[idx]
            item = measure.issue(pool, decision["near"], q, rows)
            records[tag][idx] = {"request": content_hash(q), **item}
    return _record(
        a.root / "forecasts.json", {"plan": key, "records": records}, a.stage == "issue"
    )


def diagnose(a, stamp, jobs, ledger):
    """Transport just the chosen full point. Never pass omitted requests here."""
    decision, pool, _ = ledger["full"]
    source = pool[decision["choices"]["loss"]]
    base = a.root / "informed"
    key = content_hash([stamp, source["artifact_sha256"], "diagnostic-only"])
    work = []
    for tag, (meta, rows, parent) in jobs.items():
        if meta["omit"]:
            if a.stage == "diagnose":
                (base / tag).mkdir(parents=True, exist_ok=True)
            work.append((base, tag, "informed", key, rows, parent, source))
    if a.stage == "diagnose":
        train.execute(fit.worker, work, a.workers)
    checks = {}
    for _, tag, *_rest in work:
        trial = fit.recover(base, tag, key, ["informed"])["informed"]
        checks[tag] = trial
    receipt = _record(
        base / "receipt.json",
        {
            "forecasts": stamp,
            "full_model": source["artifact_sha256"],
            "scope": "No forecasts or model choices from any informed fit",
            "records": {k: content_hash(t) for k, t in checks.items()},
        },
        a.stage == "diagnose",
    )
    return receipt, checks, source


def _outcomes(held, issued, decision, pool):
    events = {}
    for r in held:
        idx = r["trajectory_id"]
        frozen = issued[idx]
        if frozen["request"] != content_hash(inputs(r)):
            raise ValueError("Wrong frozen input")
        values = {}
        for k, v in frozen["values"].items():
            values[k] = (
                v if "failure" in v else measure.evaluate(pool[k], r, v["curve"])
            )
        events[idx] = {k: v for k, v in frozen.items() if k != "values"} | {
            "arms": {arm: values[k] for arm, k in decision["choices"].items()},
            "alternatives": values,
        }
    return events


def _audit(rows, held, ledger, issued, informed, source):
    """Use omitted outcomes only in the already-frozen clean prediction comparison."""
    decision, pool, trials = ledger
    data, _ = solve.context(rows, pool["original"])
    judge = solve.m.search.Judge(data)
    clean = {}
    for k, model in pool.items():
        solve.change.verify(model, "v4")
        point = [model["parameters"][name] for name in solve.m.NAMES]
        if (
            judge.assess(point) != model["optimizer"]["selection"]
            or judge.certify(point) != model["audit"]
        ):
            raise ValueError("Changed fit or scientific eligibility")
        clean[k] = measure.fitting(model, rows, judge.sim, detail=not held)
    work = {
        k: {
            "evaluations": trial.get("optimizer", {}).get("evaluations", 0),
            "screened": len(trial["screening"].get("losses", [])),
            "failure": trial.get("failure"),
        }
        for k, trial in trials.items()
    }
    audit = {
        "choices": decision["choices"],
        "near": decision["near"],
        "work": work,
        "fitting": clean,
        "events": _outcomes(held, issued, decision, pool),
    }
    if informed is not None:
        if source is None:
            raise ValueError("Missing full diagnostic source")
        diagnostic = measure.diagnostic(rows, judge, source, informed)
        audit["informed"] = diagnostic
        audit["demonstrated_clean_loss_gap"] = measure.supported_gap(clean, diagnostic)
    return audit


def _score_worker(path, key, tag, rows, held, ledger, issued, informed, source, verify):
    start = perf_counter()
    path = path / tag
    bound = content_hash([key, tag])
    if verify:
        saved = _record(
            path / "audit.json",
            {
                "plan": bound,
                "value": _audit(rows, held, ledger, issued, informed, source),
            },
            False,
        )["value"]
    else:
        path.mkdir(parents=True, exist_ok=True)
        saved = locks.stage(
            path,
            "audit",
            bound,
            lambda: _audit(rows, held, ledger, issued, informed, source),
        )
    print("checked", tag, round(perf_counter() - start, 1), flush=True)
    return tag, saved


def score(a, jobs, ledger, frozen, diagnostic):
    receipt, records, source = diagnostic
    root = a.root / "reports"
    key = receipt["artifact_sha256"]
    rows = {r["trajectory_id"]: r for r in release.packet(a.public)[1]}
    work = [
        (
            root,
            key,
            tag,
            retained,
            [rows[i] for i in meta["omit"]],
            ledger[tag],
            frozen["records"].get(tag, {}),
            records.get(tag),
            source if meta["omit"] else None,
            a.stage == "verify",
        )
        for tag, (meta, retained, _) in jobs.items()
    ]
    reports = train.execute(_score_worker, work, a.workers)
    arms = reports["full"]["choices"].keys()
    summaries = {}
    for mode in ("event", "group"):
        events = {}
        parts = {}
        for tag in sorted(reports):
            if not tag.startswith(mode + "/"):
                continue
            result = reports[tag]
            part = result["events"]
            parts[tag] = {
                "choices": result["choices"],
                "events": list(part),
                "nmse": {
                    k: fmean(v["arms"][k]["nmse"] for v in part.values())
                    if all("nmse" in v["arms"][k] for v in part.values())
                    else None
                    for k in arms
                },
                "training": {
                    k: result["fitting"][s]["nmse"]
                    for k, s in result["choices"].items()
                },
                "demonstrated_clean_loss_gap": result["demonstrated_clean_loss_gap"],
            }
            events.update(part)
        if events.keys() != rows.keys():
            raise ValueError("Missing issued event")
        summaries[mode] = {"aggregate": measure.summary(events, arms), "parts": parts}
    return _record(
        root / "scores.json",
        {
            "diagnostic": key,
            "forecasts": frozen["artifact_sha256"],
            "scores": summaries,
            "reports": {tag: content_hash(v) for tag, v in reports.items()},
        },
        a.stage == "score",
    )


def run(a):
    with _lock(a.root):
        before = revision()
        clean, jobs, ledger = fit.verified(a)
        frozen = forecasts(a, content_hash([before, clean]), jobs, ledger)
        if a.stage == "issue":
            return frozen
        info = diagnose(a, frozen["artifact_sha256"], jobs, ledger)
        if a.stage == "diagnose":
            return info[0]
        if before != revision():
            raise ValueError("Changed panel source")
        return score(a, jobs, ledger, frozen, info)
