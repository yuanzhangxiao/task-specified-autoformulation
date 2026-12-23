"""Independent numerical reconstruction of a *committed* formal validation batch.

Supply all five external artifact identifiers. Checks the forecast roster before
opening the key. No fitting, score-file globbing, model selection or test mode.
"""

from __future__ import annotations

import argparse
import io
import json
import math
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, pairwise
from pathlib import Path
from statistics import fmean, median
from zipfile import ZipFile

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import orion_freeze_audit as train
from scripts.formal_evaluation import identity
from scripts.formal_tasks import observed
from scripts.graph_release import locks
from scripts.orion_freeze_audit import check, digest

SEAL = "artifact_sha256"
PINS = ("method", "requests", "predictions", "outcomes", "summary")
ROLES = {
    "inputs": "external_inputs",
    "auxiliaries": "auxiliaries",
    "covariates": "fixed_covariates",
    "initial": "targets",
}


def _unique(pairs: list) -> dict:
    check(len(pairs) == len(dict(pairs)), "Duplicate JSON key")
    return dict(pairs)


def _read(path: Path, expected: str) -> dict:
    """Check both the content and the independently supplied commitment."""
    check(path.is_file() and not path.is_symlink(), "Expected a regular artifact")
    record = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    check(
        record.pop(SEAL, None) == expected == digest(record),
        f"Commitment mismatch for {path.name}",
    )
    return record


def _scale(values: list) -> float:
    """Check pooled population SD using a separate, compensated sum."""
    if min(values) == max(values):
        return 0.0
    center = fmean(values)
    sd = float(np.std(values, dtype=np.float64))
    check(
        math.isfinite(sd)
        and sd > 0
        and math.isclose(
            sd, math.sqrt(fmean((x - center) ** 2 for x in values)), rel_tol=1e-12
        ),
        "Unstable training variance",
    )
    return sd


def _check_training(item: dict, packet: tuple) -> dict:
    prompt, data = packet
    rows = train.read_rows(data)
    sd = {
        k: _scale([v for r in rows for v in r["targets"][k]])
        for k in rows[0]["targets"]
    }
    check(
        sha256(prompt).hexdigest() == item["document"]
        and digest(rows) == item["training"]
        and digest(list(map(train.request, rows))) == item["training_designs"],
        "Training packet differs",
    )
    check(
        sd == item["scales"] and train.panel(rows) == item["panel"],
        "Training scales or panel differ",
    )
    return sd


def _routes(item: dict, entry: dict, models: ZipFile) -> list[set]:
    """Reconstruct actual model identities, domains and measured starts by route."""
    binding = item["binding"]
    names = binding["names"]
    channels = binding["formal"]["channels"]
    check(
        names == {f"channel{i:06d}": c["name"] for i, c in enumerate(channels, 1)}
        and binding["selection"] == entry["selection"],
        "Wrong declaration or selection",
    )
    saved, base, bank, _ = train.load_model(models, entry, binding["public"], None)
    domains = {
        k: c["domain"]
        for k, c in zip(sorted(names), channels, strict=True)
        if c["role"] == "targets"
    }
    check(
        {names[k]: s for k, s in saved["scales"].items()} == item["scales"],
        "Model scales differ",
    )
    check(
        all(item[k] == saved["graph"][k] for k in ("paths", "scientific_conclusion")),
        "Changed scientific status",
    )
    routes, starts = [], []
    for method in base["order"]:
        record = bank[method]
        check(
            record["domains"] == domains
            and set(record["measured_starts"]) <= domains.keys(),
            "Wrong model domains",
        )
        routes.append(
            {
                "method": method,
                "choice": None,
                "model": record[SEAL],
                "graph": digest(base["reviews"][method]),
            }
        )
        starts.append(set(record["measured_starts"]))
    if saved["primary"] is not None:
        p = saved["primary"]
        routes.insert(
            0,
            {
                "method": None,
                "choice": p["choice"],
                "model": digest(p),
                "graph": digest(saved["graph"]),
            },
        )
        starts.insert(0, starts[0])
    check(routes == item["routes"], "Different committed fallback order")
    return starts


def _finite(v) -> bool:
    return type(v) in (float, int) and math.isfinite(v)


def _curve(values: list, n: int, domain: str = "unspecified") -> None:
    check(
        isinstance(values, list) and len(values) == n and all(map(_finite, values)),
        "Incomplete or nonfinite samples",
    )
    check(
        domain == "unspecified"
        or (domain == "nonnegative" and min(values) >= 0)
        or (domain == "positive" and min(values) > 0),
        "Invalid domain",
    )


def _design(binding: dict, slot: dict, i: int) -> dict:
    """Verify a slot including duplicates, then translate to declared coordinates."""
    x = slot["schedule"]
    check(
        slot.keys() == {"slot", "schedule"}
        and slot["slot"] == digest([binding["public"], i, x]),
        "Wrong slot",
    )
    check(x.keys() == {"time", *ROLES}, "Unexpected schedule information")
    t = x["time"]
    _curve(t, len(t))
    check(len(t) > 1 and all(a < b for a, b in pairwise(t)), "Invalid clock")
    names = {v: k for k, v in binding["names"].items()}
    encoded = {"time": t}
    for role, declared in ROLES.items():
        domain = {
            c["name"]: c["domain"]
            for c in binding["formal"]["channels"]
            if c["role"] == declared
        }
        check(x[role].keys() == domain.keys(), "Incorrect input roles")
        encoded[role] = {names[k]: v for k, v in x[role].items()}
        for k, v in x[role].items():
            if role in ("inputs", "auxiliaries"):
                _curve(v, len(t))
            elif role == "initial":
                _curve([v], 1, domain[k])
            else:
                check(_finite(v), "Nonfinite covariate")
    return encoded


def _issued(item: dict, starts: list[set], schedule: dict, record: dict) -> set:
    """Reject fallback mislabeling and changed state starts before key access."""
    check(record["design"] == digest(schedule), "Unbound forecast")
    if "failed" in record:
        check(
            record.keys() == {"design", "failed"}
            and isinstance(record["failed"], str)
            and record["failed"],
            "Ambiguous failure",
        )
        return set()
    route = {
        "model": record["model"],
        "method": record.get("method"),
        "choice": record.get("primary"),
        "graph": digest(record["review"]),
    }
    i = item["routes"].index(route)
    check(record["fallback"] is bool(i), "Incorrect fallback flag")
    labels = item["binding"]["names"]
    domains = {
        c["name"]: c["domain"]
        for c in item["binding"]["formal"]["channels"]
        if c["role"] == "targets"
    }
    check(
        record["predicted"].keys() == schedule["initial"].keys(),
        "Missing or extra output",
    )
    revision = route["method"] is None
    for k, y in record["predicted"].items():
        _curve(y, len(schedule["time"]), domains[labels[k]])
        if k in starts[i]:
            check(
                math.isclose(
                    y[0],
                    schedule["initial"][k],
                    abs_tol=1e-9 if revision else 1e-14,
                    rel_tol=1e-10 if revision else 2e-14,
                ),
                "Changed measured start",
            )
    return {labels[k] for k in starts[i]}


def _preflight(root: Path, training: Path, pins: dict):
    """No outcome or score path is read here."""
    method = _read(root / "method/method.json", pins["method"])
    check(
        method["rules"] == identity.rules()
        and method["protocol"] == identity.FORMAT
        and method["runtime"] == identity.runtime(method["files"]),
        "Different frozen method",
    )
    public = _read(root / "intake/public/requests.json", pins["requests"])
    check(
        public.keys() == {"method", "split", "batch"}
        and public["split"] == "val"
        and public["method"] == pins["method"],
        "Expected registered validation requests",
    )
    issued = _read(root / "issued/predictions.json", pins["predictions"])
    check(
        issued.keys() == {"method", "request", "predictions"}
        and issued["method"] == pins["method"]
        and issued["request"] == pins["requests"],
        "Unlinked prediction batch",
    )
    tasks = method["tasks"]
    batch, preds = public["batch"], issued["predictions"]
    tags = {v["binding"]["public"] for v in tasks.values()}
    packets = train.inputs(training)
    manifest = method["manifest"]["tasks"]
    check(
        tasks
        and tasks.keys() == manifest.keys() == packets.keys()
        and len(tags) == len(tasks)
        and tags == batch.keys() == preds.keys(),
        "Incomplete roster",
    )
    archive = root / "method/MODELS.zip"
    check(not archive.is_symlink(), "Linked model archive")
    data = archive.read_bytes()
    check(sha256(data).hexdigest() == method["models"], "Changed model archive")
    contexts = {}
    with ZipFile(io.BytesIO(data)) as models:
        check(
            len(set(models.namelist())) == len(models.namelist())
            and train.sealed(models, "manifest.json") == method["manifest"],
            "Changed manifest",
        )
        for name, item in tasks.items():
            binding = item["binding"]
            tag = binding["public"]
            scales = _check_training(item, packets[name])
            starts = _routes(item, manifest[name], models)
            check(len(batch[tag]) == len(preds[tag]) > 0, "Incomplete predictions")
            measured = [
                _issued(item, starts, _design(binding, r, i), p)
                for i, (r, p) in enumerate(zip(batch[tag], preds[tag], strict=True))
            ]
            contexts[name] = (item, scales, batch[tag], preds[tag], measured)
    return contexts


def _restore(batch: list, answers: list) -> list[dict]:
    """Bind hidden observations to the exact slot and public initial readings."""
    rows = []
    seen = set()
    for request, truth in zip(batch, answers, strict=True):
        event = truth["event"]
        check(
            truth.keys() == {"event", "targets", "slot"}
            and truth["slot"] == request["slot"]
            and isinstance(event, str)
            and event.strip()
            and event not in seen,
            "Changed event roster",
        )
        seen.add(event)
        schedule = request["schedule"]
        check(
            truth["targets"].keys() == schedule["initial"].keys(), "Wrong target roster"
        )
        for y in truth["targets"].values():
            _curve(y, len(schedule["time"]))
        row = {k: v for k, v in schedule.items() if k != "initial"} | {
            "trajectory_id": event,
            "targets": truth["targets"],
        }
        check(
            digest(train.request(row)) == digest(schedule),
            "Changed observation at start",
        )
        rows.append(row)
    return rows


def _mean(values) -> float | None:
    seq = list(values)
    return None if not seq or None in seq else fmean(seq)


def _summary(events: list) -> dict:
    values = [v["nmse"] for v in events]
    mean = _mean(values)
    return {
        "events": len(values),
        "scored": len(values) - values.count(None),
        "failed": sum(e["status"] == "failed" for e in events),
        "mean": mean,
        "median": median(values) if mean is not None else None,
        "worst": max(values) if mean is not None else None,
    }


def _errors(y: list, forecast: list, sd: float) -> tuple:
    """Check unscaled and normalized errors by a second, compensated reduction."""
    residuals = [float(p) - float(v) for v, p in zip(y[1:], forecast[1:], strict=True)]
    if not all(map(math.isfinite, residuals)):
        return None, None
    rmse = nmse = None
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            r = np.array(residuals, dtype=np.float64)
            rmse = float(np.sqrt(np.mean(np.square(r))))
            if sd > 0:
                nmse = float(np.mean(np.square(r / sd)))
    except FloatingPointError:
        pass
    if rmse is not None:
        check(
            math.isclose(
                rmse, math.sqrt(fmean(x * x for x in residuals)), rel_tol=1e-12
            ),
            "RMSE mismatch",
        )
    if nmse is not None:
        check(
            math.isclose(nmse, fmean((x / sd) ** 2 for x in residuals), rel_tol=1e-12),
            "NMSE mismatch",
        )
    return rmse, nmse


def _event(row: dict, record: dict, labels: dict, sd: dict) -> dict:
    event = row["trajectory_id"]
    if "failed" in record:
        return {
            "event": event,
            "status": "failed",
            "reason": record["failed"],
            "nmse": None,
            "fallback": False,
        }
    curves = {labels[k]: v for k, v in record["predicted"].items()}
    errors = {k: _errors(row["targets"][k], curves[k], sd[k]) for k in sd}
    by_target = {k: v[1] for k, v in errors.items()}
    mean = _mean(by_target.values())
    return {
        "event": event,
        "source": record.get("method", "revision"),
        "model": record["model"],
        "fallback": record["fallback"],
        "failure": record.get("failure"),
        "paths": record["review"]["paths"],
        "scientific_conclusion": record["review"]["scientific_conclusion"],
        "start_error": {k: v[0] - row["targets"][k][0] for k, v in curves.items()},
        "predicted": curves,
        "warnings": [],
        "status": "forecast" if mean is not None else "undefined_normalization",
        "per_target": by_target,
        "rmse": {k: v[0] for k, v in errors.items()},
        "nmse": mean,
    }


def _pairs(rows: list, events: list, sd: dict, contrasts: dict) -> list:
    """Rebuild matched designs independently. Count each schedule pair once."""
    cells = {
        (p["driver"], p["off"], p["on"], p["target"]): p for p in contrasts["pairs"]
    }
    check(len(cells) == len(contrasts["pairs"]), "Duplicate contrast")
    out = []
    for i, j in combinations(range(len(rows)), 2):
        a, b = rows[i], rows[j]
        if a["time"] != b["time"] or a["covariates"] != b["covariates"]:
            continue
        if any(
            a[role][k][0] != b[role][k][0]
            for role in ("targets", "inputs", "auxiliaries")
            for k in a[role]
        ):
            continue
        changed = [k for k, v in a["inputs"].items() if b["inputs"][k] != v]
        if len(changed) != 1:
            continue
        driver = changed[0]

        def key(index, d=driver):
            xs = rows[index]["inputs"][d]
            return max(abs(x - xs[0]) for x in xs), rows[index]["trajectory_id"]

        left, right = sorted([i, j], key=key)
        x, y = events[left], events[right]
        start = next(
            m for m, v in enumerate(a["inputs"][driver]) if v != b["inputs"][driver][m]
        )
        aux = sorted(
            k for k in a["auxiliaries"] if a["auxiliaries"][k] != b["auxiliaries"][k]
        )
        for k, scale in sd.items():
            p = cells.pop((driver, x["event"], y["event"], k))
            truth = np.subtract(rows[right]["targets"][k], rows[left]["targets"][k])[
                start:
            ]
            pred = np.subtract(y["predicted"][k], x["predicted"][k])[start:]
            peak = int(np.argmax(abs(truth)))
            signal = float(np.mean(truth**2) ** 0.5)
            err = float(np.mean((pred - truth) ** 2) ** 0.5)
            informative = signal > 1e-6 * scale
            adequate = (
                informative
                and err <= 0.5 * signal
                and abs(pred[peak] - truth[peak]) <= 0.2 * abs(truth[peak])
            )
            check(
                p["changed_auxiliaries"] == aux
                and p["start"] == start
                and p["peak_time"] == a["time"][start + peak]
                and p["observed"] == truth[peak]
                and p["predicted"] == pred[peak]
                and p["rmse"] == err
                and p["rms"] == signal
                and p["informative"] == informative
                and p["adequate"] == adequate,
                "Contrast mismatch",
            )
        out.append(
            {
                "driver": driver,
                "off": x["event"],
                "on": y["event"],
                "outputs": len(sd),
                "changed_auxiliaries": aux,
                "fallback": x["fallback"] or y["fallback"],
                "model_changed": x["model"] != y["model"],
            }
        )
    check(not cells, "Unexpected contrasts")
    return out


def _report(context: tuple, answers: list) -> dict:
    """Calculate the numerical fields before reading per-task score files."""
    item, sd, batch, predictions, _ = context
    rows = _restore(batch, answers)
    names = item["binding"]["names"]
    events = [
        _event(row, p, names, sd) for row, p in zip(rows, predictions, strict=True)
    ]
    metrics = _summary(events)
    by_target = {k: _mean(e.get("per_target", {}).get(k) for e in events) for k in sd}
    report = {k: item[k] for k in ("panel", "paths", "scientific_conclusion")} | {
        "scales": sd,
        "events": events,
        "summary": metrics,
        "per_target": by_target,
        "fallbacks": sum(e["fallback"] for e in events),
        "prediction_receipts": digest(predictions),
    }
    for e in events:
        e.pop("predicted", None)
    return report


def _verify(
    report: dict, context: tuple, answers: list, plan: str, expected: str, path: Path
) -> dict:
    """Re-bind cached scores to their external digest without storing curve copies."""
    item, sd, batch, predictions, starts = context
    names = item["binding"]["names"]
    events = report["events"]
    for e, issued in zip(events, predictions, strict=True):
        if "predicted" in issued:
            e["predicted"] = {names[k]: v for k, v in issued["predicted"].items()}
    receipt = _read(path, expected)
    check(receipt["plan"] == plan, "Wrong score plan")
    original = receipt["value"]
    # The recorded shape criteria are auxiliary descriptors, not numerical inputs.
    # Preserve those fields for the hash and verify the numerical fields separately.
    report["diagnostics"] = original["diagnostics"]
    report["diagnostics_unavailable"] = original["diagnostics_unavailable"]
    check(
        digest({"plan": plan, "value": report}) == expected,
        "Task score receipt mismatch",
    )
    pairs = []
    if report["diagnostics"] is not None:
        check(
            report["diagnostics"]["nmse"] == report["summary"]["mean"]
            and report["diagnostics"]["events"]
            == {e["event"]: e["per_target"] for e in events},
            "Inconsistent numerical summary",
        )
        pairs = _pairs(
            _restore(batch, answers), events, sd, report["diagnostics"]["contrasts"]
        )
    for e, measured in zip(events, starts, strict=True):
        e.pop("predicted", None)
        e["measured"] = sorted(measured)
    return {"score": expected, "report": report, "pairs": pairs}


def _aggregate(cases: dict) -> dict:
    reports = [cases[n]["report"] for n in sorted(cases)]
    results = [e for r in reports for e in r["events"]]
    groups = defaultdict(list)
    for r in reports:
        groups[r["panel"]].append(r["summary"]["mean"])
    panels = {k: _mean(v) for k, v in groups.items()}
    features = [r["diagnostics"] for r in reports if r["diagnostics"] is not None]
    return {
        "variants": len(reports),
        "panels": len(panels),
        "panel_means": panels,
        "panel_mean": _mean(panels.values()),
        "mean": _mean(r["summary"]["mean"] for r in reports),
        "event_summary": _summary(results),
        "sources": dict(Counter(e.get("source", "failed") for e in results)),
        "issued_paths": dict(Counter(e.get("paths", "failed") for e in results)),
        "paths": dict(Counter(r["paths"] for r in reports)),
        "specifications": dict(Counter(r["scientific_conclusion"] for r in reports)),
        "fallbacks": sum(e["fallback"] for e in results),
        "diagnostics_available": len(features),
        "diagnostics": observed.joint_counts(features)
        if len(features) == len(reports)
        else None,
    }


def _qualifications(cases: dict) -> dict:
    """Keep the count of distinct schedule pairs separate from output comparisons."""
    pairs = [p for c in cases.values() for p in c["pairs"]]
    starts = []
    for c in cases.values():
        for e in c["report"]["events"]:
            for k, v in e.get("start_error", {}).items():
                starts.append((k in e["measured"], abs(v)))
    return {
        "forecast_histories": len(starts),
        "measured": sum(flag for flag, _ in starts),
        "max_measured_gap": max((v for flag, v in starts if flag), default=None),
        "max_other_gap": max((v for flag, v in starts if not flag), default=None),
        "other_gaps_gt_1e-8": sum(not flag and v > 1e-8 for flag, v in starts),
        "pairs": len(pairs),
        "pair_outputs": sum(p["outputs"] for p in pairs),
        "pairs_with_changed_auxiliaries": sum(
            bool(p["changed_auxiliaries"]) for p in pairs
        ),
        "pairs_using_fallback": sum(p["fallback"] for p in pairs),
        "pairs_switching_model": sum(p["model_changed"] for p in pairs),
        "outputs_switching_model": sum(
            p["outputs"] for p in pairs if p["model_changed"]
        ),
    }


def _custodian(public: Path, training: Path, contexts: dict, answers: dict) -> dict:
    """Compare directly with the three authorized public files in each task."""
    commits = {}
    for name, (item, _, batch, _, _) in contexts.items():
        base = public / name
        check(not base.is_symlink(), "Linked source directory")
        for filename in ("train.json", "proposer_prompt.txt"):
            path = base / filename
            check(
                not path.is_symlink()
                and path.read_bytes() == (training / name / filename).read_bytes(),
                "Changed training source",
            )
        path = base / "val.json"
        check(not path.is_symlink(), "Linked validation file")
        raw = path.read_bytes()
        packet = json.loads(raw, object_pairs_hook=_unique)
        obj = packet["value"]
        encoded = json.dumps(
            obj, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        check(
            obj["name"] == "val"
            and packet["sha256"] == sha256(encoded.encode()).hexdigest(),
            "Invalid validation source",
        )
        expected = [
            {k: r[k] for k in ("trajectory_id", "time", "targets", "auxiliaries")}
            | {"inputs": r["external_inputs"], "covariates": r["fixed_covariates"]}
            for r in obj["rows"]
        ]
        tag = item["binding"]["public"]
        check(
            digest(expected) == digest(_restore(batch, answers[tag])),
            "Custodian mapping differs",
        )
        commits[tag] = sha256(raw).hexdigest()
    return commits


def audit(
    root: Path, training: Path, out: Path, pins: dict, public: Path | None = None
) -> dict:
    """Authenticate all five commitments and reproduce every numerical score."""
    check(
        pins.keys() == set(PINS)
        and all(
            len(h) == 64 and set(h) <= set("0123456789abcdef") for h in pins.values()
        ),
        "Require all external commitments",
    )
    check(
        not any(out.resolve().is_relative_to(p.resolve()) for p in (root, training)),
        "Keep audit files separate",
    )
    contexts = _preflight(root, training, pins)
    plan = digest(
        {
            "split": "val",
            "request": pins["requests"],
            **{k: pins[k] for k in ("method", "outcomes", "predictions")},
        }
    )
    expected = _read(root / "results/summary.json", pins["summary"])
    scores = expected.pop("scores")
    check(
        expected.pop("plan") == plan
        and expected.pop("split") == "val"
        and scores.keys() == contexts.keys(),
        "Wrong scoring plan or roster",
    )
    private = _read(root / "intake/private/outcomes.json", pins["outcomes"])
    tags = {c[0]["binding"]["public"] for c in contexts.values()}
    check(
        private.keys() == {"request", "answers"}
        and private["request"] == pins["requests"]
        and private["answers"].keys() == tags,
        "Wrong answer key",
    )
    sources = None
    if public is not None:
        check(
            not out.resolve().is_relative_to(public.resolve()), "Audit inside release"
        )
        sources = _custodian(public, training, contexts, private["answers"])
    code = {
        Path(p).name: sha256(Path(p).read_bytes()).hexdigest()
        for p in (__file__, train.__file__)
    }
    with _lock(out):
        pin = sealed_write(
            out / "plan.json",
            {"split": "val", "commitments": pins, "code": code, "custodian": sources},
        )[SEAL]
        cases = {}
        for name, context in contexts.items():
            tag = context[0]["binding"]["public"]
            check(
                len(tag) == 64 and set(tag) <= set("0123456789abcdef"),
                "Invalid packet tag",
            )
            args = (context, private["answers"][tag])
            report = locks.stage(out, tag, pin, lambda a=args: _report(*a))
            cases[name] = _verify(
                report,
                *args,
                plan,
                scores[name],
                root / "results" / tag / "scores.json",
            )
        summary = _aggregate(cases)
        check(digest(summary) == digest(expected), "Aggregate mismatch")
        return sealed_write(
            out / "summary.json",
            {
                "plan": pin,
                "verified_sources": len(sources) if sources is not None else None,
                "summary": summary,
                "qualifications": _qualifications(cases),
                "pair_flags": {
                    n: [p for p in c["pairs"] if p["fallback"] or p["model_changed"]]
                    for n, c in cases.items()
                },
                "tasks": {n: c[0]["binding"]["public"] for n, c in contexts.items()},
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "training", "out"):
        parser.add_argument("--" + k, required=True, type=Path)
    parser.add_argument(
        "--public",
        type=Path,
        help="Optional authorized validation release for exact row comparisons",
    )
    for k in PINS:
        parser.add_argument("--expect-" + k, required=True, dest=k)
    args = vars(parser.parse_args())
    result = audit(pins={k: args.pop(k) for k in PINS}, **args)
    summary = result["summary"]
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "variants",
                    "panels",
                    "mean",
                    "panel_mean",
                    "event_summary",
                    "fallbacks",
                )
            }
            | {"checks": result["qualifications"], SEAL: result[SEAL]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
