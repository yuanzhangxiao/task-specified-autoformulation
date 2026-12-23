"""Recalculate the formal training review from the original rows and archived curves.

Run with --replay to also issue each archived final model once using schedules
rebuilt from public inputs. No fit, feature assessor or production scorer runs.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby, pairwise
from pathlib import Path
from statistics import fmean, median
from zipfile import ZipFile

import numpy as np

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.graph_release import locks

ARMS = ("parent", "final", "previous")
ROLES = ("targets", "inputs", "auxiliaries", "covariates")
CAPS = {"refit": 8, "expand": 6, "focused": 2, "route": 4}


def check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def digest(value: object) -> str:
    return sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def sealed(z: ZipFile, name: str) -> dict:
    obj = json.loads(z.read(name))
    check(
        obj.get("artifact_sha256")
        == digest({k: v for k, v in obj.items() if k != "artifact_sha256"}),
        f"Bad receipt {name}",
    )
    return obj


def members(z: ZipFile) -> None:
    """Check every archive member without extracting any paths."""
    lines = z.read("checksums.txt").decode().splitlines()
    sums = {k: h for h, k in (s.split("  ", 1) for s in lines)}
    check(
        len(sums) == len(lines) == len(z.namelist()) - 1
        and set(z.namelist()) == set(sums) | {"checksums.txt"},
        "Invalid member inventory",
    )
    for k, expected in sums.items():
        check(sha256(z.read(k)).hexdigest() == expected, f"Changed member {k}")


def read_rows(data: bytes) -> list[dict]:
    """Read only the wrapped training split, keeping the original sample order."""
    packet = json.loads(data)
    obj = packet["value"]
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    check(
        obj["name"] == "train" and sha256(raw.encode()).hexdigest() == packet["sha256"],
        "Invalid training packet",
    )
    rows = [
        {
            **{k: r[k] for k in ("time", "trajectory_id", "targets", "auxiliaries")},
            "inputs": r["external_inputs"],
            "covariates": r["fixed_covariates"],
        }
        for r in obj["rows"]
    ]
    check(
        rows and len({r["trajectory_id"] for r in rows}) == len(rows),
        "Empty or duplicate events",
    )
    for r in rows:
        t = r["time"]
        check(
            len(t) > 1
            and all(map(math.isfinite, t))
            and all(x < y for x, y in pairwise(t)),
            "Invalid time",
        )
        check(
            all(r[k].keys() == rows[0][k].keys() for k in ROLES) and r["targets"],
            "Inconsistent signals",
        )
    return rows


def panel(rows: list[dict]) -> str:
    """Drop spelling, preserving roles, event order and whole-column identity."""
    return digest(
        {
            "time": [r["time"] for r in rows],
            **{
                role: sorted(digest([r[role][k] for r in rows]) for k in rows[0][role])
                for role in ROLES
            },
        }
    )


def request(row: dict) -> dict:
    return {k: row[k] for k in ("time", "inputs", "auxiliaries", "covariates")} | {
        "initial": {k: v[0] for k, v in row["targets"].items()}
    }


def scales(rows: list[dict]) -> dict[str, float]:
    """Pool all measurements, including starts, with a population divisor."""
    result = {}
    for k in rows[0]["targets"]:
        values = [x for r in rows for x in r["targets"][k]]
        check(
            all(map(math.isfinite, values)) and max(values) > min(values),
            "Undefined training scale",
        )
        center = fmean(values)
        sd = math.sqrt(fmean((x - center) ** 2 for x in values))
        scale = float(np.std(values, dtype=np.float64))
        check(
            scale > 0
            and math.isfinite(scale)
            and math.isclose(sd, scale, rel_tol=1e-12),
            "Unstable training scale",
        )
        result[k] = scale
    return result


def loss(obs: list, pred: list, sd: float) -> float:
    """Use only post-initial samples. Independently check by summing raw squares."""
    check(len(pred) == len(obs) > 1 and all(map(math.isfinite, pred)), "Invalid curve")
    err = np.subtract(pred[1:], obs[1:], dtype=np.float64)
    nmse = float(np.mean(np.square(err / sd)))
    raw = fmean((p - y) ** 2 for p, y in zip(pred[1:], obs[1:], strict=True)) / (sd**2)
    check(
        math.isfinite(nmse) and math.isclose(raw, nmse, rel_tol=1e-12), "Unstable score"
    )
    return nmse


def budget(stages: dict) -> dict:
    """Stage totals can falsify a cap, but cannot certify every individual slot."""
    check(stages.keys() == CAPS.keys(), "Missing revision stage")
    total = Counter()
    for k, count in stages.items():
        check(
            count.keys()
            == {
                "slots",
                "attempts",
                "calls",
                "audits",
                "derivative_replays",
                "integrations",
            },
            "Incomplete work record",
        )
        n = count["attempts"]
        check(
            all(type(v) is int and v >= 0 for v in count.values())
            and n <= count["slots"] <= CAPS[k]
            and n <= count["calls"] <= 36 * n
            and count["audits"] <= 3 * n,
            f"Inconsistent work in {k}",
        )
        total.update(count)
    return dict(total)


def csv_rows(z: ZipFile, path: str):
    with z.open(path) as stream:
        yield from csv.DictReader(
            io.TextIOWrapper(stream, encoding="utf-8", newline="")
        )


def indexed(z: ZipFile, path: str, *fields: str) -> dict:
    table = {}
    for r in csv_rows(z, path):
        key = tuple(r[f] for f in fields)
        check(key not in table, f"Duplicate {path} row")
        table[key] = r
    return table


def curves(z: ZipFile) -> dict:
    """Index by event and public target without assuming sorted signal names."""
    table = defaultdict(dict)
    groups = groupby(
        csv_rows(z, "forecasts.csv"), lambda r: (r["variant"], r["event"], r["target"])
    )
    for (name, event, k), samples in groups:
        check((event, k) not in table[name], "Repeated curve")
        cols = {c: [] for c in (*ARMS, "time", "observed")}
        for i, r in enumerate(samples):
            check(r["scored"] == str(i > 0), "Wrong scoring mask")
            for c in cols:
                cols[c].append(float(r[c]))
        table[name][event, k] = cols
    return dict(table)


def average(records: list[dict]) -> dict[str, float]:
    return {k: fmean(r[k] for r in records) for k in ARMS}


def compare(rows: list[dict], ref: str) -> dict:
    diff = [r[ref] - r["final"] for r in rows]
    limits = [max(1e-4, 0.05 * min(r[ref], r["final"])) for r in rows]
    mean = fmean(r[ref] for r in rows)
    return {
        "reference": ref,
        "contender": "final",
        "numeric": dict(
            Counter("lower" if x > 0 else "higher" if x < 0 else "equal" for x in diff)
        ),
        "practical": dict(
            Counter(
                "lower" if x > t else "higher" if x < -t else "tie"
                for x, t in zip(diff, limits, strict=True)
            )
        ),
        "mean_reduction": fmean(diff),
        "median_reduction": median(diff),
        "mean_fraction": fmean(diff) / mean if mean else None,
        "min_reduction": min(diff),
        "max_reduction": max(diff),
    }


def crosscheck(actual: dict, expected: dict, label: str) -> float:
    """Return the largest absolute difference among recomputed quantities."""
    gaps = []
    for key, v in actual.items():
        w = expected[key]
        if isinstance(v, dict):
            gaps.append(crosscheck(v, w, label + "." + key))
        elif isinstance(v, float):
            check(
                math.isclose(v, float(w), abs_tol=1e-13, rel_tol=1e-12),
                f"{label}.{key} mismatch {v} vs {w}",
            )
            gaps.append(abs(v - float(w)))
        else:
            check(v == w, f"{label}.{key} differs")
    return max(gaps, default=0.0)


def load_model(models: ZipFile, entry: dict, tag: str, base_identity: dict | None):
    """Verify the committed forecast chain, including the ordered fallback models."""
    saved = sealed(models, tag + "/selection.json")
    base = tag + "/base/"
    item = sealed(models, base + "recommendation.json")
    plan = sealed(models, base + "plan.json")
    proof = sealed(models, base + "constraints.json")
    if base_identity is not None:
        check(plan["code"] == base_identity, "Changed base implementation")
    check(
        item["training_only"] is True
        and plan["training_only"] is True
        and item["public"] == plan["config"]["public"] == tag == entry["public"]
        and saved["artifact_sha256"] == entry["selection"]
        and item["artifact_sha256"] == saved["base"] == entry["original"]
        and item["plan"] == proof["plan"] == plan["artifact_sha256"]
        and digest(proof["value"]) == item["constraints"],
        "Changed model binding",
    )
    order = item["order"]
    check(
        entry["order"] == order
        and len(set(order)) == len(order)
        and order[-1] == "persistence",
        "Invalid fallback order",
    )
    roster = {k: sealed(models, base + "models/" + k + ".json") for k in order}
    check(
        item["models"] == {k: v["artifact_sha256"] for k, v in roster.items()},
        "Changed model",
    )
    return saved, item, roster, proof["value"]


def replay_model(
    choice: tuple, requests: list[dict], archived: list[dict], expected: str
) -> dict:
    """Only the immutable public request goes into the existing forecast routine."""
    from scripts.protected_rehearsal import predict

    check(
        choice[0]["implementation"] == predict.implementation(), "Changed replay code"
    )
    issued = [predict.one(*choice, x) for x in requests]
    check(digest(issued) == expected, "Unexpected forecast digest")
    for v, x, y in zip(issued, requests, archived, strict=True):
        check(
            v["design"] == digest(x) and v["predicted"] == y and v["fallback"] is False,
            "Unexpected forecast or fallback",
        )
    return {
        "events": len(issued),
        "fallbacks": sum(v["fallback"] for v in issued),
        "max_grid_gap": max(v.get("gap", 0.0) for v in issued),
        "digest": expected,
    }


def score_events(rows, sd, series, expected, measured, domains) -> dict:
    """Validate each timestamp and target, retaining scores at every level."""
    events, errors, starts = {}, [], []
    check(len(series) == len(rows) * len(sd), "Unexpected forecast count")
    for r in rows:
        eid = r["trajectory_id"]
        cells = {}
        for k, scale in sd.items():
            seq = series[eid, k]
            obs = r["targets"][k]
            check(
                seq["time"] == r["time"] and seq["observed"] == obs,
                "Curve grid or observation changed",
            )
            cells[k] = {a: loss(obs, seq[a], scale) for a in ARMS}
            y = seq["final"]
            domain = domains[k]
            check(
                domain == "unspecified"
                or (domain == "positive" and min(y) > 0)
                or (domain == "nonnegative" and min(y) >= 0),
                "Target domain violated",
            )
            gap = abs(y[0] - obs[0])
            if k in measured:
                check(
                    math.isclose(y[0], obs[0], abs_tol=1e-9, rel_tol=1e-10),
                    "Changed measured start",
                )
            starts.append(
                {"event": eid, "target": k, "measured": k in measured, "gap": gap}
            )
        mean = average(list(cells.values()))
        events[eid] = {"mean": mean, "targets": cells}
        for k, v in cells.items():
            errors.append(
                crosscheck(
                    v | {"training_sd": sd[k], "event_mean": mean["final"]},
                    expected[eid, k],
                    eid + "." + k,
                )
            )
    means = [e["mean"] for e in events.values()]
    return {
        "events": events,
        "identical_to_previous": all(
            v["previous"] == v["final"] for v in series.values()
        ),
        "mean": average(means),
        "worst_event": max(e["final"] for e in means),
        "targets": {k: average([e["targets"][k] for e in events.values()]) for k in sd},
        "training_sd": sd,
        "starts": starts,
        "max_csv_gap": max(errors),
        "samples": sum(len(r["time"]) for r in rows) * len(sd),
    }


def variant(
    z: ZipFile, models: ZipFile, case: dict, base_identity: dict | None
) -> dict:
    """Independently map the public channels, constraints, scales and event order."""
    text, data = case["packet"]
    task, number, entry = case["task"], case["number"], case["entry"]
    verified, equation = case["verified"], case["equation"]
    variant_csv, series = case["variant"], case["series"]
    rows = read_rows(data)
    tag = task["numerical_packet"]
    binding = sealed(z, f"bindings/{tag}.json")
    mapping = binding["names"]
    labels = {v: k for k, v in mapping.items()}
    check(
        number["source_sha256"] == sha256(text).hexdigest()
        and task["original"] == text.decode()
        and number["original_training"] == digest(rows)
        and mapping == number["public_names"]
        and binding["artifact_sha256"] == task["binding"]
        and binding["formal"] == task["formal"]
        and binding["public"] == number["public"] == tag == equation["public"]
        and binding["selection"]
        == entry["selection"]
        == equation["selection"]
        == variant_csv["selection_sha256"],
        "Inconsistent source",
    )
    check(
        mapping
        == {
            f"channel{i:06d}": c["name"]
            for i, c in enumerate(task["formal"]["channels"], 1)
        },
        "Changed declaration order",
    )
    numeric = [
        r | {role: {labels[k]: v for k, v in r[role].items()} for role in ROLES}
        for r in rows
    ]
    requests = list(map(request, numeric))
    check(
        number["training"] == digest(numeric)
        and json.loads(z.read(f"public-requests/{tag}.json"))
        == list(map(request, rows))
        and json.loads(z.read(f"requests/{tag}.json")) == requests,
        "Changed request",
    )
    choice = load_model(models, entry, tag, base_identity)
    saved, item, roster, _ = choice
    order = item["order"]
    base = roster[order[0]]
    sd = scales(rows)
    domains = {
        c["name"]: c["domain"]
        for c in task["formal"]["channels"]
        if c["role"] == "targets"
    }
    check(
        sd.keys() == domains.keys()
        and {labels[k]: v for k, v in domains.items()} == base["domains"]
        and {labels[k]: v for k, v in sd.items()} == saved["scales"],
        "Different domains or scales",
    )
    check(
        [r["trajectory_id"] for r in rows] == item["events"] == equation["events"]
        and len(rows)
        == entry["events"]
        == number["events"]
        == verified["events"]
        == int(variant_csv["events"])
        and len(sd) == int(variant_csv["targets"])
        and len(series) == number["curves"]
        and panel(rows) == variant_csv["panel"],
        "Different event panel",
    )
    scores = score_events(
        rows,
        sd,
        series,
        case["expected"],
        {mapping[k] for k in base["measured_starts"]},
        domains,
    )
    review = equation["review"]
    effort = budget(verified["effort"])
    check(
        review["effort"] == verified["effort"]
        and all(effort[k] == int(variant_csv[k]) for k in ("calls", "attempts")),
        "Inconsistent budget",
    )
    stages = {k: v["nmse"] for k, v in review["stages"].items()}
    check(
        review["stages"]["final"]["id"]
        == variant_csv["selected"]
        == saved["primary"]["choice"]
        and order[0] == equation["method"] == variant_csv["method"],
        "Choice differs",
    )
    crosscheck(
        scores["mean"] | {"worst_event": scores["worst_event"]}, variant_csv, "variant"
    )
    crosscheck({k: scores["mean"][k] for k in ("parent", "final")}, stages, "stages")
    crosscheck({"mean": scores["mean"]["final"]}, verified, "verified")
    issued = None
    if base_identity is not None:
        finals = [
            {labels[k]: series[r["trajectory_id"], k]["final"] for k in sd}
            for r in rows
        ]
        issued = replay_model(choice, requests, finals, verified["digest"])
    return scores | {
        "panel": panel(rows),
        "effort": review["effort"],
        "stages": stages,
        "replay": issued,
        "order": order,
        "domains": domains,
        "selection": entry["selection"],
    }


def aggregate(cases: list[dict]) -> dict:
    means = [c["mean"] for c in cases]
    events = [e["mean"] for c in cases for e in c["events"].values()]
    groups = defaultdict(list)
    for c in cases:
        groups[c["panel"]].append(c["mean"])
    grouped = [average(m) for m in groups.values()]
    refs = ("parent", "previous")
    totals = {}
    for arm in ARMS:
        x = [m[arm] for m in means]
        y = [m[arm] for m in events]
        totals[arm] = {
            "mean": fmean(x),
            "median": median(x),
            "worst": max(x),
            "models": len(x),
            "event_mean": fmean(y),
            "events": len(y),
            "worst_event": max(y),
        }
    by_stage = {k: Counter() for k in CAPS}
    for c in cases:
        for k, v in c["effort"].items():
            by_stage[k].update(v)
    starts = [v for c in cases for v in c["starts"]]
    return {
        "all": totals,
        "matched": {r: compare(means, r) for r in refs},
        "grouped": {
            "n": len(groups),
            "means": average(grouped),
            "paired": {"final_vs_" + r: compare(grouped, r) for r in refs},
        },
        "budget": {k: sum(v[k] for v in by_stage.values()) for k in by_stage["refit"]},
        "stages": {k: fmean(c["stages"][k] for c in cases) for k in cases[0]["stages"]},
        "event_pairs": {r: compare(events, r) for r in refs},
        "by_stage": by_stage,
        "identical_to_previous": sum(c["identical_to_previous"] for c in cases),
        "domains": dict(Counter(v for c in cases for v in c["domains"].values())),
        "distinct_panel_events": sum(
            {c["panel"]: len(c["events"]) for c in cases}.values()
        ),
        "curves": len(starts),
        "samples": sum(c["samples"] for c in cases),
        "measured": sum(v["measured"] for v in starts),
        "start_gaps_gt_1e-8": sum(v["gap"] > 1e-8 for v in starts),
        "max_start_gap": max(v["gap"] for v in starts),
        "max_csv_gap": max(c["max_csv_gap"] for c in cases),
        "replay": None
        if cases[0]["replay"] is None
        else {
            "events": sum(c["replay"]["events"] for c in cases),
            "fallbacks": sum(c["replay"]["fallbacks"] for c in cases),
            "max_grid_gap": max(c["replay"]["max_grid_gap"] for c in cases),
        },
    }


def inputs(public: Path) -> dict:
    """No path from inside an archive is used to open files on disk."""
    packets = {}
    for folder in sorted(public.iterdir()):
        check(
            folder.is_dir() and not folder.is_symlink(),
            "Expected public training directories",
        )
        paths = [folder / "proposer_prompt.txt", folder / "train.json"]
        check(
            all(p.is_file() and not p.is_symlink() for p in paths),
            "Invalid packet paths",
        )
        packets[folder.name] = tuple(p.read_bytes() for p in paths)
    return packets


def audit(review: Path, public: Path, dest: Path, replay: bool = False) -> dict:
    """Inputs are read-only. Each cached check is bound to all sources and this code."""
    check(
        not dest.resolve().is_relative_to(public.resolve()),
        "Keep audit separate from inputs",
    )
    packets = inputs(public)
    archive = review.read_bytes()
    cfg = {
        "archive": sha256(archive).hexdigest(),
        "replay": replay,
        "packets": {k: [sha256(b).hexdigest() for b in v] for k, v in packets.items()},
    }
    code = {"audit": sha256(Path(__file__).read_bytes()).hexdigest()}
    if replay:
        from scripts.phase_c_run import decision
        from scripts.protected_rehearsal import predict

        code["predict"] = predict.implementation()
        code["base"] = decision.identity()
    with _lock(dest), ZipFile(io.BytesIO(archive)) as z:
        members(z)
        s = sealed(z, "summary.json")
        verified = sealed(z, "provenance/verified.json")
        num = sealed(z, "provenance/numbered.json")
        plan = sealed(z, "provenance/selection.json")
        assessment = sealed(z, "provenance/assessment.json")
        check(
            num["training_only"]
            and num["artifact_sha256"] == s["review"]
            and plan["artifact_sha256"] == verified["plan"]
            and plan["training_only"]
            and s["plan"] == assessment["artifact_sha256"]
            and assessment["config"]["source"] == s["review"]
            and assessment["config"]["submitted"] == verified["artifact_sha256"],
            "Unlinked provenance",
        )
        if replay:
            check(
                plan["source"] == _source_identity() and plan["runtime"] == _runtime(),
                "Changed numerical environment",
            )
        body = z.read("MODELS.zip")
        check(
            sha256(body).hexdigest() == verified["archive"] == s["archive"],
            "Changed model archive",
        )
        tasks = json.loads(z.read("tasks.json"))
        eq = json.loads(z.read("equations.json"))
        variants = {k[0]: r for k, r in indexed(z, "variants.csv", "variant").items()}
        cells = indexed(z, "events.csv", "variant", "event", "target")
        series = curves(z)
        check(
            cells.keys()
            == {(n, e, k) for n, items in series.items() for e, k in items},
            "Different curve inventory",
        )
        pin = locks.pin(dest, cfg, code)
        cases = {}
        with ZipFile(io.BytesIO(body)) as models:
            manifest = sealed(models, "manifest.json")
            check(
                len(set(models.namelist())) == len(models.namelist())
                and manifest["artifact_sha256"] == verified["manifest"]
                and manifest["plan"] == verified["plan"],
                "Model manifest mismatch",
            )
            tables = {
                "packet": packets,
                "task": tasks,
                "equation": eq,
                "variant": variants,
                "series": series,
                "entry": manifest["tasks"],
                "number": num["tasks"],
                "verified": verified["tasks"],
            }
            check(
                packets and all(t.keys() == s["cases"].keys() for t in tables.values()),
                "Changed roster",
            )
            check(
                len({v["numerical_packet"] for v in tasks.values()}) == len(tasks),
                "Repeated packet",
            )
            for i, n in enumerate(packets):
                case = {k: v[n] for k, v in tables.items()}
                case["expected"] = {(e, k): cells[n, e, k] for e, k in series[n]}
                tag = tasks[n]["numerical_packet"]
                check(
                    len(tag) == 64 and all(c in "0123456789abcdef" for c in tag),
                    "Bad packet identifier",
                )
                cases[n] = locks.stage(
                    dest,
                    tag,
                    pin,
                    lambda c=case: variant(z, models, c, code.get("base")),
                )
                print(f"Verified {i + 1}/{len(packets)} {tag[:12]}", flush=True)
        result = aggregate(list(cases.values()))
        checks = ("all", "matched", "grouped", "budget", "stages")
        result["max_summary_gap"] = crosscheck(
            {k: result[k] for k in checks}, s, "summary"
        )
        crosscheck(
            {k: result["all"]["final"][k] for k in ("events", "models", "mean")},
            verified,
            "verified",
        )
        crosscheck(
            {"curves": len(cells), "events": result["all"]["final"]["events"]},
            num,
            "numbered",
        )
        return sealed_write(
            dest / "summary.json",
            {
                "plan": pin,
                "cases": {n: tasks[n]["numerical_packet"] for n in cases},
                **result,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("review", "public", "dest"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    result = audit(**vars(parser.parse_args()))
    print(
        json.dumps(
            {k: result[k] for k in ("all", "budget", "replay", "artifact_sha256")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
