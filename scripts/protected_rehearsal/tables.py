"""Machine-readable evidence for every decision, error and recorded response."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from scripts.coupled_revision import equations, features, results

from . import effects, policy, run, tally


def _entry(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)
    if isinstance(value, str) and value.lstrip().startswith(("=", "-", "+", "@")):
        # Portable spreadsheets must not execute user-supplied labels as formulas.
        return "'" + value
    return value


def write(path: Path, rows: list[dict]) -> None:
    columns = list(dict.fromkeys(k for row in rows for k in row)) or ["variant"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _entry(v) for k, v in row.items()})


def _names(case, key):
    """Resolve internal indices by the actual output mapping, never dictionary order."""
    labels = case["detail"]["equations"][key]["outputs"]
    names = []
    for i, label in enumerate(labels):
        (name,) = (n for n in case["targets"] if label.startswith(f"y{i + 1} ({n}) = "))
        names.append(name)
    if sorted(names) != sorted(case["targets"]):
        raise ValueError("Output map does not match public roles")
    return names


def traces(tag, case, key):
    """Same clock and definition in every stage. Include non-scored model formats."""
    r = case["reports"][key]
    marks = {(q["trajectory_id"], q["target"]): q for q in r.get("landmarks", [])}
    tests = {}
    if case["status"] == "assessed":
        names = _names(case, key)
        for rec in r["shapes"]:
            idx = case["events"][rec["row"]]["id"], names[rec["output"]]
            if idx in tests:
                raise ValueError("Duplicate shape tests")
            tests[idx] = rec["tests"]
    for e in case["events"]:
        for y, scale in case["scales"].items():
            idx = (e["id"], y)
            entry = {
                "variant": tag,
                "event": e["id"],
                "target": y,
                "arm": key,
                "nmse": r["events"][e["id"]][y],
                "scale": scale,
            }
            if case["status"] == "assessed":
                # The measurement function also checks the time labels and depths.
                entry.update(features._compare(e, y, tag, key, marks.pop(idx), scale))
                entry["tests"] = tests.pop(idx)
            yield entry
    if tests or marks:
        raise ValueError("Incomplete feature roster")


def feature_summary(records):
    def overview(arm):
        subset = [q for q in records if q["arm"] == arm and "tests" in q]
        peaks = [q for q in subset if q["interior_unique"]]
        turns = [q for q in subset if q["retained"]]
        return {
            "assessed": len(subset),
            "interior": len(peaks),
            "peak_time": fmean(q["abs_timing_fraction"] for q in peaks)
            if peaks
            else None,
            "peak_level": fmean(q["abs_peak_level_sd"] for q in peaks)
            if peaks
            else None,
            "end": fmean(q["abs_end_error_sd"] for q in subset) if subset else None,
            "retained": len(turns),
            "weak_fixed": sum(
                q["drop_at_observed_times"] < 0.5 * q["observed_drop"] for q in turns
            ),
            "weak_own": sum(
                q["drop_at_predicted_times"] < 0.5 * q["observed_drop"] for q in turns
            ),
        }

    return {arm: overview(arm) for arm in run.STAGES}


def responses(case, probes):
    if case["status"] != "assessed":
        if probes["pairs"]:
            raise ValueError("Unavailable model has measured effects")
        return []
    groups = [case["reports"][k]["contrasts"]["pairs"] for k in run.STAGES]
    fields = (
        "on",
        "off",
        "target",
        "driver",
        "observed",
        "rms",
        "start",
        "peak_time",
        "informative",
        "mandatory",
        "changed_auxiliaries",
    )
    roster = []
    for items, measure in zip(zip(*groups, strict=True), probes["pairs"], strict=True):
        point = {k: items[0][k] for k in fields}
        if any(any(p[k] != v for k, v in point.items()) for p in items):
            raise ValueError("Stage-specific intervention roster")
        if any(point[k] != measure[k] for k in point.keys() & measure.keys()):
            raise ValueError("Intervention sensitivity has different labels")
        roster.append(
            point
            | {
                "forecasts": {
                    s: {k: v for k, v in p.items() if k not in point}
                    for s, p in zip(run.STAGES, items, strict=True)
                },
                "effects": {s: measure[s] for s in effects.COMPARE},
            }
        )
    return roster


def _flat(tag, pairs):
    for i, pair in enumerate(pairs):
        common = {k: v for k, v in pair.items() if k not in {"forecasts", "effects"}}
        for k, p in pair["forecasts"].items():
            yield {
                "variant": tag,
                "pair": i,
                "stage": k,
                **common,
                **p,
                **pair["effects"].get(k, {}),
            }


def _fits(tag, case, logs, checks):
    ids = {k: v["choice"] for k, v in case["models"].items() if v}
    for row in case["slots"]:
        base = {"variant": tag, "slot": row["tag"]}
        logs.append(base | {k: v for k, v in row.items() if k not in {"audits", "tag"}})
        for rec in row["audits"]:
            issues = [*rec["violations"], *rec.get("added_checks", [])]
            checks.append(
                base
                | {
                    "accepted": not issues,
                    "chosen": [k for k, v in ids.items() if v == rec["id"]],
                    **rec,
                }
            )


def _events(tag, case):
    for e in case["events"]:
        uid = e["id"]
        scores = {
            s: fmean(case["reports"][s]["events"][uid].values()) for s in run.STAGES
        }
        yield {
            "variant": tag,
            "event": uid,
            "fallback": e["fallback"],
            "flags": e["flags"],
            **scores,
            **results.compare(scores["parent"], scores["final"]),
        }


def _model(stage, case):
    m = case["models"][stage]
    if m is None:
        return {"revision": None}
    eq = case["detail"]["equations"][stage]
    return {
        "revision": m["choice"],
        "dynamic_states": len(eq["states"]),
        "outputs": len(eq["outputs"]),
        "additions": policy.cost(m),
        "route": m["route"],
        "equation_edits": m["model"]["terms"],
        "coefficients": m["model"]["point"],
    }


def equations_text(tag, name, case):
    lines = ["", "=" * 78, f"{tag}   {name}", ""]
    if case["status"] != "assessed":
        return [
            *lines,
            str(case["reason"]),
            json.dumps(case["detail"]["original_equations"], indent=2),
        ]
    shown = {}
    for k in run.STAGES:
        choice = case["models"][k]["choice"]
        lines.extend(
            ["", f"{k.upper()}   {choice}    Training NMSE {tally.score(case, k):.10g}"]
        )
        if choice in shown:
            lines.append(f"Same as {shown[choice]}")
            continue
        shown[choice] = k
        eq = case["detail"]["equations"][k]
        for key, prefix in (("states", "q"), ("signals", "u")):
            lines.append(
                "    ".join(f"{prefix}{i + 1} = {v}" for i, v in enumerate(eq[key]))
            )
        if "input_binding" in eq:
            a = eq["input_binding"]
            lines.append(
                f"{a['coordinate']} = ({a['name']} - ({a['origin']})) / {a['divisor']}"
            )
        for key in ("edits", "dynamics", "outputs"):
            lines.extend(eq[key])
        lines.append("Initial conditions")
        for ev, init in zip(case["events"], eq["initial"], strict=True):
            lines.append(
                f"  {ev['id']}   ds/dt = {init['ds_dt']}   "
                f"q(0) = {init['state']}   u(0) = {init['supplied']}"
            )
    return lines


def build(out: Path, table: dict, changes: dict, summary: dict):
    """Write all raw scores alongside rounded displays. Keep every denominator."""
    if set(table) != set(changes) or table.keys() != summary["choices"].keys():
        raise ValueError("Different task rosters")
    data = {
        k: []
        for k in (
            "variants",
            "events",
            "features",
            "responses",
            "slots",
            "checks",
            "models",
        )
    }
    eqs = ["TRAINING REHEARSAL    /    SELECTED EQUATIONS", "", equations.KEY]
    all_pairs = {}
    problems = Counter()
    for i, (name, c) in enumerate(sorted(table.items())):
        tag = f"v{i:02d}"
        detail = summary["choices"][name]
        data["variants"].append(
            {
                "variant": tag,
                "name": name,
                **detail["variant_mean"],
                **{k: v for k, v in detail.items() if k != "variant_mean"},
            }
        )
        data["events"].extend(_events(tag, c))
        eqs.extend(equations_text(tag, name, c))
        for k in run.STAGES:
            data["features"].extend(traces(tag, c, k))
            data["models"].append({"variant": tag, "stage": k, **_model(k, c)})
        pairs = responses(c, changes[name])
        all_pairs[name] = pairs
        data["responses"].extend(_flat(tag, pairs))
        for pair in pairs:
            for a, stat in pair["effects"].items():
                if "unresolved" in stat:
                    problems[a] += 1
        _fits(tag, c, data["slots"], data["checks"])
    if (
        len(data["events"]) != summary["events"]
        or len(data["checks"]) != summary["attempts"]["audits"]
        or len(data["responses"])
        != len(run.STAGES) * summary["stages"]["final"]["pairs"]
    ):
        raise ValueError("Truncated numerical summary")
    summary["features"] = feature_summary(data["features"])
    summary["mixed_queries"] = sum(q["queries"] for q in changes.values())
    summary["unresolved_effects"] = dict(problems)
    out.mkdir(parents=True, exist_ok=True)
    for key, rows in data.items():
        write(out / (key + ".csv"), rows)
    (out / "EQUATIONS.txt").write_text("\n".join(eqs) + "\n", encoding="utf-8")
    return all_pairs, data["features"]
