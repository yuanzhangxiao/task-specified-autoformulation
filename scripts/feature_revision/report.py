"""Build an offline audit of curves, changes, costs and sensitivity to cutoffs."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision.report import safe_json
from scripts.protected_rehearsal import detached, tables
from scripts.shape_screen import assemble

from . import assessment as a
from . import extent, features, further, ledger, readable, recurrence, sensitivity

TEMPLATE = Path(__file__).with_name("viewer.html")


def _curve(where, fold, packet, key, count):
    base = where / "issued" / fold / packet
    return [
        sealed_read(base / (content_hash([key, i]) + ".json"))["value"]
        for i in range(count)
    ]


def _short(values):
    return [float(format(n, ".9g")) for n in values]


def _motions(item):
    return [[j, k, kind] for j, k, kind, fail in features._groups(item) if fail]


def _measurements(item):
    """Compact, full-precision checks for the plots, including absent predictions."""
    return {
        f"{r['row']}/{r['output']}": {
            k: [v["observed"], v["predicted"], v.get("tolerance"), v["ok"]]
            for k, v in r["tests"].items()
        }
        for r in item["shapes"]
    }


def _labels(value):
    """These are display labels only. Keep the exact input directory name too."""
    return value.removeprefix("phase_c_").removesuffix("_v1").replace("_", " ")


def _caution(stats):
    return [
        {"row": t["row"], "output": t["output"], "kind": k, **pat}
        for t in stats["shapes"]
        for k, pat in t["patterns"].items()
        if pat["any"] != pat["strongest"]
    ]


def _details(score, row, target, key):
    for entry in score["shapes"]:
        if (entry["row"], entry["output"]) == (row, target):
            return {k: entry["tests"][k] for k in features.KINDS[key]}
    raise ValueError("Missing test detail")


def _transitions(panel, variant, name, fold, arm, item):
    before = item["scores"][a.BEFORE]
    after = item["scores"][item["arms"][arm]]
    if before is after:
        return
    previous = sensitivity.distances(before)
    following = sensitivity.distances(after)
    for direction in ("gained", "lost"):
        alternative = after["paired"]["any_" + direction]
        for row, col, kind in after["paired"][direction]:
            old, new = (r[row, col, kind] for r in (previous, following))
            yield {
                "panel": panel,
                "variant": variant,
                "name": name,
                "fold": fold,
                "policy": arm,
                "direction": direction,
                "event": item["rows"][row],
                "target": item["targets"][col],
                "feature": kind,
                "same_change_with_any_matching_turn": [row, col, kind] in alternative,
                "same_change_at_90_and_110_percent": (
                    max(old, new) > 1.1 and min(old, new) <= 0.9
                ),
                "before": _details(before, row, col, kind),
                "after": _details(after, row, col, kind),
            }


def _by_feature(before, after):
    """A matched margin requires the same event to cross the complete band."""
    a = sensitivity.distances(before)
    b = sensitivity.distances(after)
    if a.keys() != b.keys():
        raise ValueError("Different event features")
    old, new = (features._passed(s)[0] for s in (before, after))
    added, lost = new - old, old - new
    totals = defaultdict(Counter)
    for key in a:
        k = key[2]
        totals[k].update(
            total=1,
            before=int(key in old),
            after=int(key in new),
            gains=int(key in added),
            losses=int(key in lost),
            stable_gains=int(a[key] > 1.1 and b[key] <= 0.9),
            stable_losses=int(b[key] > 1.1 and a[key] <= 0.9),
        )
    return totals


def _eligibility(source):
    """Use the pre-revision training report, even in the omitted-event view."""
    if not source:
        return "unavailable"
    groups = features.groups(source["report"])
    if not groups:
        return "no_miss"
    return "repeated" if groups[0]["misses"] >= 2 else "single"


def _entry(where, fold, stats, row, selected, source):
    ids = stats["rows"]
    cases = {}
    for key, answer in stats["scores"].items():
        batch = _curve(where, fold, stats["public"], key, len(ids))
        if answer["digest"] != content_hash(batch):
            raise ValueError("Forecast receipt differs")
        model = source if key == a.BEFORE else selected["choices"][key]
        item = {
            "misses": _motions(answer),
            "alternative": _caution(answer),
            "measurements": _measurements(answer),
            "curves": {
                t: [_short(q["predicted"][t]) for q in batch] for t in stats["targets"]
            },
            "events": answer["events"],
            "fallback": answer["fallback"],
            "change": answer["paired"],
        }
        if model:
            eq = model["equations"]
            item["equations"] = {
                k: v for k, v in eq.items() if k != "initial"
            } | readable.shorten(eq)
            item["parameters"] = len(model["rule"]["model"]["point"])
        cases[key] = item
    return {
        "arms": row["arms"],
        "eligibility": _eligibility(source),
        "data": cases,
        "ids": ids,
        "targets": stats["targets"],
        "scales": stats["scales"],
        "support": row["deletion"],
    }


def _metrics(scope, name, variant, fold, data, stats, eligibility):
    choices = data["arms"]
    for k, values in choices.items():
        numbers = values["counts"]
        yield {
            "panel": scope,
            "fold": fold,
            "variant": variant,
            "name": name,
            "data_group": data["group"],
            "eligibility": eligibility,
            "arm": k,
            "id": values["id"],
            "mode": values["mode"],
            **numbers,
            "improvement": choices[a.BEFORE]["counts"]["nmse"] - numbers["nmse"],
            "targets": stats["targets"],
            "event_ids": stats["rows"],
            "second_accepted": values["from_second"],
        }


def _overlap(items: list[dict]) -> dict:
    """Compare like features only where the repetition label changes across folds."""
    groups = defaultdict(lambda: defaultdict(Counter))
    for item in items:
        category = item["category"]
        if category not in ("none", "once", "repeated"):
            continue
        key = item["task"], item["output"], item["kind"]
        groups[key][category == "repeated"].update(total=1, missed=int(item["missed"]))
    both = [g for g in groups.values() if len(g) == 2]
    return {
        "eligible": len(groups),
        "matched": len(both),
        **{
            label: {k: sum(g[flag][k] for g in both) for k in ("total", "missed")}
            for flag, label in ((False, "other"), (True, "repeated"))
        },
    }


def _supplements(dest: Path, scope: str, table: dict) -> dict:
    """Include exploratory diagnostics only when bound to the displayed results."""
    extras = {}
    depth_path = dest / "results" / (scope + "-further.json")
    if depth_path.is_file():
        after = sealed_read(depth_path)
        before = table["summary"]["second"]["counts"]
        if (
            after["earlier"] != table["artifact_sha256"]
            or after["implementation"] != detached._digest(Path(further.__file__))
            or any(after["counts"][k] != before[k] for k in ("events", "identified"))
        ):
            raise ValueError("Different depth comparison")
        extras["continuation"] = {
            "cost": after["cost_increase"],
            "counts": after["counts"],
            "mean": after["variants"]["mean"],
            "changes": len(after["changes"]),
        }
    path = dest / "results" / "recurrence.json"
    if scope == "omitted" and path.is_file():
        survey = sealed_read(path)
        if (
            survey["evidence"] != table["evidence"]
            or survey["source"] != detached._digest(Path(recurrence.__file__))
            or len(survey["features"])
            != table["summary"]["incumbent"]["counts"]["identified"]
            or recurrence.summarize(survey["features"]) != survey["groups"]
        ):
            raise ValueError("Different recurrence assessment")
        extras["history"] = survey["groups"]
        extras["overlap"] = _overlap(survey["features"])
    return extras


def _phase(root, dest, scope, index, exports):
    where = dest / scope
    verified, cases = a.read(where)
    table = sealed_read(dest / "results" / (scope + ".json"))
    if (
        table["source"] != detached._digest(Path(ledger.__file__))
        or table["evidence"] != verified["artifact_sha256"]
    ):
        raise ValueError("Unverified score summary")
    origins = ledger.openings(dest, root, verified)
    tasks = defaultdict(dict)
    contributions = {}
    sens = defaultdict(lambda: defaultdict(Counter))
    classes = defaultdict(lambda: defaultdict(Counter))
    for (f, name), stats in cases.items():
        key = index[name]
        packet = table["tasks"][f][name]
        expanded, starter, _ = ledger.rows(dest, f, origins[f], name, stats)
        contributions[f, name] = extent.contribution(
            dest / f / "runs" / stats["public"], packet, expanded, stats
        )
        tasks[key][f] = _entry(where, f, stats, packet, expanded, starter)
        prior = stats["scores"][a.BEFORE]
        exports["policies"].extend(
            _metrics(scope, name, key, f, packet, stats, tasks[key][f]["eligibility"])
        )
        for k, ident in stats["arms"].items():
            after = stats["scores"][ident]
            for factor, counts in sensitivity.margins(prior, after).items():
                sens[k][factor].update(counts)
            for feature, counts in _by_feature(prior, after).items():
                classes[k][feature].update(counts)
            exports["changes"].extend(_transitions(scope, key, name, f, k, stats))
            for x, y in zip(
                prior["events"].items(), after["events"].items(), strict=True
            ):
                if x[0] != y[0] or x[1].keys() != y[1].keys():
                    raise ValueError("Different event errors")
                exports["events"].append(
                    {
                        "panel": scope,
                        "variant": key,
                        "fold": f,
                        "policy": k,
                        "event": x[0],
                        "before": fmean(x[1].values()),
                        "after": fmean(y[1].values()),
                        "improvement": fmean(x[1].values()) - fmean(y[1].values()),
                        "by_output": y[1],
                    }
                )
        if scope == "fitted":
            exports["equations"][key] = {
                "name": name,
                "selected": stats["arms"],
                "models": {
                    k: {q: v[q] for q in ("equations", "rule", "graph")}
                    for k, v in {a.BEFORE: starter, **expanded["choices"]}.items()
                    if v
                },
            }
    sensitivity_rows = []
    for arm, levels in sens.items():
        for f, tally in levels.items():
            sensitivity_rows.append({"scope": scope, "arm": arm, "scale": f, **tally})
    exports["thresholds"].extend(sensitivity_rows)
    for arm, fields in classes.items():
        check = table["summary"][arm]["counts"]
        for k, metric in (
            ("total", "identified"),
            ("gains", "gained"),
            ("losses", "lost"),
        ):
            if sum(t[k] for t in fields.values()) != check[metric]:
                raise ValueError("Inconsistent feature table")
        for feature, counts in fields.items():
            exports["features"].append(
                {"panel": scope, "arm": arm, "feature": feature, **counts}
            )
    increments = extent.summarize(contributions)
    exports["complexity"].extend(
        {"panel": scope, "allowance": k, **v} for k, v in increments.items()
    )
    return {
        "summary": table["summary"],
        "increments": increments,
        "eligibility": Counter(
            row["eligibility"] for task in tasks.values() for row in task.values()
        ),
        "cases": dict(tasks),
        "sensitivity": sens,
        "breakdown": classes,
        "digest": table["artifact_sha256"],
        **_supplements(dest, scope, table),
    }


def _bundle(output, names):
    """Use a fixed timestamp for every member so a rerun is byte reproducible."""
    if len(names) != len(set(names)) or any(Path(n).name != n for n in names):
        raise ValueError("Unsafe report archive layout")
    dst = output / "feature-revision-review.zip"
    with ZipFile(dst, "w") as z:
        for item in sorted(names):
            z.writestr(
                ZipInfo(item), (output / item).read_bytes(), compress_type=ZIP_DEFLATED
            )
    with ZipFile(dst) as z:
        if z.testzip() or z.namelist() != sorted(names):
            raise ValueError("Report archive error")


def build(root, public, dest, *, preliminary=False):
    """Render a strictly descriptive report after all requested decisions are sealed."""
    plan = sealed_read(dest / "full/manifest.json")
    names = sorted(plan["tasks"])
    index = {k: f"v{i:02d}" for i, k in enumerate(names)}
    output = dest / ("preview" if preliminary else "review")
    output.mkdir(parents=True, exist_ok=True)
    scopes = ("fitted",) if preliminary else ("fitted", "omitted")
    exports = {
        k: []
        for k in (
            "policies",
            "events",
            "changes",
            "thresholds",
            "features",
            "complexity",
        )
    }
    exports["equations"] = {}
    phases = {k: _phase(root, dest, k, index, exports) for k in scopes}
    original = sealed_read(root / "connected/manifest.json")
    packets = {}
    by_id = {}
    for name, key in index.items():
        tag = original["tasks"][name]["public"]
        by_id[tag] = key
        _, rows = assemble.read_public(public / name, tag)
        ids = sorted(r["trajectory_id"] for r in rows)
        if any(
            sorted(x for v in p["cases"][key].values() for x in v["ids"]) != ids
            for p in phases.values()
        ):
            raise ValueError("Expected each original event exactly once")
        packets[key] = {
            "title": _labels(name),
            "name": name,
            "rows": {
                r["trajectory_id"]: {
                    "t": _short(r["time"]),
                    "y": {k: _short(v) for k, v in r["targets"].items()},
                }
                for r in rows
            },
        }
    effort = sensitivity.opportunities(dest, list(by_id))
    exports["attempts"] = [
        {"variant": by_id[r["public"]], **r} for r in effort.pop("fits")
    ]
    exports["budget"] = effort["budgets"]
    exports["fit_counts"] = [
        {"phase": p, "mode": m, "outcome": o, "count": n}
        for (p, m, o), n in Counter(
            (v["phase"], v["mode"], v["credit"]) for v in exports["attempts"]
        ).items()
    ]
    payload = {
        "packets": packets,
        "phases": phases,
        "effort": effort,
        "order": ledger.ARMS,
        "tests": features.KINDS,
        "preview": preliminary,
    }
    text = TEMPLATE.read_text()
    if text.count("__REVIEW_DATA__") != 1:
        raise ValueError("Malformed report template")
    (output / "REPORT.html").write_text(
        text.replace("__REVIEW_DATA__", safe_json(payload))
    )
    entries = ["REPORT.html", "equations.json", "summary.json"]
    for k in (
        "policies",
        "events",
        "changes",
        "thresholds",
        "complexity",
        "features",
        "attempts",
        "budget",
        "fit_counts",
    ):
        tables.write(output / (k + ".csv"), exports[k])
        entries.append(k + ".csv")
    for file, data in (
        ("equations", exports["equations"]),
        (
            "summary",
            {
                "effort": effort,
                **{
                    k: {m: v for m, v in p.items() if m != "cases"}
                    for k, p in phases.items()
                },
            },
        ),
    ):
        (output / (file + ".json")).write_text(
            json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )
    _bundle(output, entries)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "public", "dest"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--preliminary", action="store_true")
    print(build(**vars(parser.parse_args())))
