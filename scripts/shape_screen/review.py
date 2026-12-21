"""Build a local review of the sealed training experiments. No fitting or generation."""

from __future__ import annotations

import argparse
import csv
import io
from collections import Counter
from html import escape
from pathlib import Path
from statistics import fmean
from string import Template

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks


def summary(root, stage, file="summary"):
    """Read the study once and verify the experiment key."""
    directory = root / stage
    value = sealed_read(directory / f"{file}.json")
    plan = sealed_read(directory / "plan.json")
    if not plan["training_only"] or plan["artifact_sha256"] != value["plan"]:
        raise ValueError("Unmatched experiment")
    return value, plan["config"]


def records(root, family):
    original, _ = summary(family, "", "index")
    parents, _ = summary(root, "source", "parents")
    choices, sc = summary(root, "suite")
    trials, tc = summary(root, "locations")
    checks, ac = summary(root, "audit")
    responses, rc = summary(root, "response")
    timing, tm = summary(root, "timing")
    control, _ = summary(family, "controls")
    more, mc = summary(root, "extra", "index")
    if (
        sc["parents"] != parents["artifact_sha256"]
        or tc["screen"] != choices["artifact_sha256"]
        or mc["selection"] != choices["artifact_sha256"]
        or ac["checks"] != trials["artifact_sha256"]
        or rc["audit"] != checks["artifact_sha256"]
        or tm["parents"] != original["artifact_sha256"]
        or timing["replicated"] != control["artifact_sha256"]
        or ac["proposals"]
        or set(choices["tasks"]) != set(original["tasks"])
        or set(choices["tasks"]) != set(trials["tasks"])
    ):
        raise ValueError("Different parent, fitting or replay study")
    receipts = [
        r["artifact_sha256"]
        for r in [original, parents, choices, trials, checks, responses, timing, more]
    ]
    data = []
    for name, decision in choices["tasks"].items():
        old = original["tasks"][name]
        if (
            old["public"] != decision["public"]
            or more["tasks"][name]["public"] != old["public"]
        ):
            raise ValueError("Unmatched public data")
        details = trials["tasks"][name]
        nominations = decision["locations"]
        audit = checks["tasks"].get(name, {})
        scores = timing["cases"].get(old.get("label"))
        sites = details.get("sites", {})
        numerical = {
            site: min(
                [
                    v["parent"],
                    *[
                        v[k]["best"]["loss"]
                        for k in ("simple", "extra")
                        if v[k].get("best")
                    ],
                ]
            )
            for site, v in sites.items()
            if v.get("status") == "checked"
        }
        if len(sites) != len(numerical) or not sites:
            raise ValueError("Incomplete nonlinear study")
        best = min(numerical, key=numerical.get)

        def rank(keys, site, sites=sites):
            return min(sites[site][k].get("residual_score", float("inf")) for k in keys)

        hits = responses["tasks"].get(name, {}).get("cases", [])
        if len(hits) != sum(
            x["passed"]
            for pair in audit.get("sites", {}).values()
            for x in pair.values()
        ):
            raise ValueError("Missing response checks")
        data.append(
            {
                "variant": name,
                "events": decision["events"],
                "outputs": ", ".join(decision["outputs"]),
                "original_eligibility": old["status"],
                "action": decision["action"],
                "nomination": ", ".join(nominations),
                "locations": len(sites),
                "best_local": best,
                "first_hit": best in nominations if nominations else "",
                "simple_hit": min(sites, key=lambda s: rank(("simple",), s)) == best
                if nominations
                else "",
                "both_hit": min(sites, key=lambda s: rank(("simple", "extra"), s))
                == best
                if nominations
                else "",
                "check": audit.get("status", "no edit requested"),
                "passes": len(hits),
                "schedules": (
                    [scores["starter"]["nmse"]] + [v["nmse"] for v in scores["opening"]]
                )
                if scores
                else [],
                "response": hits,
            }
        )
    return data, receipts


def cell(value):
    return escape(str(value))


def literal(value):
    """Prevent names from turning into formulas in CSV readers."""
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def table(header, rows):
    head = "".join(f"<th>{cell(k)}</th>" for k in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell(v)}</td>" for v in row) + "</tr>" for row in rows
    )
    return (
        f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def label(item):
    return (
        item["variant"].removeprefix("phase_c_").removesuffix("_v1").replace("_", " ")
    )


def timing_rows(data):
    scores = [x["schedules"] for x in data if x["schedules"]]
    names = [
        "Starter only",
        "Expand immediately",
        "After one visit",
        "After two visits",
    ]
    for j, name in enumerate(names):
        d = [v[0] - v[j] for v in scores]
        better = sum(x > 1e-10 for x in d)
        worse = sum(x < -1e-10 for x in d)
        yield (
            name,
            f"{fmean(x[j] for x in scores):.8f}",
            better,
            len(d) - better - worse,
            worse,
        )


def contrast_rows(data):
    """Focus on obligatory comparisons that triggered a failed larger step."""
    for item in data:
        for outcome in item["response"]:
            changes = outcome["tests"]
            for i, pair in enumerate(changes[0]["pairs"]):
                if not pair["mandatory"] or pair["still_adequate"]:
                    continue
                for attempt in changes:
                    p = attempt["pairs"][i]
                    yield (
                        outcome["location"],
                        outcome["family"],
                        p["target"],
                        p["peak_time"],
                        f"{attempt['fraction']:.0%}",
                        f"{attempt['nmse']:.8f}",
                        f"{p['observed']:.3f}",
                        f"{p['parent']:.3f}",
                        f"{p['candidate']:.3f}",
                        "pass" if p["still_adequate"] else "fail",
                    )


def render(data, template):
    summary = list(timing_rows(data))
    bars = []
    for label_, _, wins, _, losses in summary[1:]:
        marks = "".join(
            f'<i class="{t}"></i>'
            for t, count in (
                ("win", wins),
                ("loss", losses),
                ("tie", int(summary[0][3]) - wins - losses),
            )
            for _ in range(count)
        )
        bars.append(f'<div class="bar"><span>{label_}</span><div>{marks}</div></div>')
    n = sum(bool(v["nomination"]) for v in data)
    p = sum(v["passes"] for v in data)
    introduced = Counter(v["original_eligibility"] for v in data)
    counts = Counter(v["action"] for v in data)
    labels = {
        "keep": "Keep",
        "starter": "Existing forms",
        "ask": "Ask for families",
        "refit": "Coefficients",
        "defer": "Unresolved",
    }
    impact = sum(z["tests"][-1]["worse"] > 0 for v in data for z in v["response"])
    matched = [r for r in data if r["schedules"]]
    expanded = [r for r in matched if r["action"] == "ask"]
    benefit = [r for r in matched if r["schedules"][1] < r["schedules"][0] - 1e-10]
    staged = sorted(
        {
            label(v)
            for v in data
            for z in v["response"]
            for p in z["tests"][0]["pairs"]
            if p["mandatory"] and not p["still_adequate"]
        }
    )
    return Template(template).substitute(
        variants=len(data),
        summary_cases=cell(", ".join(staged)),
        requested=len(expanded),
        captured=sum(r["action"] == "ask" for r in benefit),
        useful=len(benefit),
        checked=sum(v["check"] == "checked" for v in data),
        any_pass=sum(v["passes"] > 0 for v in data),
        events=sum(v["events"] for v in data),
        eligible=introduced["eligible"],
        sites=sum(v["locations"] for v in data),
        n=n,
        passes=p,
        impact=impact,
        ask=counts["ask"],
        starter=counts["starter"],
        keep=counts["keep"],
        first=sum(v["first_hit"] is True for v in data),
        simple=sum(v["simple_hit"] is True for v in data),
        both=sum(v["both_hit"] is True for v in data),
        bars="".join(bars),
        timing=table(("Expansion", "Mean NMSE", "Better", "Tied", "Worse"), summary),
        scores=table(
            ("Variant", "Starter", "Immediately", "After 1", "After 2"),
            [
                (label(v), *(f"{q:.8f}" for q in v["schedules"]))
                for v in data
                if v["schedules"]
            ],
        ),
        exclusions=table(
            ("Original scalar experiment", "Variants"), sorted(introduced.items())
        ),
        cases=table(
            (
                "Variant",
                "Events",
                "Action",
                "Chosen",
                "Lowest local error",
                "Review",
                "Edits passing",
            ),
            [
                (
                    label(v),
                    v["events"],
                    labels[v["action"]],
                    v["nomination"] or "—",
                    v["best_local"] if v["nomination"] else "—",
                    v["check"],
                    v["passes"] if v["check"] == "checked" else "—",
                )
                for v in data
            ],
        ),
        contrasts=table(
            (
                "Equation",
                "Menu",
                "Output",
                "Time",
                "Step",
                "NMSE",
                "Observed",
                "Parent",
                "Edited",
                "Contrast",
            ),
            list(contrast_rows(data)),
        ),
        effects=table(
            (
                "Variant",
                "Equation",
                "Menu",
                "Step",
                "Compared",
                "Better on ≥1 measure",
                "Worse on ≥1 measure",
            ),
            [
                (
                    label(v),
                    z["location"],
                    z["family"],
                    f"{e['fraction']:.0%}",
                    e["comparable"],
                    e["better"],
                    e["worse"],
                )
                for v in data
                for z in v["response"]
                for e in [z["tests"][-1]]
            ],
        ),
    )


def write(root, family):
    folder = root / "review"
    data, refs = records(root, family)
    template = Path(__file__).with_suffix(".html").read_text()
    with _lock(folder):
        key = locks.pin(
            folder,
            {"studies": refs},
            {
                "code": content_hash(Path(__file__).read_text()),
                "template": content_hash(template),
            },
        )
        buffer = io.StringIO()
        fields = [k for k in data[0] if k not in ("response", "schedules")]
        out = csv.writer(buffer)
        out.writerow([*fields, "starter_only", "immediate", "after_one", "after_two"])
        for r in data:
            out.writerow(
                [*[literal(r[k]) for k in fields], *(r["schedules"] or [""] * 4)]
            )
        files = {"REPORT.html": render(data, template), "SCORES.csv": buffer.getvalue()}
        for name, value in files.items():
            p = folder / name
            if p.exists() and p.read_bytes() != value.encode():
                raise ValueError("Changed report")
            if not p.exists():
                tmp = p.with_suffix(".partial")
                tmp.write_bytes(value.encode())
                tmp.replace(p)
        return sealed_write(
            folder / "summary.json",
            {"plan": key, "files": {k: content_hash(v) for k, v in files.items()}},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--family", type=Path, required=True)
    a = parser.parse_args()
    print(write(a.root, a.family)["artifact_sha256"])
