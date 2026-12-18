"""Display the training-only decisions, missing comparisons and omission bounds."""

from __future__ import annotations

import argparse
from collections import Counter
from html import escape
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_revision_rehearsal import STYLE, number, table

LABELS = {
    "model_data_incompatible": "Excluded by evidence",
    "numerically_unresolved": "Numerical recovery",
    "insufficient_data": "Missing comparison",
    "feature_warning": "Feature review",
    "selected": "Selected",
}


def _label(status: str) -> str:
    return LABELS.get(status, status.replace("_", " ").capitalize())


def _cases(cases: dict) -> str:
    columns = sorted({_label(v["disposition"]["status"]) for v in cases.values()})
    groups = {}
    for name, c in cases.items():
        groups.setdefault(c["release"], []).append((name, c))
    rows = []
    for names in groups.values():
        counts = Counter(_label(v["disposition"]["status"]) for _, v in names)
        full = [v for _, v in names if not v["omitted"]]
        if len(full) > 1:
            raise ValueError("Expected one full training decision per release")
        status = _label(full[0]["disposition"]["status"]) if full else "—"
        title = Path(full[0]["release"]).name if full else names[0][1]["release"]
        # Prefer short exercise labels in the recorded folder names.
        for name, c in names:
            if name.endswith("/full") or "/fold-" in name:
                title = Path(name).parent.name
                break
            if not c["omitted"] and name != ".":
                title = Path(name).name
        rows.append([title, len(names), *(counts[k] for k in columns), status])
    return table(["Task", "Decisions", *columns, "All training events"], rows)


def _bounds(cases: dict) -> str:
    bars, details = [], []
    for name, c in cases.items():
        for u, report in c.get("controls", {}).items():
            floor = report["training_nmse_lower_bound"]
            limit = report["mean_limit"]
            title = escape(f"{name.removesuffix('/full')} · {u}")
            if floor is None:
                bars.append(f"<p>{title} · No bound under this initialization.</p>")
                continue
            excluded = report["mean_excluded"]
            outcome = "Excluded" if excluded else "Open"
            width = min(floor / limit, 6) * 100 / 6
            style = "excluded" if excluded else "open"
            bars.append(
                f"<div class='line'><span>{title}</span><span class='track'>"
                f"<i class='{style}' style='width:{width:.4f}%'></i></span>"
                f"<span>{number(floor)} · {outcome}</span></div>"
            )
            for w in report["witnesses"]:
                observed = w["observed"]
                a, b = min(observed, key=observed.get), max(observed, key=observed.get)
                details.append(
                    [
                        name,
                        u,
                        w["target"],
                        number(w["time"]),
                        f"{a} · {number(observed[a])}",
                        f"{b} · {number(observed[b])}",
                        number(w["minimum_max_error"]),
                    ]
                )
    if not bars:
        return ""
    heading = (
        "<h3>Would the task still be possible if an input had no effect?</h3>"
        "<p>Each row removes one input from every target. Other supplied signals "
        "remain available. The dashed line marks the mean training loss limit "
        "for each row. Bars stop at six times that limit. An open result leaves "
        "the question undecided. These checks never enter the selection counts.</p>"
    )
    proof = (
        "<p>When all retained histories and initial observations coincide, a "
        "shared deterministic model must give the same prediction. At least one "
        "absolute error must reach half the observed range. The mean bound above "
        "uses all comparable times, including the contributions of smaller gaps.</p>"
    )
    return (
        heading
        + "".join(bars)
        + "<h3>Largest forced error for each affected target</h3>"
        + proof
        + table(
            [
                "Run",
                "Omitted input",
                "Target",
                "Time",
                "Low",
                "High",
                "Minimum worst error",
            ],
            details,
        )
    )


def _detail(name: str, item: dict) -> str:
    route = item["disposition"]
    status = _label(route["status"])
    title = escape(f"{name} · {status} · {item['event_count']} training events")
    body = [
        f"<details><summary>{title}</summary>",
        f"<p>{escape(_label(route['action']))}. Search calls in the saved run "
        f"{item['search_calls']:,}.</p>",
    ]
    for request in route.get("requests", []):
        body.append(
            f"<p><b>{escape(request['driver'])}</b> · {escape(request['request'])}</p>"
        )
    for driver, evidence in ((item.get("schedule") or {}).get("inputs") or {}).items():
        for pair in evidence.get("schedule_pairs", []):
            changed = ", ".join(pair.get("changed_auxiliaries", [])) or "none"
            comparison = (
                f"{driver} · {pair['on']} versus {pair['off']}. "
                f"Other supplied signals that changed include {changed}."
                if changed != "none"
                else f"{driver} · {pair['on']} versus {pair['off']} with "
                "unchanged auxiliary histories."
            )
            body.append(f"<p>{escape(comparison)}</p>")
    rows = []
    for ident, r in route["candidates"].items():
        rows.append(
            [
                ident,
                _label(r["status"]),
                number(r["training_nmse"]),
                number(r["mean_lower_bound"]),
                "yes" if r["local_exclusion"] else "—",
                r["retry"] or "—",
                ", ".join(r["reasons"]) or "—",
            ]
        )
    if rows:
        body.append(
            table(
                [
                    "ID",
                    "Assessment",
                    "Training NMSE",
                    "Lower bound",
                    "Local conflict",
                    "Retry",
                    "Evidence",
                ],
                rows,
            )
        )
    for key, record in route["candidates"].items():
        for target, obs in record["witnesses"].items():
            for w in obs:
                readings = ", ".join(
                    f"{n} = {number(v)}" for n, v in w["observed"].items()
                )
                relation = " + ".join(
                    f"({weight}) · {event}" for event, weight in w["weights"].items()
                )
                msg = (
                    f"{key} · {target} at {number(w['time'])} · {readings}. "
                    f"The model requires {relation} = 0. "
                    f"At least one absolute error ≥ {number(w['minimum_max_error'])}."
                )
                body.append(f"<p>{escape(msg)}</p>")
    return "".join(body) + "</details>"


def render(sources: list[Path], out: Path) -> None:
    """Render sealed audits. Never open evaluation samples or forecast files."""
    page = [
        "<!doctype html><html lang=en><meta charset=utf-8>"
        "<meta name=viewport content='width=device-width,initial-scale=1'>"
        "<title>Decisions before forecasting</title><style>"
        + STYLE
        + """
          h1{font-size:clamp(2rem,5vw,3.3rem);letter-spacing:-.035em}
          h3{margin-top:1.8em}.line{display:grid;align-items:center;
          grid-template-columns:32% 48% 20%;font-size:.87rem;overflow-wrap:anywhere}
          .track{background:#e9ecea;position:relative;margin:.45em 1.5em .45em 0}
          .track:after{position:absolute;left:16.667%;border-left:2px dashed #162338;
          top:-4px;bottom:-4px;content:''}.line i{height:14px;display:block}
          .excluded{background:#aa4c36}.open{background:#517497}
          .note{border-left:3px solid #14705c;padding:0 1em;margin:1.5em 0}
          </style><body><header>PHASE C &nbsp; / &nbsp; TRAINING ONLY</header>
          <h1>When should we stop fitting?</h1>
          <section class=note><b>Change the equations</b> if a mathematical lower
          bound rules out the required accuracy for every parameter vector.<br>
          <b>Keep the equations for numerical recovery</b> if fit reliability
          remains unresolved.<br><b>Request a comparison</b> if the required input
          never varies or lacks a matched control.</section>
          <p>A decision covers all events in one training set. The full fit and
          the subsets overlap. Compare each run separately. Feature review
          keeps the strict abstention in place. A local conflict can coexist
          with a small mean loss.</p>"""
    ]
    seen = set()
    for folder in sources:
        data = sealed_read(folder / "summary.json")
        plan = sealed_read(folder / "plan.json")
        if data["plan"] != plan["artifact_sha256"] or not plan["training_only"]:
            raise ValueError("Invalid training report")
        cases = data["cases"]
        blocked = data["counts"]["search_calls_on_blocked_schedules"]
        page.extend(
            [
                f"<h2>{escape(folder.name.replace('-', ' ').title())}</h2>",
                f"<p>{len(cases)} decisions. The archived runs used "
                f"{blocked:,} search calls on incomplete schedules.</p>",
                _cases(cases),
                "<h3>Inspect each decision</h3>",
            ]
        )
        page.extend(_detail(k, v) for k, v in cases.items())
        fresh = {
            k: v
            for k, v in cases.items()
            if v.get("controls") and v["release"] not in seen
        }
        if fresh:
            page.append(_bounds(fresh))
            seen.update(v["release"] for v in fresh.values())
    out.write_text("".join(page) + "</body></html>", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args()
    render(args.sources, args.out)
