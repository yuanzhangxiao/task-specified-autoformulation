"""Reproduce the additional contrasts and publish the two studies together."""

from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import math
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import archive, comparison_figure, refinement, report, rivals, timing

REFINE = "845deabe010519aec4d8fe4bb009c04e9eb55f80ba20894ea8538ab4bdf2a119"
RIVALS = "244eb124538093302203d23ee19dfa0e7178ba1926129749fb42b0a84024f6d7"
DESIGN = "3605dba08a96d4a106608fbc80309c8bc15a76b53cff07fa843321029e39b938"
TIMING = "def6013d469b9298d87509604e410f20b5b0fc9832f337550824b7218539fcf6"
SCHEDULES = ("original", "replanned", "all_five")


def replay(source: Path, root: Path, verify: bool) -> None:
    """External release identities cover the prose and all displayed counts."""
    for label, expected, fn in (
        ("rivals", RIVALS, rivals.run),
        ("timing_design", DESIGN, timing.plan),
        (
            "timing_results",
            TIMING,
            lambda source, root, verify: timing.run(source, root, DESIGN, verify),
        ),
        ("repeat_count", REFINE, refinement.run),
    ):
        actual = fn(source, root, verify)
        if actual != expected:
            raise ValueError(f"Unverified release for {label}")
        print(f"Checked {label} {actual}", flush=True)


def load(root: Path) -> list[dict]:
    first = ids.read(root / "rivals/manifest.json", RIVALS)
    later = ids.read(root / "timing/manifest.json", TIMING)
    check = ids.read(root / "integer-check/manifest.json", REFINE)
    if later["plan"] != DESIGN or set(first["cases"]) != set(later["cases"]):
        raise ValueError("Different claimed comparisons")
    for folder, pin in check["checks"].items():
        ids.read(root / "integer-check" / folder / "outcome.json", pin)
    roster = ids.read(root / "planning-input/roster.json", report.release()["PILOTS"])
    if roster["design"] != report.release()["DESIGN"]:
        raise ValueError("Wrong pilot roster")
    rows = []
    for key, tag in first["cases"].items():
        a = ids.read(root / "rivals/cases" / key / "sensitivity.json", tag)
        b = ids.read(root / "timing/cases" / key / "outcome.json", later["cases"][key])
        if a["link"] != b["status"] or a.get("sensor") != b.get("sensor"):
            raise ValueError("Different comparison records")
        if a["link"] == "linked":
            primary = b["comparisons"]["original"]
            expected = a["checks"]["panel"]
            for k, v in expected["rivals"].items():
                if abs(primary["rms"][k] - v["rms"]) > 1e-10:
                    raise ValueError("Rival distances failed to reproduce")
            rows.append(
                {
                    "packet": key,
                    "sensor": a["sensor"],
                    "checks": a["checks"],
                    "timing": b["comparisons"],
                }
            )
    return rows


def number(x: float | None) -> str:
    return "—" if x is None else ("<0.00001" if x < 0.00001 else f"{x:.5f}")


def _label(x: str) -> str:
    return {
        "within_and_separated": "Distinct",
        "another_explanation_fits": "Shared",
        "insufficient_margin": "Shared",
        "misses_tolerance": "Miss",
        "withheld": "Open",
    }[x]


def _table(name: str, header: list[str], rows: list[list]) -> str:
    def fields(values, heading):
        pieces = []
        for j, v in enumerate(values):
            tag = "th" if heading or j == 0 else "td"
            pieces.append(f"<{tag}>{html.escape(str(v))}</{tag}>")
        return "<tr>" + "".join(pieces) + "</tr>"

    body = "".join(fields(values, False) for values in rows)
    return (
        f'<div class="scroll"><table><caption>{html.escape(name)}</caption>'
        f"<thead>{fields(header, True)}</thead><tbody>{body}</tbody></table></div>"
    )


def _timing_table(rows: list[dict]) -> str:
    out = []
    for item in rows:
        for name, label in zip(
            SCHEDULES, ("Original", "Replanned", "All five"), strict=True
        ):
            comp = item["timing"][name]
            times = ", ".join(f"{v:.0%}" for v in comp["fractions"])
            b = comp["integer"]
            lo, hi = b["first_possible"], b["first_sufficient"]
            count = str(lo) if lo == hi else f"{lo} to {hi}"
            out.append(
                [
                    item["sensor"],
                    label,
                    times,
                    number(comp["rms"]["proposed"]),
                    number(comp["rms"][comp["nearest"]]),
                    _label(comp["status"]),
                    count if lo is not None else "—",
                ]
            )
    return _table(
        "Same set of schedules, three choices of measurement times",
        [
            "Sensor",
            "Design",
            "Elapsed fractions",
            "State",
            "Nearest rival",
            "Outcome",
            "Repeats",
        ],
        out,
    )


def threshold_range(checks: dict) -> tuple[float, float]:
    """Open interval for a clean match on every panel, each calibrated separately.

    This is descriptive sensitivity, never a way to tune the registered rule.
    An empty intersection has a lower endpoint >= its upper endpoint.
    """
    if not checks:
        raise ValueError("No comparisons")
    lower, upper = 0.0, math.inf
    for comparison in checks.values():
        added = list(comparison["rivals"].values())
        if any(x["status"] != "evaluated" for x in added):
            raise ValueError("Rival error unavailable")
        rivals = [comparison["old_rival"], *(x["rms"] for x in added)]
        if any(not 0 <= x < math.inf for x in (comparison["target"], *rivals)):
            raise ValueError("Invalid RMS error")
        lower = max(lower, comparison["target"])
        upper = min(upper, *rivals)
    return lower, upper


def _sensitivity(rows: list[dict]) -> str:
    out = []
    for row in rows:
        checks = row["checks"]
        lo, hi = threshold_range(checks)
        tolerance = checks["grid"]["tolerance"]
        if not math.isclose(tolerance, checks["panel"]["tolerance"]):
            raise ValueError("Different tolerances between comparisons")
        margin = min(tolerance - lo, hi - tolerance)
        out.append(
            [
                row["sensor"],
                f"{lo:.5g}",
                f"{hi:.5g}",
                "Empty" if lo >= hi else "Yes" if margin > 0 else "No",
                f"{margin:+.5f}",
            ]
        )
    return _table(
        "Open tolerance interval for both clean comparisons, in pilot SDs",
        ["Sensor", "Above", "Below", "Includes 0.10?", "Margin at 0.10"],
        out,
    )


def _tables(data: dict, rows: list[dict]) -> dict:
    primary = {row["sensor"]: row for row in data["cases"] if row["status"] == "linked"}
    if len(rows) != len(primary) or {x["sensor"] for x in rows} != set(primary):
        raise ValueError("Mismatched presentation records")
    lookup = {k: i for i, k in enumerate(primary)}
    rows.sort(key=lambda r: lookup[r["sensor"]])
    tables = []
    transfer = []
    for k, name in (("panel", "Two times per event"), ("grid", "Full grid")):
        output = []
        for d in rows:
            sensor = d["sensor"]
            p = d["checks"][k]
            r = p["rivals"]
            output.append(
                [
                    sensor,
                    number(p["target"]),
                    number(p["old_rival"]),
                    number(r["quadratic"]["rms"]),
                    number(r["history"]["rms"]),
                    _label(p["status"]),
                ]
            )
            if k == "grid":
                old = primary[sensor]["panels"]["grid"]["refined"]
                transfer.append(
                    [
                        sensor,
                        number(old["transfer_rms"][0]),
                        number(r["quadratic"]["transfer"]),
                        number(r["history"]["transfer"]),
                    ]
                )
        tables.append(
            _table(
                name,
                [
                    "Sensor",
                    "State",
                    "Original rival",
                    "Quadratic",
                    "One lag",
                    "Outcome",
                ],
                output,
            )
        )
    second = _table(
        "Mapping from 12 pilot readings, applied to all 7,212 assessment points",
        ["Sensor", "State", "Quadratic", "One lag"],
        transfer,
    )
    return {
        "ERRORS": "".join(tables),
        "TRANSFER": second,
        "LOCATIONS": _timing_table(rows),
        "RANGE": _sensitivity(rows),
    }


def _cell(s: str) -> str:
    return "'" + s if s.lstrip().startswith(("=", "@", "+", "-")) else s


def review_table(data: dict, rows: list[dict]) -> str:
    """One row per comparison set. No mixing of grid and panel evidence."""
    target = io.StringIO()
    writer = csv.writer(target, lineterminator="\n")
    writer.writerow(
        [
            "system",
            "sensor",
            "comparison",
            "positions",
            "time_fractions",
            "state_rmse",
            "closest_original_rmse",
            "quadratic_rmse",
            "lag_rmse",
            "status",
            "primary_min_lower_if_evaluated",
            "primary_min_upper_if_evaluated",
        ]
    )
    names = {d["sensor"]: d["system"] for d in data["cases"] if "sensor" in d}
    for row in rows:
        key = [_cell(names[row["sensor"]]), _cell(row["sensor"])]
        for schedule in SCHEDULES:
            record = row["timing"][schedule]
            values = record["rms"]
            b = record["integer"]
            old = min(
                v
                for name, v in values.items()
                if name not in {"proposed", "quadratic", "history"}
            )
            writer.writerow(
                [
                    *key,
                    schedule,
                    record["positions"],
                    " ".join(map(str, record["fractions"])),
                    values["proposed"],
                    old,
                    values["quadratic"],
                    values["history"],
                    _label(record["status"]),
                    b["first_possible"],
                    b["first_sufficient"],
                ]
            )
        grid = row["checks"]["grid"]
        writer.writerow(
            [
                *key,
                "grid",
                grid["position_count"],
                "all",
                grid["target"],
                grid["old_rival"],
                grid["rivals"]["quadratic"]["rms"],
                grid["rivals"]["history"]["rms"],
                _label(grid["status"]),
                None,
                None,
            ]
        )
    return target.getvalue()


def build(source: Path, root: Path) -> dict:
    """Retain the original report, embedding a clearly separated addendum."""
    data = report.assemble(source, root)
    rows = load(root)
    body = (report.HERE / "comparison.html").read_text()
    for tag, table in _tables(data, rows).items():
        body = body.replace(f"<!--{tag}-->", table)
    figure = comparison_figure.render(rows)
    body = body.replace("<!--FIGURE-->", base64.b64encode(figure).decode("ascii"))
    data["pins"].update(
        rivals=RIVALS, timing_design=DESIGN, timing=TIMING, precision=REFINE
    )
    document = report.render(data)
    marker = '<section id="findings">'
    if document.count(marker) != 1:
        raise ValueError("Changed report template")
    html_report = document.replace(marker, body + "\n" + marker, 1)
    html_report = html_report.replace(
        '<a href="#findings">Findings</a>',
        '<a href="#competition">Summary</a><a href="#findings">Original study</a>',
        1,
    )
    html_report = html_report.replace(
        "01 &nbsp; / &nbsp; Nine development systems",
        "01 &nbsp; / &nbsp; Original rivals · Nine development systems",
        1,
    )
    html_report = html_report.replace(
        "03 &nbsp; / &nbsp; A hypothetical noisy instrument",
        "03 &nbsp; / &nbsp; Original rivals · A hypothetical noisy instrument",
        1,
    )
    return {
        "FULL_REPORT.html": html_report,
        "RIVALS.csv": review_table(data, rows),
        "RIVALS.png": figure,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    archive.disjoint(args.source, args.root)
    replay(args.source, args.root, args.verify)
    files = build(args.source, args.root)
    report.publish(args.root, files, args.verify)
    print({name: ids.sha(args.root / name) for name in files})


if __name__ == "__main__":
    main()
