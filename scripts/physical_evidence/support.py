"""Publish the combined interpretation with the prior studies preserved."""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import (
    archive,
    nested_study,
    reconstruction_study,
    report,
    review,
    support_figure,
)

EARLIER = "90ac6edd330cc9d6cd8f2d53881a789ce98b9b88ee5ed6e05014e5f74099719e"
RATES = "4dff75419108cb1ff72e6e77db1e12afc430b72316ddfc7bf3ff88ddf5847658"
NESTED = "ed27dc65264f39b2664fa700f44ad94d6015396233a377727e12f32a2ae9e1b7"
LEVELS = ("Tracks", "Linear", "Products or lag", "Rates")
OK = support_figure.PASS


def _summary(root: Path, original: dict) -> tuple[list, list, list]:
    nested, rates = root / "nested", root / "reconstruction"
    claims = ids.read(nested / "manifest.json", NESTED)
    recovery = ids.read(rates / "manifest.json", RATES)
    ids.read(nested / "plan.json", claims["plan"])
    designs = ids.read(rates / "plan.json", recovery["plan"])
    primary = report.release()
    pre = ids.read(root / "replay/design.json", primary["DESIGN"])
    if (
        recovery["plan"] != nested_study.RATE_PLAN
        or recovery["table"] != ids.sha(root / "RECONSTRUCTION.csv")
        or set(recovery["cases"]) != set(claims["cases"])
        or set(claims["cases"]) != set(pre["cases"])
    ):
        raise ValueError("Incorrect roster")
    cases = {r["system"]: r for r in original["cases"]}
    linked = []
    changed = []
    for k, tag in claims["cases"].items():
        item = ids.read(nested / "cases" / k / "outcome.json", tag)
        computed = ids.read(rates / "cases" / k / "outcome.json", recovery["cases"][k])
        data = cases[item["system"]]
        if (
            item["main"] != computed["main"]
            or item["status"] != data["status"]
            or item["plan"] != claims["plan"]
            or computed["plan"] != recovery["plan"]
        ):
            raise ValueError("Different decisions")
        if item["status"] != "linked":
            continue
        if item["sensor"] != computed["sensor"] or data["sensor"] != item["sensor"]:
            raise ValueError("Different measurement")
        item["original_count"] = data["costs"]["min"]
        linked.append(item)
        g = item["clean"]["grid"]
        if g[-2]["status"] == OK and g[-1]["status"] != OK:
            changed.append((k, item, computed, data))
    # Presentation for this exact archive. No case is selected by name
    # in the algorithm. Check that the prose example matches the records.
    if len(changed) != 1 or changed[0][1]["sensor"] != "inversion":
        raise ValueError("Example no longer describes the contrast")
    key, item, computed, data = changed[0]
    d = ids.read(root / "replay/cases" / key / "design.json", pre["cases"][key])
    spec = ids.read(rates / "cases" / key / "plan.json", designs["cases"][key])
    menu, feature_ids = reconstruction_study._features(d)
    if feature_ids != spec["features"]:
        raise ValueError("Stale histories")
    _, j, method = item["clean"]["grid"][-1]["nearest_rival"].split("_")
    channel = spec["columns"][int(j)]
    med = []
    for name in ("panel", "grid"):
        selected = {
            v["lag"]: v
            for v in computed["checks"][name]
            if v["method"] == method and v["source"] == channel
        }
        if name == "grid":
            record = selected[1]
            a, b = record["map"]
            curves = support_figure.curves(
                data, d, a + b * menu[int(j), method, 1], record["sensor"]
            )
        med.append(selected)
    if set(med[0]) != set(med[1]):
        raise ValueError("Different windows")
    return sorted(linked, key=lambda row: row["system"]), curves, med


def _percent(x: float) -> str:
    if x == 1:
        return "100%"
    if x == 0:
        return "0%"
    if x > 0.9999:
        return ">99.99%"
    return "<0.01%" if x < 0.0001 else f"{x * 100:.2f}%"


def _band(receipt: dict) -> str:
    if receipt["status"] == "withheld":
        return "Open"
    a, b = (_percent(receipt[k]) for k in ("posterior_lower", "nominal_upper"))
    return a if a == b else f"{a} to {b}"


def _tables(linked, med) -> dict:
    counts, trial, draws = [], [], []
    for row in linked:
        x = row["sensor"]
        bound = row["tracking"]
        r = bound["first_possible"]
        if r != bound["first_sufficient"] or (not r and bound["margin"] > 0):
            raise ValueError("No resolved budget")
        cost = row["positions"] * r + row["pilot_size"] if r else "—"
        full = row["original_count"]
        stronger = row["positions"] * full + row["pilot_size"] if full else "—"
        counts.append([x, r or "Miss", cost, full or "Miss", stronger])
        sim = row["simulation"]
        trial.append(
            [
                x,
                row["repeats"],
                *[_percent(v["pass"] / sim["n"]) for v in sim["survival"]],
            ]
        )
        first = [_band(cell) for cell in sim["first"]]
        draws.append([x, *first, *(["—"] * (len(LEVELS) - len(first)))])
    rates = []
    for lag in sorted(med[0]):
        panel, grid = med[0][lag], med[1][lag]
        rates.append(
            [
                lag,
                *[
                    review.number(v)
                    for v in (
                        panel["sensor"],
                        grid["sensor"],
                        panel["pilot_transfer"],
                        grid["pilot_transfer"],
                    )
                ],
            ]
        )
    return {
        "COSTS": review._table(
            "Minimum for two questions at the recorded means",
            [
                "Sensor",
                "Tracking repeats",
                "Tracking total",
                "Original repeats",
                "Original total",
            ],
            counts,
        ),
        "PASS_COUNTS": review._table(
            "Reaching each claim in repeated experiments",
            ["Sensor", "Repeats", *LEVELS],
            trial,
        ),
        "POSTERIOR": review._table(
            "First draw at that budget, same readings for all levels",
            ["Sensor", *LEVELS],
            draws,
        ),
        "RATES": review._table(
            "Reconstructing inversion from photon growth · error in pilot SDs",
            ["Steps back", "Panel", "Grid", "Pilot to panel", "Pilot to grid"],
            rates,
        ),
    }


def _export(rows: list[dict]) -> str:
    x = io.StringIO()
    w = csv.writer(x, lineterminator="\n")
    w.writerow(
        [
            "system",
            "sensor",
            "required_exclusions_through",
            "panel",
            "grid",
            "repeats",
            "successes",
            "trials",
            "frequency",
            "lower",
            "upper",
            "first_draw_status",
            "first_lower",
            "first_upper",
            "first_joint_p",
            "min_tracking_repeats",
            "min_original_repeats",
        ]
    )
    for r in rows:
        total = r["simulation"]
        for j, label in enumerate(LEVELS):
            cell = total["survival"][j]
            draw = total["first"][j] if j < len(total["first"]) else {}
            rate = cell["pass"] / total["n"]
            if not cell["interval"][0] <= rate <= cell["interval"][1]:
                raise ValueError("Invalid probability bracket")
            w.writerow(
                [
                    review._cell(r["system"]),
                    review._cell(r["sensor"]),
                    label,
                    *[r["clean"][k][j]["status"] for k in ("panel", "grid")],
                    r["repeats"],
                    cell["pass"],
                    total["n"],
                    rate,
                    *cell["interval"],
                    draw.get("status", "stopped"),
                    draw.get("posterior_lower"),
                    draw.get("nominal_upper"),
                    draw.get("joint_p"),
                    r["tracking"]["first_sufficient"],
                    r["original_count"],
                ]
            )
    return x.getvalue()


def _once(s: str, start: str, end: str) -> str:
    if s.count(start) != 1:
        raise ValueError("Unrecognized version of report")
    return s.replace(start, end, 1)


def build(root: Path) -> dict:
    path = root / "FULL_REPORT.html"
    if path.is_symlink() or ids.sha(path) != EARLIER:
        raise ValueError("Need the verified review")
    document = path.read_text()
    marker = '<script type="application/json" id="payload">'
    payload = document.split(marker)[1].split("</script>")[0]
    body = json.loads(payload)
    linked, curves, med = _summary(root, body)
    figure = support_figure.render(linked, curves)
    intro = (report.HERE / "support.html").read_text()
    for k, v in _tables(linked, med).items():
        intro = _once(intro, "<!--" + k + "-->", v)
    intro = _once(intro, "<!--SUPPORT_PNG-->", base64.b64encode(figure).decode("ascii"))
    original = '<section id="competition">'
    document = _once(document, original, intro + "\n" + original)
    document = _once(
        document,
        '<a href="#competition">Summary</a>',
        '<a href="#support">Summary</a><a href="#competition">First extension</a>',
    )
    document = _once(
        document,
        "Synthesis &nbsp; / &nbsp; Primary study and follow-up",
        "Earlier comparison &nbsp; / &nbsp; Before adding growth rates",
    )
    document = _once(
        document,
        "One state remained distinct in both comparisons.",
        "With products and one lag, inversion remained distinct.",
    )
    document = _once(
        document,
        "None of the tested alternatives could match it",
        "Without the growth-rate comparison, none of those alternatives could match it",
    )
    body["pins"].update(nested=NESTED, reconstruction=RATES, earlier_html=EARLIER)
    s = json.dumps(
        body, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    document = _once(document, marker + payload, marker + s)
    return {
        "ASSESSMENT.html": document,
        "SUPPORT.png": figure,
        "SUPPORT.csv": _export(linked),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    archive.disjoint(args.source, args.root)
    if (
        reconstruction_study.plan(args.source, args.root, args.verify)
        != nested_study.RATE_PLAN
        or reconstruction_study.run(
            args.source, args.root, nested_study.RATE_PLAN, args.verify
        )
        != RATES
        or nested_study.run(args.source, args.root, args.verify) != NESTED
    ):
        raise ValueError("Different results")
    files = build(args.root)
    report.publish(args.root, files, args.verify)
    print({name: ids.sha(args.root / name) for name in files})


if __name__ == "__main__":
    main()
