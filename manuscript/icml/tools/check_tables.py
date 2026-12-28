"""Check the manuscript against existing score files. No solver or test replay."""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import NormalDist, fmean, median

ROOT = Path(__file__).resolve().parents[1] / "sections"
Row = dict[str, str]


def read(directory: Path, file: str) -> list[Row]:
    with (directory / f"{file}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def table(section: str, name: str, key_columns: int = 1) -> dict[str, list[str]]:
    """Read rows below the first midrule in one of the numeric tables."""
    text = (ROOT / f"{section}.tex").read_text(encoding="utf-8")
    body = text.split(r"\label{tab:" + name + "}", 1)[1].split(r"\bottomrule")[0]
    body = body.split(r"\midrule", 1)[1]
    result = {}
    for line in body.splitlines():
        if "&" in line:
            row = re.sub(r"\\textbf\{([^{}]+)\}", r"\1", line)
            columns = [x.strip(" $") for x in row.rstrip(" \\").split("&")]
            key = " / ".join(columns[:key_columns])
            require(key not in result, f"{name} repeats {key}")
            result[key] = columns[key_columns:]
    return result


def check_row(tab: dict[str, list[str]], title: str, expected: list) -> None:
    want = list(map(str, expected))
    require(tab[title] == want, f"{title} printed {tab[title]}, expected {want}")


def dec(x: float, digits: int = 6) -> str:
    return f"{x:.{digits}f}".removeprefix("0")


def total(rows: list[Row], key: str) -> int:
    return sum(int(r[key]) for r in rows)


def forecasts(packet: Path) -> None:
    rows, events = read(packet, "official-variants"), read(packet, "official-events")
    require(len(rows) == 28 and len(events) == 168, "Incomplete forecast set")
    require(len({r["model"] for r in rows}) == 19, "Model count")
    panels = defaultdict(list)
    for row in rows:
        ev = [e for e in events if e["variant"] == row["variant"]]
        require(len(ev) == len({e["event"] for e in ev}) == 6, "Duplicate event")
        require(
            row["paths"] == "represented" and row["conclusion"] == "unresolved",
            "Structural or assessment status",
        )
        for e in ev:
            require(
                e["fallback"] == "False"
                and e["status"] == "forecast"
                and e["model"] == row["model"],
                "Unexpected forecast",
            )
        mean = fmean(float(e["event_nmse"]) for e in ev)
        require(math.isclose(mean, float(row["test_nmse"]), rel_tol=1e-10), "NMSE")
        panels[row["panel"]].append(row)
    require(len(panels) == 16, "Panel count")
    repeated = [p for p in panels.values() if len(p) == 2]
    require(
        len(repeated) == 12
        and sum(p[0]["model"] == p[1]["model"] for p in repeated) == 8,
        "Paired models",
    )
    detail = table("forecast_details", "alltasks")
    means = []
    for panel in panels.values():
        panel.sort(key=lambda x: x["presentation"] not in ("functional", "named"))
        title = (
            panel[0]["label"]
            .replace("Alien device", "Device")
            .replace("CSTR", "Reactor")
        )
        for old, new in [
            ("Coupled basin", "Connected basins"),
            ("Independent basin", "Disconnected basins"),
            (" · noise 0", ", clean"),
            (" · noise 1", ", noisy"),
        ]:
            title = title.replace(old, new)
        blank = ["---"] if len(panel) == 1 else []
        loss = [float(r["test_nmse"]) for r in panel]
        means.append(fmean(loss))
        check_row(
            detail,
            title,
            [r["states"] for r in panel]
            + blank
            + [dec(x, 8) for x in loss]
            + blank
            + [dec(fmean(loss), 8)],
        )
    require(dec(fmean(means)) == ".064529", "Equal panel mean")
    require(
        dec(median(float(r["event_nmse"]) for r in events)) == ".004298", "Test median"
    )
    main = table("experiments", "forecast")
    groups = {
        "T1": "Meal response (T1)",
        "T2": "Glucose regulation (T2)",
        "CSTR": "Reactor",
        "Alien": "Nonlinear device",
        "Basin": "Detention basins",
        "": "All",
    }
    for prefix, label in groups.items():
        subset = [
            r
            for r in rows
            if r["label"].lower().startswith(prefix.lower())
            or (prefix == "Basin" and "basin" in r["label"])
        ]
        counts = [
            len({r["panel"] for r in subset}),
            len(subset),
            total(subset, "events"),
        ]
        errors = [
            dec(fmean(float(r[k + "_nmse"]) for r in subset))
            for k in ("validation", "test")
        ]
        ratios = []
        for field in ("feature", "response"):
            n, d = (total(subset, field + tail) for tail in ["_passed", "_checked"])
            ratios.append(f"{n}/{d}" if d else "---")
        check_row(main, label, counts + errors + ratios)
    print("Forecasts verified across 168 events, 28 presentations and 16 panels.")


def comparison(packet: Path) -> None:
    pre = [r for r in read(packet, "validation-prefit") if r["applicable"] == "True"]
    require(len(pre) == 24, "Prefit count")
    keys = "public training both early_fits late_fits accepted early_calls late_calls"
    require(
        [total(pre, k) for k in keys.split()]
        == [44, 83, 3, 378, 508, 368, 12056, 16720],
        "Prefit comparison",
    )
    val = {
        r["policy"]: r
        for r in read(packet, "validation-summary")
        if r["split"] == "val"
    }
    detail = table("forecast_details", "allpolicies")
    main = table("experiments", "revision")
    methods = [
        "parent",
        "coefficients",
        "refit",
        "equations",
        "no_route",
        "frozen",
        "unprotected",
        "extra",
        "first_20b",
        "first_combined",
        "last_20b",
        "last_combined",
    ]
    for policy, label in zip(methods, detail, strict=True):
        row = val[policy]
        require(
            row["event_events"] == "108"
            and row["feature_total"] == "574"
            and row["contrast_total"] == "108",
            "Validation counts",
        )
        numbers = [
            dec(float(row["nmse"])),
            dec(float(row["equal_panel_nmse"])),
            row["feature_passed"],
            row["contrast_passed"],
            row["terms"],
            f"{int(row['calls']):,}",
        ]
        check_row(detail, label, numbers)
    for key, label in zip(
        ["parent", "refit", "equations", "no_route", "frozen"], main, strict=True
    ):
        row = val[key]
        check_row(
            main,
            label,
            [dec(float(row["nmse"])), row["terms"], f"{int(row['calls']):,}"],
        )
    gain = 1 - float(val["equations"]["nmse"]) / float(val["refit"]["nmse"])
    require(f"{gain:.2%}" == "10.05%", "Relative change vs refitting")
    panels = read(packet, "validation-by_panel")
    for left, right, percent, wins, worst in (
        ("refit", "equations", "10.04%", 120, "1.94%"),
        ("frozen", "extra", "0.81%", 106, "-0.07%"),
    ):
        losses = {
            r["panel"]: (float(r["left"]), float(r["right"]))
            for r in panels
            if (r["split"], r["reference"], r["alternative"]) == ("val", left, right)
        }
        require(len(losses) == 16, f"Panel counts for {right}")

        def reduction(pairs: tuple[tuple[float, float], ...]) -> float:
            base, trial = zip(*pairs, strict=True)
            return 1 - sum(trial) / sum(base)

        values = tuple(losses.values())
        gains = [reduction(subset) for subset in combinations(values, 14)]
        require(f"{reduction(values):.2%}" == percent, f"Equal panel gain for {right}")
        require(
            sum(g > 0 for g in gains) == wins and f"{min(gains):.2%}" == worst,
            f"Two-panel omissions for {right}",
        )
    infusions = table("forecast_details", "suppinfusion")
    paired = defaultdict(dict)
    for row in read(packet, "official-supplement"):
        if row["active_split"] == "test":
            tag = row["variant"]
            title = ("Canonical" if "canonical" in tag else "Perturbed") + (
                " easy" if "easy" in tag else " hard"
            )
            paired[title]["obfuscated" in tag] = row
    require(len(paired) == 4, "Infusion comparison")
    for name, pair in paired.items():
        a, b = pair[False], pair[True]
        require(
            a["observed"] == b["observed"] and float(a["peak_time"]) == 37,
            "Matched infusion events",
        )
        check_row(
            infusions,
            name,
            [
                f"{float(a['observed']):+.3f}",
                f"{float(a['predicted']):+.3f}",
                f"{float(b['predicted']):+.3f}",
                f"{float(a['rmse']):.3f}",
                f"{float(b['rmse']):.3f}",
            ],
        )
    print("Verified the early exclusions, all 12 policies and infusion comparisons.")


def score(row: Row) -> tuple[int, int, int, int]:
    """Award a point per true discovery and count excluded truths separately."""
    h, keep = row["label"], row["keep"]
    require(h in ("N", "C", "H") and keep in ("NCH", "CH", "H"), "Unknown label")
    effect = int(h != "N" and "N" not in keep)
    memory = int(h == "H" and keep == "H")
    return effect, memory, int(h not in keep), effect + memory


def intervals(primary: list[Row], control: list[Row]) -> list[str]:
    """Recompute the predeclared normal intervals, clustering paired cases."""
    ref = {r["id"]: score(r)[-1] for r in control}
    n = len(primary)
    diffs = [score(r)[-1] - ref[r["id"]] for r in primary]
    m = fmean(diffs)
    blocks = defaultdict(float)
    for r, d in zip(primary, diffs, strict=True):
        blocks[r["block"]] += d - m
    k = len(blocks)
    require(k == 264, "Design blocks")
    se = math.sqrt(k / (k - 1) * sum(x**2 for x in blocks.values())) / n
    e = NormalDist().inv_cdf(0.9875) * se
    return [f"{x:.4f}" for x in (m, m - e, m + e)]


def assessment(directory: Path) -> None:
    groups = defaultdict(list)
    for row in read(directory, "decisions"):
        groups[row["method"]].append(row)
    controls = table("experiments", "controls") | table("blind_details", "morecontrols")
    methods = [
        "graph",
        "energy",
        "broad",
        "small",
        "linear",
        "single",
        "dense",
        "hybrid",
        "graph_exchange",
        "broad_exchange",
        "graph_posterior",
        "broad_posterior",
    ]
    require(set(methods) == set(groups), "Unexpected procedure")
    for method, title in zip(methods, controls, strict=True):
        records = groups[method]
        require(len(records) == len({r["id"] for r in records}) == 288, "Study roster")
        metrics = [sum(v) for v in zip(*(score(r) for r in records), strict=True)]
        check_row(controls, title, metrics)
    rows = groups["graph"]
    reported = [
        [float(r[f"p_{h}"]) for h in "NCH"] + ["NCH".index(r["label"])]
        for r in rows
        if r["p_N"]
    ]
    confident = [v for v in reported if max(v[:3]) >= 0.95]
    require(
        len(reported) == 108
        and len(confident) == 98
        and sum(v[:3].index(max(v[:3])) != v[3] for v in confident) == 36,
        "Probability calibration",
    )
    brier = fmean(
        sum((p - (i == v[3])) ** 2 for i, p in enumerate(v[:3])) for v in reported
    )
    require(f"{brier:.3f}" == "0.713", "Brier score")
    outcomes = table("experiments", "decisions")
    for h, label in zip("NCH", ["No effect", "Current only", "History"], strict=True):
        counts = Counter(r["keep"] for r in rows if r["label"] == h)
        check_row(outcomes, label, [counts[s] for s in ("NCH", "CH", "H")])
    strata = table("blind_details", "strata")
    for design, title in zip(
        ["return", "persistent", "mixed", "weak", "paired", "all"], strata, strict=True
    ):

        def subset(name: str, key: str = design) -> list[Row]:
            return [
                r for r in groups[name] if key in ("all", r["support"], r["stratum"])
            ]

        s = subset("graph")
        effects, memory, _, points = [
            sum(v) for v in zip(*(score(r) for r in s), strict=True)
        ]
        ne = sum(r["label"] != "N" for r in s)
        nh = sum(r["label"] == "H" for r in s)
        check_row(
            strata,
            title,
            [
                len(s),
                f"{effects}/{ne}",
                f"{memory}/{nh}",
                points,
                sum(score(r)[3] for r in subset("energy")),
            ],
        )
    require(
        intervals(rows, groups["energy"]) == ["0.0903", "0.0422", "0.1384"],
        "Magnitude interval",
    )
    require(
        intervals(rows, groups["broad"]) == ["0.0139", "-0.0209", "0.0487"],
        "Broad family interval",
    )
    print("Verified 3,456 decisions, both paired intervals and reported probabilities.")


def revision_panel(directory: Path) -> None:
    """Verify six paired conditions and separate forecasts from both grades."""
    scores = read(directory, "forecasts")
    fits = read(directory, "decisions")
    tab = table("method", "discovery-revise", key_columns=2)
    work = {
        "initial": "None",
        "refit": "Refit selected graph",
        "revision": "Revise graph",
    }
    common = {(r["system"], r["event"]) for r in scores}
    require(len(tab) == 6 and len(common) == 36, "Expected six rows on 36 events")
    for mode in ("Algorithm", "Hybrid"):
        for stage, name in work.items():
            policy = f"{mode.lower()}/{stage}"
            rows = [r for r in scores if r["policy"] == policy]
            models = [r for r in fits if r["policy"] == policy]
            require(len(models) == len({r["system"] for r in models}) == 9, policy)
            require(
                len(rows) == 36 and {(r["system"], r["event"]) for r in rows} == common,
                policy,
            )
            require(
                Counter(r["system"] for r in rows) == {r["system"]: 4 for r in models},
                policy,
            )
            checks = sum(r["status"] == "supported" for r in models)
            whole = sum(r["full_reading_supported"] == "True" for r in models)
            check_row(
                tab,
                f"{mode} / {name}",
                [
                    sum(
                        int(r["initial_starts"]) + int(r["extra_starts"])
                        for r in models
                    ),
                    f"{fmean(float(r['nmse']) for r in rows):.6f}",
                    f"{checks}/9",
                    f"{whole}/9",
                ],
            )


def specification_controls(directory: Path) -> None:
    """Check pooled decisions and the common subset for posterior scoring."""
    tab = table("method", "discovery-spec")
    records = read(directory, "known_truth")
    by_arm = {r["arm"]: r for r in records}
    require(len(records) == len(by_arm) == 3, "Expected three control arms")
    rows = [by_arm[k] for k in ("deletion", "single", "complete")]
    fields = {
        "Any wrong decisive answer out of 32,768": ("any_error",),
        "False support out of 24,634 false specifications": ("false_support",),
        "False challenge out of 8,134 true specifications": ("false_challenge",),
        "Correct support": ("support", "false_support"),
        "Correct challenge": ("challenge", "false_challenge"),
        "Unresolved": ("unresolved",),
        "No surviving model": ("no_family_survives",),
    }
    for r in rows:
        require(
            (r["n"], r["true"], r["common"]) == ("32768", "8134", "28007"), r["arm"]
        )
    for key, (count, *subtract) in fields.items():
        values = [int(r[count]) - sum(int(r[k]) for k in subtract) for r in rows]
        check_row(tab, key, [f"{x:,}" for x in values])
    check_row(
        tab,
        "Brier score on 28,007 common nonempty cases",
        [f"{float(r['common_brier']):.5f}" for r in rows],
    )


def sensor_panel(directory: Path) -> None:
    """Reconstruct the intersection as a set of sensors, never as a smaller count."""
    tab = table("method", "discovery-sensors")
    rows = read(directory, "SUPPORT")
    linked = {
        r["system"] for r in read(directory, "SUMMARY") if r["link_status"] == "linked"
    }
    levels = ("Tracks", "Linear", "Products or lag", "Rates")
    require(len(tab) == len(levels) and len(linked) == 6, "Incomplete sensor panel")
    previous = dict.fromkeys(("panel", "grid"), linked)
    for name, level in zip(tab, levels, strict=True):
        layer = [r for r in rows if r["required_exclusions_through"] == level]
        require(len(layer) == 6 and {r["system"] for r in layer} == linked, level)
        for key, allowed in previous.items():
            current = {r["system"] for r in layer if r[key] == "within_and_separated"}
            require(current <= allowed, f"Non-nested findings at {level}")
            previous[key] = current
        panel, grid = previous["panel"], previous["grid"]
        check_row(tab, name, [len(panel), len(grid), len(panel & grid)])


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("packet", type=Path)
    cli.add_argument("study", type=Path)
    cli.add_argument(
        "--appendices", type=Path, nargs=3, metavar=("REVISION", "CLAUSES", "SENSORS")
    )
    args = cli.parse_args()
    forecasts(args.packet)
    comparison(args.packet)
    assessment(args.study)
    n, k = 400, 10
    p = k / n
    c = 1 - (1 - p) * math.comb(n, k) * p**k * (1 - p) ** (n - k)
    require(f"{(c + c * c) / 2:.2%}" == "82.23%", "Expected utility bound")
    print("Verified the numerical value of the utility bound.")
    if args.appendices:
        revision, clauses, sensors = args.appendices
        revision_panel(revision)
        specification_controls(clauses)
        sensor_panel(sensors)
        print("Verified the revision, specification and physical measurement tables.")


if __name__ == "__main__":
    main()
