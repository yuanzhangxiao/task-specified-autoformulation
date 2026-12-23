"""Make the Phase C test brief from the archived review using ReportLab."""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

from scripts.ordered_assessment.brief import (
    BOLD,
    HEIGHT,
    LEFT,
    LIGHT,
    LINES,
    NAVY,
    REG,
    RIGHT,
    RUST,
    SERIF,
    SOFT,
    TEAL,
    WIDTH,
    Page,
)

from .check_packet import check_file

PACKET = "766aeb33b27afd5e21a4a43cbfc3cac1ed1a77e6c1faf1e9307d731d8168d221"
BLUE = "#124B61"
ORANGE = "#C4471A"


def read(path: Path) -> dict:
    """Check the official score and each displayed trajectory before layout."""
    if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != PACKET:
        raise ValueError("Different test review")
    check_file(path)
    with ZipFile(path) as z:

        def rows(name):
            return csv.DictReader(io.StringIO(z.read(name + ".csv").decode()))

        data = {
            k: json.loads(z.read(k + ".json"))
            for k in ("test", "validation", "counts", "training")
        }
        cases = {
            x["variant"]: (x["label"], x["presentation"]) for x in rows("variants")
        }
        data["variants"] = {cases[x["variant"]]: x for x in rows("variants")}
        points = defaultdict(list)
        for row in rows("forecasts"):
            key = (*cases[row["variant"]], row["event"], row["target"])
            points[key].append(
                tuple(float(row[k]) for k in ("time", "observed", "predicted"))
            )
        for row in rows("supplement_series"):
            key = (*cases[row["variant"]], row["active_split"], "difference")
            points[key].append(
                tuple(float(row[k]) for k in ("time", "observed", "predicted"))
            )
        data["points"] = dict(points)
        data["pulse"] = {
            cases[x["variant"]]: x
            for x in rows("supplement")
            if x["active_split"] == "test"
        }
        data["errors"] = {
            (*cases[x["variant"]], x["event"]): float(x["event_nmse"])
            for x in rows("events")
        }
        return data


def _ratio(v: list[int]) -> str:
    return f"{v[0]:,} / {v[1]:,}" if v[1] else "-"


class Sheet(Page):
    """Shared visual measures for inspectable vector graphics."""

    def heading(self, k, title, section, lede):
        self.box(0, 0, WIDTH, 6, TEAL)
        self.text(LEFT, 35, "AUTOFORMALISM     /     PHASE C", 9, BOLD, TEAL)
        self.text(
            RIGHT, 35, "MILESTONE 5     /     23 DEC 2026", 8.7, BOLD, SOFT, right=True
        )
        self.line(LEFT, 47, RIGHT, 47)
        self.text(LEFT, 72, f"0{k}     /     {section.upper()}", 9, BOLD, TEAL)
        self.text(LEFT, 108, title, 28, SERIF, width=528)
        self.para(132, lede, rows=3)
        self.line(LEFT, 750, RIGHT, 750)
        self.text(
            LEFT,
            767,
            "Held-out evaluation    /    Frozen method 36ed7dfa    /    Test receipt "
            "5649e4a5",
            9,
            REG,
            SOFT,
        )
        self.text(RIGHT, 767, f"{k}   /   6", 9, BOLD, TEAL, right=True)

    def legend(self, y, first="Observed", second="Forecast"):
        for i, txt in enumerate([first, second]):
            left = 365 + 108 * i
            self.c.saveState()
            if i:
                self.c.setDash(4, 2)
            self.line(left, y - 3, left + 21, y - 3, ORANGE if i else BLUE, 1.9)
            self.c.restoreState()
            self.text(left + 26, y, txt, 9, REG, SOFT, width=75)

    def chart(self, data, x, y, w, h, limits, labels, ticks, *, marker=None):
        a, b = limits
        t0, t1 = data[0][0], data[-1][0]
        left, right = x + 26, x + w - 8

        def xx(t):
            return left + (right - left) * (t - t0) / (t1 - t0)

        def yy(z):
            if z < a or z > b:
                raise ValueError("Chart clips measured or forecast values")
            return y + h - (z - a) * h / (b - a)

        for v in labels:
            self.line(left, yy(v), right, yy(v), "#A4B8B9" if v == 0 else LINES, 0.55)
            self.text(left - 5, yy(v) + 3, str(v), 8.7, REG, SOFT, right=True)
        for t in ticks:
            text = str(t)
            self.text(
                xx(t) - self.c.stringWidth(text, REG, 8.7) / 2,
                y + h + 13,
                text,
                8.7,
                REG,
                SOFT,
            )
        if marker is not None:
            self.line(xx(marker), y, xx(marker), y + h, "#789498", 0.75)
        for j, color in enumerate([BLUE, ORANGE], 1):
            self.c.saveState()
            self.c.setLineWidth(1.7 if j == 1 else 1.45)
            self.c.setStrokeColor(color)
            self.c.setLineJoin(1)
            if j == 2:
                self.c.setDash(4.2, 2.4)
            path = self.c.beginPath()
            path.moveTo(left, HEIGHT - yy(data[0][j]))
            for point in data[1:]:
                path.lineTo(xx(point[0]), HEIGHT - yy(point[j]))
            self.c.drawPath(path, stroke=1, fill=0)
            self.c.restoreState()
            if marker is not None:
                value = next(p[j] for p in data if p[0] == marker)
                self.c.setFillColor(color)
                self.c.circle(xx(marker), HEIGHT - yy(value), 2.2, fill=1, stroke=0)


def overview(p, data):
    s = data["test"]
    p.heading(
        1,
        "Every event received a forecast",
        "Test results",
        "The 28 frozen models completed all 168 scheduled forecasts without a "
        "fallback. Two inputs on the hard alien device accounted for most of the "
        "normalized mean squared error (NMSE).",
    )
    for j, (title, val, note) in enumerate(
        [
            ("Mean test NMSE", f"{s['mean']:.5f}", "Equal weight per variant"),
            (
                "Mean validation NMSE",
                f"{data['validation']['mean']:.5f}",
                "Same models, different events",
            ),
            (
                "Median event NMSE",
                f"{s['event_summary']['median']:.6f}",
                "Worst event 2.2643",
            ),
        ]
    ):
        left = LEFT + 180 * j
        p.box(left, 180, 168, 81, LIGHT)
        p.text(left + 10, 198, title, 9.5, BOLD, TEAL)
        p.text(left + 10, 227, val, 23, BOLD, NAVY)
        p.text(left + 10, 249, note, 9, REG, SOFT)
    p.section(294, "Performance by benchmark family")
    table = [
        ["Family", "Views", "Train", "Validation", "Test", "Features", "Responses"]
    ]
    for b in ("T1", "T2", "CSTR", "Alien", "Basin"):
        row = data["counts"]["groups"]["family"][b]
        table.append(
            [
                {"Alien": "Alien device", "Basin": "Basins"}.get(b, b),
                str(row["variants"]),
                *[f"{row[k]:.6f}" for k in ("train", "validation", "test")],
                _ratio(row["feature"]),
                _ratio(row["response"]),
            ]
        )
    p.table(
        309,
        [88, 47, 72, 73, 71, 86, 91],
        table,
        step=23,
        highlights={(i, 4): RUST if i == 4 else TEAL for i in range(1, 6)},
    )
    p.para(
        467,
        "Features count trajectory properties such as peak timing and recovery. "
        "Responses compare two events with one changed external input. The reactor "
        "had no qualifying pair. A dash means there was no comparison. The models "
        "passed 720 of 944 features and 209 of 240 responses.",
        size=10.4,
    )
    p.section(536, "What was held out")
    p.para(
        557,
        "The numerical pipeline used a supplied formal specification. It learned "
        "from all training events. Each forecast used measured starts and permitted "
        "input and auxiliary signals. Future target values were withheld until "
        "every forecast was recorded.",
    )
    p.para(
        615,
        "The 24 variants with previously reserved schedules scored 0.08600. Four "
        "basin variants scored 0.000118 on storms registered after validation and "
        "before generation. These are new events in systems already studied during "
        "development.",
    )
    p.note(
        666,
        "Repeated presentations share data",
        "Averaging first within the 16 numerical panels gives 0.06453. Counting "
        "each panel once gives 96 event entries. Even those entries can share "
        "physical experiments.",
        rows=2,
    )
    p.end()


def device(p, data):
    percent = data["counts"]["largest_four_share"] * 100
    p.heading(
        2,
        "Two fast inputs drove most of the error",
        "Hard alien device",
        "A fast sine wave and an input with increasing frequency accounted for "
        f"{percent:.1f}% "
        "of total test error. Both public descriptions produced identical "
        "trajectories. The figures show each event once, using the functional "
        "description.",
    )
    p.section(193, "Measured output and forecast")
    p.legend(193)
    for i, caption in enumerate(["Fast sine wave", "Increasing frequency"]):
        event = f"test_{1 + i:03d}"
        key = ("Alien device hard", "functional", event)
        x = LEFT + i * 270
        p.text(x, 220, caption, 11, BOLD)
        p.text(
            x + 255, 220, f"NMSE {data['errors'][key]:.3f}", 9.5, BOLD, RUST, right=True
        )
        p.chart(
            data["points"][(*key, "v01")],
            x,
            240,
            255,
            139,
            (-11, 5),
            [-10, -5, 0, 5],
            [0, 15, 30, 45, 60],
        )
    p.para(
        418,
        "Time runs from 0 to 60. On the left, the forecast settles near the lower "
        "level and misses the repeat rises. On the right, the measured signal falls "
        "while the forecast rises. NMSE on the right grew from 0.036 in the first "
        "third of the rollout to 6.34 in the last third.",
        size=10.5,
    )
    p.section(485, "How the same six events compared")
    labels = [
        "Larger single pulse",
        "Fast sine wave",
        "Increasing frequency",
        "Delayed pulses",
        "Changed initial level",
        "Combined shift",
    ]
    rows = [["Input or preparation", "Easy NMSE", "Hard NMSE", "Hard RMSE"]]

    for j, caption in enumerate(labels):
        easy, hard = [
            (f"Alien device {tier}", "functional", f"test_{j:03d}")
            for tier in ("easy", "hard")
        ]
        rmse = (
            fmean((v[2] - v[1]) ** 2 for v in data["points"][(*hard, "v01")][1:]) ** 0.5
        )
        rows.append(
            [
                caption,
                f"{data['errors'][easy]:.5f}",
                f"{data['errors'][hard]:.5f}",
                f"{rmse:.3f}",
            ]
        )
    p.table(
        499,
        [198, 110, 110, 110],
        rows,
        step=19,
        highlights={(2, 2): RUST, (3, 2): RUST},
    )
    p.note(
        651,
        "Amplitude alone does not explain the failures",
        "Training inputs spanned -1 to 1. Both difficult signals stayed inside this "
        "range, while the pulse of amplitude 1.2 was forecast much better. The easy "
        "task supplies two additional histories. The results cannot isolate which "
        "difference mattered.",
        rows=3,
        warn=True,
    )
    p.end()


def infusion(p, data):
    p.heading(
        3,
        "Did the insulin response transfer?",
        "T2   /   Supplementary comparison",
        "At minute 37 the measured insulin increase was 25.55 pmol/L. The named "
        "canonical hard model predicted 25.24 and the easy model predicted -0.19. "
        "The plots show the difference between a 90 g meal with infusion and the "
        "same meal alone.",
    )
    p.section(190, "Difference in insulin, pmol/L")
    p.legend(190)
    for j, tier in enumerate(["easy", "hard"]):
        x = LEFT + 270 * j
        key = ("T2 canonical " + tier, "named")
        p.text(x, 216, "Canonical " + tier, 11, BOLD)
        p.text(
            x + 255,
            216,
            "RMSE " + str(round(float(data["pulse"][key]["rmse"]), 2)),
            9.5,
            BOLD,
            TEAL if j else RUST,
            right=True,
        )
        p.chart(
            data["points"][(*key, "test", "difference")],
            x,
            232,
            255,
            124,
            (-21.0, 30.0),
            [-20, -10, 0, 10, 20, 30],
            [0, 75, 150, 225, 300],
            marker=37,
        )
    p.para(
        392,
        "Time in minutes. The vertical line marks the greatest absolute observed "
        "difference. The meal-only reference came from training because no test "
        "control matched the meal. The diagnostic adds no events or checks to the "
        "official test result.",
        size=10.4,
    )
    p.section(453, "All eight presentations under the stronger infusion")
    table = [["Task", "View", "Observed", "Predicted", "RMSE", "Check"]]
    marked = {}
    for label, pres in sorted(data["pulse"]):
        r = data["pulse"][label, pres]
        ok = r["adequate"] == "True"
        marked[len(table), 5] = TEAL if ok else RUST
        table.append(
            [
                label.removeprefix("T2 ").capitalize(),
                "Named" if pres == "named" else "Masked",
                *[f"{float(r[k]):.3f}" for k in ("observed", "predicted", "rmse")],
                "Pass" if ok else "Miss",
            ]
        )
    p.table(465, [131, 80, 83, 83, 78, 73], table, step=18.5, highlights=marked)
    p.para(
        649,
        "The observed and predicted differences use minute 37. RMSE covers all "
        "samples from the first input difference. Passing requires RMSE at most "
        "half the observed response RMS and error at minute 37 at most 20% of the "
        "observed magnitude.",
        size=10.2,
        step=14,
    )
    p.para(
        704,
        "Two supplied signals also changed in the easy task. None changed in the "
        "hard task. This comparison describes predictive behavior. It cannot "
        "establish a direct causal pathway.",
        ink=TEAL,
        rows=2,
        size=10.2,
        step=14,
    )
    p.end()


def shape(p, data):
    p.heading(
        4,
        "Right timing, too deep a dip",
        "T2   /   Meal response",
        "For the largest meal, the named canonical hard model predicted both "
        "insulin peaks within four minutes. It also predicted an excessive drop "
        "between them. The example shows why we kept the trajectory checks "
        "alongside mean error.",
    )
    p.section(190, "Insulin after a 180 g meal, pmol/L")
    p.legend(190)
    trace = data["points"]["T2 canonical hard", "named", "test_001", "I"]
    p.text(LEFT, 216, "Full forecast", 11, BOLD)
    p.text(LEFT + 270, 216, "Minutes 30 to 110", 11, BOLD)
    p.chart(
        trace,
        LEFT,
        232,
        255,
        132,
        (0, 800),
        [0, 200, 400, 600, 800],
        [0, 75, 150, 225, 300],
    )
    p.chart(
        trace[30:111],
        LEFT + 270,
        232,
        255,
        132,
        (500, 800),
        [500, 600, 700, 800],
        [30, 50, 70, 90, 110],
    )
    p.para(
        400,
        "Time in minutes. The second panel enlarges the peak region of "
        "the first. The observed drop of 35.48 pmol/L permits a forecast drop of "
        "17.74 to 70.97 under the registered factor-of-two check.",
        rows=2,
        size=10.4,
    )
    p.table(
        438,
        [177, 90, 86, 91, 84],
        [
            ["Feature", "Observed", "Forecast", "Allowed", "Result"],
            ["First peak, min", "41", "42", "31 to 51", "Pass"],
            ["Trough, min", "61", "61", "51 to 71", "Pass"],
            ["Second peak, min", "93", "89", "83 to 103", "Pass"],
            ["First drop, pmol/L", "35.48", "76.39", "17.74 to 70.97", "Miss"],
            ["Second rise, pmol/L", "164.85", "121.38", "82.43 to 329.70", "Pass"],
        ],
        step=21,
        highlights={(4, 4): RUST},
    )
    p.para(
        585,
        "Differences use each curve's own turning points. The full "
        "check also measures both changes at the observed times. The first drop at "
        "those times was 75.93 pmol/L, again too large.",
        rows=2,
        size=10.2,
    )
    p.note(
        636,
        "Main peak timing passed in 44 of 48 insulin forecasts",
        "The complete two-peak pattern passed in 3 of 28 eligible forecasts. Twenty "
        "of those 28 predictions had a detected pair. The check looks for a "
        "prominent peak before a larger maximum, so it does not cover every "
        "possible ordering of two peaks.",
        rows=4,
    )
    p.end()


def _fmt(v):
    return f"{float(v):.5g}" if float(v) >= 1e-4 else f"{float(v):.3e}"


def panels(p, data):
    p.heading(
        5,
        "All 28 test scores",
        "Numerical panels",
        "Each row groups presentations with the same numerical data. A is named, "
        "functional or the sole basin view. B is masked or opaque. The two views "
        "can specify different scientific requirements. Each test entry averages "
        "six events.",
    )
    rows = [["Panel", "Validation", "Test A", "Test B", "Test mean"]]
    groups = data["counts"]["groups"]["label"]
    variants = data["variants"]
    names = list(groups)
    order = ("T1", "T2", "CSTR", "Alien", "Coupled", "Independent")
    names.sort(key=lambda name: (order.index(name.split()[0]), name))
    for name in names:
        values = {
            lang: rec["test_nmse"] for (k, lang), rec in variants.items() if k == name
        }
        (a,) = [lang for lang in values if lang in ("functional", "named", "single")]
        b = [lang for lang in values if lang != a]
        rows.append(
            [
                name.replace(" · ", " / "),
                _fmt(groups[name]["validation"]),
                _fmt(values[a]),
                _fmt(values[b[0]]) if b else "-",
                _fmt(groups[name]["test"]),
            ]
        )
    p.table(171, [184, 86, 85, 85, 88], rows, step=20.5)
    p.para(
        543,
        "Validation and test mean each average the presentations in that row. Noise "
        "0 is clean. Noise 1 adds noise with standard deviation 1% of the clean "
        "training SD, except at the start.",
        size=10.2,
        rows=2,
    )
    p.section(593, "How the score was computed")
    p.para(
        613,
        "Divide each post-start prediction error by the target's population SD over "
        "all training samples, including starts. Square it. Average over times, "
        "targets, events and finally the 28 presentations. A separate "
        "reconstruction verified all 73,440 scored values in 240 histories.",
        size=10.4,
    )
    p.note(
        670,
        "A large meal was the toughest T2 schedule",
        "The 180 g meal accounted for 77.8% of T2 test error. Its observed insulin "
        "peak was 766 pmol/L in the canonical task. The named easy model reached "
        "637 and hard reached 721.",
        rows=2,
    )
    p.end()


def scope(p):
    p.heading(
        6,
        "How far does the guarantee extend?",
        "Scope of the earlier theory",
        "The bound controls the risk of excluding the true response class for one "
        "input and target. The equations can be nonlinear, with many hidden states. "
        "The guarantee holds even if the fitted equations are wrong, provided the "
        "experimental assumptions hold.",
    )
    p.section(192, "What two matched experiments can show")
    p.para(
        213,
        "Hold the initial preparation, all other supplied histories and the "
        "observation time fixed. Change one input. Compare underlying means using "
        "separate assessment events. This requires a known Gaussian error law or "
        "appropriate exchangeability of whole events.",
    )
    for i, (k, title, body) in enumerate(
        [
            (
                "N",
                "No influence",
                "The means must agree even if the queried input differs. Evidence "
                "against this restriction can challenge a ban on every path from "
                "that input.",
            ),
            (
                "C",
                "Current value only",
                "The means must agree whenever the current input agrees. If an "
                "earlier input pulse still matters after it ends, this restriction "
                "also fails.",
            ),
            (
                "H",
                "History can matter",
                "The response can persist. The observed target itself can store "
                "history. There is no need to infer a particular hidden state from "
                "persistence alone.",
            ),
        ]
    ):
        top = 263 + i * 65
        p.box(LEFT, top, 37, 49, LIGHT)
        p.text(LEFT + 10, top + 31, k, 19, BOLD, TEAL)
        p.text(92, top + 10, title, 11, BOLD)
        p.para(top + 27, body, width=467, x=92, size=10.1, step=13, rows=2)
    p.section(479, "Why the graph can still be ambiguous")
    p.para(
        500,
        "A model with dy/dt = -y + u and another with dz/dt = -z + u and y = z give "
        "the same output for every input when they start at the same value. One "
        "uses the target directly and the other uses an intermediate state. Output "
        "data alone cannot pick the representation.",
    )
    p.note(
        558,
        "The registered 2.5% bound applies to one prespecified input and target",
        "The chance of dropping the true class is at most 2.5%, jointly for all "
        "decisions implied by the same set of surviving classes. Testing many pairs "
        "needs a joint error budget. The procedure can retain all three classes "
        "when evidence is weak.",
        rows=3,
    )
    p.para(
        671,
        "All 28 task graphs passed the required structural checks. None of the "
        "formal tasks specified the observation law needed for a statistical "
        "mechanism decision. All 28 judgments therefore remain unresolved. Forecast "
        "errors alone cannot validate a mechanism.",
        ink=NAVY,
    )
    p.text(
        LEFT,
        733,
        "Theory and assumptions     /     Phase C ordered assessment, Theorem 1  "
        "   /     Milestone 4",
        9,
        REG,
        SOFT,
    )
    p.end()


def render(packet: Path) -> bytes:
    """Keep the printable companion independent of the numerical environment."""
    from reportlab.pdfgen.canvas import Canvas

    d = read(packet)
    stream = io.BytesIO()
    canvas = Canvas(stream, pagesize=(WIDTH, HEIGHT), invariant=1, pageCompression=1)
    canvas.setTitle("Phase C | Held-out forecasts and mechanism evidence")
    canvas.setSubject("Official test results after freezing the numerical method")
    canvas.setCreator("Autoformalism, Phase C")
    canvas.setAuthor("Autoformalism")
    sheet = Sheet(canvas)
    for fn in (overview, device, infusion, shape, panels):
        fn(sheet, d)
    scope(sheet)
    canvas.save()
    return stream.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    raw = render(args.packet)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.is_symlink():
        raise ValueError("Linked PDF")
    if not args.out.exists():
        with args.out.open("xb") as f:
            f.write(raw)
    if args.out.read_bytes() != raw:
        raise ValueError("Use a new path for a changed report")
    print(sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
