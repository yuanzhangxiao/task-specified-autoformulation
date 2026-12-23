"""Build the four-page research brief from the locked scores (ReportLab)."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

EVIDENCE = "6b5a0c9f2d2ebcc079c17f3d308422b2a6bd6b49d3e7461d7cfa853792a7cc33"
NAVY = "#102F40"
TEAL = "#096A62"
PALE = "#E3F0E9"
RUST = "#A14327"
SOFT = "#476575"
LIGHT = "#F0F4F2"
LINES = "#CFDCD8"
SERIF = "Times-Roman"
BOLD = "Helvetica-Bold"
REG = "Helvetica"
WIDTH = 612
HEIGHT = 792
LEFT = 42
RIGHT = WIDTH - LEFT


def read(folder: Path):
    """Read only the sealed scientific summary and the exact illustrated examples."""
    score = folder / "summary.json"
    curves = folder / "examples.json"
    if score.is_symlink() or curves.is_symlink():
        raise ValueError("Expected regular scored files")
    doc = json.loads(score.read_bytes())
    seal = doc.pop("artifact_sha256")
    if (
        seal != EVIDENCE
        or hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest() != seal
    ):
        raise ValueError("Different summary")
    raw = curves.read_bytes()
    if hashlib.sha256(raw).hexdigest() != doc["exports"]["examples.json"]:
        raise ValueError("Different examples")
    return doc, json.loads(raw)


class Page:
    """Fixed measures keep the brief legible on paper and in a PDF viewer."""

    def __init__(self, canvas):
        self.c = canvas

    def box(self, left, top, width, height, color):
        self.c.setFillColor(color)
        self.c.rect(left, HEIGHT - top - height, width, height, stroke=0, fill=1)

    def line(self, left, top, right, bottom, color=LINES, width=0.7):
        self.c.setLineWidth(width)
        self.c.setStrokeColor(color)
        self.c.line(left, HEIGHT - top, right, HEIGHT - bottom)

    def text(self, x, y, s, size=10.5, face=REG, ink=NAVY, *, right=False, width=None):
        t = str(s)
        length = self.c.stringWidth(t, face, size)
        if width is not None and length > width + 0.1:
            raise ValueError(f"Width exceeded by {length - width:.1f} pt on {t}")
        pos = x - length if right else x
        if pos < 18 or pos + length > WIDTH - 18 or y > 774:
            raise ValueError(f"Outside printable area at {x}, {y} on {t}")
        self.c.setFillColor(ink)
        self.c.setFont(face, size)
        self.c.drawString(pos, HEIGHT - y, t)

    def para(self, y, body, *, width=523, x=LEFT, size=11, step=15, ink=SOFT, rows=3):
        lines = []
        s = ""
        for word in body.split():
            candidate = (s + " " + word).strip()
            if self.c.stringWidth(candidate, REG, size) > width:
                lines.append(s)
                s = word
            else:
                s = candidate
        lines.append(s)
        if len(lines) > rows:
            raise ValueError(f"{len(lines)} rows instead of {rows} on {body}")
        for j, text in enumerate(lines):
            self.text(x, y + step * j, text, size, REG, ink, width=width)

    def start(self, n, section, title, body):
        self.box(0, 0, WIDTH, 6, TEAL)
        self.text(
            LEFT, 36, "AUTOFORMALISM     /     SPECIFICATION ASSESSMENT", 9, BOLD, TEAL
        )
        self.text(
            RIGHT,
            36,
            "DEVELOPMENT STUDY     /     23 DEC 2026",
            8.5,
            BOLD,
            SOFT,
            right=True,
        )
        self.line(LEFT, 48, RIGHT, 48)
        self.text(LEFT, 75, f"0{n}    /    {section.upper()}", 9, BOLD, TEAL)
        self.text(LEFT, 110, title, 29, SERIF, width=529)
        self.para(133, body)
        self.line(LEFT, 750, RIGHT, 750)
        self.text(
            LEFT,
            768,
            "Phase C    /    Milestone 4     •     Synthetic controls and "
            "training designs only",
            9,
            REG,
            SOFT,
        )
        self.text(RIGHT, 768, f"{n}    /    4", 9, BOLD, TEAL, right=True)

    def section(self, y, title):
        self.text(LEFT, y, title, 14, BOLD, width=528)

    def note(self, y, title, body, warn=False, rows=3):
        color = RUST if warn else TEAL
        h = 43 + rows * 14
        self.box(LEFT, y, 528, h, "#FCF0E7" if warn else PALE)
        self.box(LEFT, y, 3, h, color)
        self.text(LEFT + 14, y + 19, title, 11, BOLD, color, width=490)
        self.para(
            y + 37,
            body,
            x=LEFT + 14,
            width=495,
            size=10.4,
            step=14,
            ink=NAVY,
            rows=rows,
        )

    def table(
        self, y, col_widths, rows, *, step=23, left_aligned=False, highlights=None
    ):
        if sum(col_widths) != 528:
            raise ValueError("Table width")
        for i, row in enumerate(rows):
            top = y + step * i
            x = LEFT
            for j, (width, cell) in enumerate(zip(col_widths, row, strict=True)):
                mark = (highlights or {}).get((i, j))
                if i == 0 or mark:
                    self.box(
                        x,
                        top,
                        width,
                        step,
                        LIGHT if not mark else PALE if mark == TEAL else "#FBE8DB",
                    )
                right = bool(j and not left_aligned)
                size = 9.3 if i == 0 else 10
                self.text(
                    x + (width - 8 if right else 8),
                    top + step * 0.5 + size * 0.34,
                    cell,
                    size,
                    BOLD if not i or mark or not j else REG,
                    mark or (NAVY if i else SOFT),
                    right=right,
                    width=width - 16,
                )
                x += width
            self.line(LEFT, top + step, RIGHT, top + step, width=0.45)

    def end(self):
        self.c.showPage()


def first(p, doc):
    p.start(
        1,
        "Blind assessment",
        "What can a trajectory rule out?",
        "Orion generated 144 anonymous systems. We fitted equations on one set of "
        "interventions and locked our answers on a second set before seeing the "
        "generating models. Each input was assessed against one measured output.",
    )
    for j, (head, note, ink) in enumerate(
        [
            ("75 / 96", "Incorrect bans challenged", TEAL),
            ("0 / 48", "Correct bans challenged", TEAL),
            ("15 / 48", "True memory effects found", NAVY),
        ]
    ):
        x = LEFT + 180 * j
        p.box(x, 184, 168, 65, LIGHT)
        p.text(x + 10, 214, head, 23, BOLD, ink)
        p.text(x + 10, 235, note, 10, REG, NAVY)
    p.section(282, "How much did we learn?")
    p.para(
        303,
        "N means no effect. For C, only the current input level matters. For H, "
        "past values can matter at the same current level. All other inputs and "
        "initial conditions must match.",
        rows=2,
    )
    matrix = doc["blind"]["overall"]["primary"]["matrix"]
    p.table(
        335,
        [185, 132, 114, 97],
        [["True response", "All three kept", "C or H kept", "H alone"]]
        + [
            [h, *row]
            for h, row in zip(
                ["N    No effect", "C    Current only", "H    Memory"],
                matrix,
                strict=True,
            )
        ],
        step=23,
        highlights={(2, 3): RUST, (3, 3): TEAL},
    )
    p.para(
        449,
        "The correct class survived in 143 of 144 cases. We left 69 cases "
        "completely open, narrowed 59 to two possibilities and identified one "
        "class in 16. One of those 16 claims was wrong.",
        rows=2,
    )
    p.section(502, "Five readings of the same evidence")
    p.table(
        514,
        [152, 376],
        [
            ["Specification", "Scientifically supported response"],
            [
                "Require an effect",
                "Support 75 true requirements. Leave the remaining cases open.",
            ],
            [
                "Leave the role open",
                "Suggest 75 dependencies, including 16 with evidence for memory.",
            ],
            [
                "Ban any effect",
                "Challenge 75 wrong bans. Leave 21 wrong bans unresolved.",
            ],
            [
                "Require current only",
                "Challenge 15 hidden memory effects and one valid restriction.",
            ],
            [
                "Current or past?",
                "Keep both explanations open in 128 cases. Isolate H in 16.",
            ],
        ],
        left_aligned=True,
        step=22,
    )
    p.note(
        665,
        "One decision protects all five readings",
        "They reuse one set of surviving explanations. A failure to detect an "
        "effect cannot establish absence. The procedure challenges behavioral "
        "restrictions without identifying a unique hidden state or causal path.",
        rows=2,
    )
    p.end()


def plot(p, z, y):
    """Time-aligned predictions, observed differences and the response after return."""
    x0 = LEFT + 35
    x1 = RIGHT
    dt = z["time"]
    pred = z["predicted"]
    values = z["clean"] + z["measured"] + pred["C"] + pred["H"]
    low, high = min(0, min(values)), max(0, max(values))
    lo = low - 0.09 * (high - low)
    hi = high + 0.09 * (high - low)

    def x(i):
        return x0 + (x1 - x0) * dt[i] / dt[-1]

    def sy(v):
        return y + 94 * (hi - v) / (hi - lo)

    j = z["returns"][0]
    p.box(x(j), y, x1 - x(j), 94, PALE)
    for q in [0, low]:
        p.line(x0, sy(q), x1, sy(q))
        p.text(x0 - 6, sy(q) + 3, f"{q:.2f}", 8, REG, SOFT, right=True)
    p.line(x(j), y, x(j), y + 94, TEAL)
    for values, color, stroke, dash in [
        (pred["C"], "#265796", 1.6, [4, 3]),
        (pred["H"], RUST, 1.7, []),
        (z["clean"], NAVY, 1.7, []),
    ]:
        p.c.setDash(dash)
        for i in range(1, len(dt)):
            p.line(x(i - 1), sy(values[i - 1]), x(i), sy(values[i]), color, stroke)
        p.c.setDash([])
    p.c.setFillColor("#647584")
    p.c.setStrokeColor("#FFFFFF")
    p.c.setLineWidth(0.4)
    for i, v in enumerate(z["measured"]):
        p.c.circle(x(i), HEIGHT - sy(v), 2.2, fill=1, stroke=1)
    p.text(x0, y + 108, "Time 0", 8.7, REG, SOFT)
    p.text(x(j) - 4, y + 108, f"Return at {dt[j]:.3f}", 8.7, BOLD, TEAL)
    p.text(x1, y + 108, "1", 8.7, REG, SOFT, right=True)


def paired(p, cases):
    p.start(
        2,
        "Equation audit",
        "A pulse can reveal memory",
        "Two interventions share the same other input v. The queried input u "
        "returns to zero after a pulse. We plot the difference between their "
        "outputs. Green shading begins when both inputs match. The test uses all "
        "assessment events.",
    )
    for x, name, ink in [
        (42, "Clean difference", NAVY),
        (171, "Measured points", SOFT),
        (301, "Current prediction", "#265796"),
        (441, "Memory prediction", RUST),
    ]:
        if ink == SOFT:
            p.c.setFillColor("#647584")
            p.c.circle(x + 5, HEIGHT - 188, 2.4, stroke=0, fill=1)
        else:
            p.c.setDash([3, 2] if name.startswith("Current") else [])
            p.line(x, 188, x + 13, 188, ink, 2.0)
            p.c.setDash([])
        p.text(x + 18, 191, name, 9.3, BOLD, ink)
    a = cases["75e7537829eb3a475ae04c67"]
    b = cases["effb12152d806e159b6a90fb"]
    p.section(223, "A   /   Memory identified correctly")
    p.text(
        LEFT,
        244,
        "y = 0.096 + 0.36v + 0.54w + 1.221r       dw/dt = 3.534(v - w)       "
        "dr/dt = 7.083(u - r)",
        11,
        BOLD,
        NAVY,
    )
    plot(p, a, 256)
    p.para(
        384,
        "At time 0.350 the two current input levels agree, yet the clean output "
        "difference is -1.279. The term r retains the earlier input. The test "
        "detected memory even though a separate family check withheld the "
        "probability vector.",
        size=10.4,
        step=14,
    )
    p.section(449, "B   /   The only incorrect exclusion")
    p.text(
        LEFT,
        470,
        "y = 0.842 + 0.36v + 0.54w + 0.773u       dw/dt = 3.496(v - w)",
        11,
        BOLD,
        NAVY,
    )
    plot(p, b, 480)
    p.para(
        607,
        "Here w remembers v alone. The true difference disappears immediately "
        "after return. With noise, the history statistic ranked eighth of 400 and "
        "crossed the top-ten threshold. The fitted bank assigned memory 99.976% "
        "probability.",
        size=10.4,
        step=14,
    )
    p.note(
        660,
        "A high probability can be misleading",
        "Of 58 issued probability vectors, 43 gave one class at least 95%. Eight "
        "of those 43 were wrong. Orion revealed the clean curves and equations "
        "after scoring. Hidden starts are zero. Lines connect samples and "
        "displayed coefficients are rounded.",
        rows=3,
    )
    p.end()


def transfer(p, doc):
    p.start(
        3,
        "Second blind study",
        "When do the guarantees apply?",
        "Each of 192 new systems was measured five ways. We changed the noise "
        "while keeping the interventions and the clean dynamics fixed. The table "
        "counts systems where the true explanation was discarded, out of 192 in "
        "each row.",
    )
    rows = [["Measurement errors", "Exchange events", "Assume independence"]]
    for k, t in [
        ("iid", "Independent Gaussian"),
        ("ar", "Correlated Gaussian"),
        ("heavy", "Heavy tails"),
        ("nonstationary", "Changing over time"),
        ("violation", "Changing with exposure"),
    ]:
        d = doc["exchange"]["noise"][k]
        m = d["controls"]["diagonal"]["outcome"]["matrix"]
        rows.append([t, d["primary"]["false"]["k"], m[0][1] + m[0][2] + m[1][2]])
    p.table(
        181,
        [215, 137, 176],
        rows,
        step=24,
        highlights={(2, 1): TEAL, (2, 2): RUST, (5, 1): RUST},
    )
    p.para(
        348,
        "In the first four conditions the errors of matched events can be "
        "exchanged as complete trajectories. This kept the truth in 758 of 768 "
        "records, compared with 619 under the independence calculation. It found "
        "328 of 512 real effects, versus 425 under the less reliable rule.",
    )
    p.note(
        400,
        "A change in the instrument can mimic a change in the science",
        "When exposure changed the error distribution but preserved its variance, "
        "the exchange rule challenged 13 of 64 correct prohibitions. Its "
        "guarantee no longer applies.",
        warn=True,
        rows=2,
    )
    p.section(507, "Two routes to a protected decision")
    p.para(
        529,
        "1. With known Gaussian covariance, compare matched current levels and "
        "matched return histories. Use independent reference draws and rank by "
        "the predictive likelihoods of the fitted equations. Limit exclusions of "
        "no effect overall and memory claims within each current comparison.",
        ink=NAVY,
    )
    p.para(
        588,
        "2. With interchangeable measurement errors, swap complete events within "
        "groups. Check memory only where current inputs agree. A conditional "
        "change in error law can invalidate this step.",
        ink=NAVY,
    )
    p.note(
        635,
        "One input and one output per assessment",
        "Either rule limits the probability of any false exclusion across the "
        "five readings to 2.5% under its assumptions. The first rule also budgets "
        "2.5% for a false family warning when the true mean lies in the supplied "
        "span. Additional inputs, outputs or repeated assessments require joint "
        "error control.",
        rows=4,
    )
    p.end()


def lessons(p, doc):
    p.start(
        4,
        "Power and calibration",
        "Fitted equations help, with limits",
        "In 3,600 controlled simulations with the right equations and observation "
        "law, the fitted predictions detected nearly twice as many effects as a "
        "test using only the size of the differences. All three tests used the "
        "same error budget.",
    )
    p.table(
        181,
        [189, 118, 119, 102],
        [
            ["Selection rule", "Effects / 2,400", "Memory / 1,200", "Errors / 3,600"],
            ["Contrast energy alone", "1,040", "74", "45"],
            ["Fitted, no memory bonus", "2,009", "351", "52"],
            ["Fitted, joint allocation", "2,004", "358", "54"],
        ],
        step=24,
        highlights={(3, 1): TEAL, (3, 2): TEAL},
    )
    p.para(
        298,
        "Errors count exclusions of the true class. The bonus gives extra weight "
        "to evidence for memory. We could not establish an improvement from this "
        "extra weight.",
        rows=2,
    )
    p.section(352, "Where confidence broke down")
    p.para(
        374,
        "With effects ten times weaker than the fitted prior anticipated, just 95 "
        "of 2,400 effects were detected. Even an ideal test given each true "
        "direction had an average power limit of 7.97% using these comparisons. "
        "Of 984 raw predictions with at least 95% confidence, 618 were wrong.",
    )
    p.para(
        430,
        "A separate simulation varied the assumed coefficient scale. At a true "
        "scale of 0.1, these rules chose the smallest set carrying at least 95% "
        "posterior mass under each stated assumption.",
        rows=2,
    )
    methods = doc["prior"]["weak"]
    rows = [["Scale assumption", "Truth lost", "Set narrowed", "Single answer"]]
    for key, title in [
        ("unit", "Assume 1"),
        ("mixture", "Average over 17 scales"),
        ("robust", "Allow any prior from 0.1 to 1"),
    ]:
        z = methods[key]
        rows.append(
            [title, *[f"{z[q]['k']:,}" for q in ("excluded", "narrow", "singleton")]]
        )
    p.table(
        462, [202, 95, 110, 121], rows, step=22, highlights={(1, 1): RUST, (3, 2): TEAL}
    )
    p.para(
        572,
        "Each row uses the same 3,600 systems. Protecting against an uncertain "
        "prior was costly. It kept all three classes open in 3,599 cases. Its "
        "guarantee averages over systems drawn under an allowed prior.",
        rows=2,
    )
    p.section(624, "What this means for the frozen study")
    p.note(
        637,
        "Keep scientific uncertainty separate from the decision to forecast",
        "Across 28 training variants, 24 of 72 input and output pairs had a "
        "matched comparison. Just 12 had enough whole-event assignments to "
        "attempt a memory claim at 2.5%. None supplied a measurement law for "
        "model probabilities. The forecast pipeline stays fixed. Official test "
        "outcomes remain sealed.",
        rows=4,
    )
    p.end()


def render(folder: Path) -> bytes:
    """Render from a verified, immutable study. No official outcomes are read."""
    from reportlab.pdfgen.canvas import Canvas

    doc, cases = read(folder)
    stream = io.BytesIO()
    c = Canvas(stream, pagesize=(WIDTH, HEIGHT), invariant=1, pageCompression=1)
    c.setTitle("What can a trajectory rule out?")
    c.setAuthor("Autoformalism • Phase C")
    c.setSubject("Specification assessment • Evidence " + EVIDENCE)
    p = Page(c)
    first(p, doc)
    paired(p, cases)
    transfer(p, doc)
    lessons(p, doc)
    c.save()
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = render(args.folder)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.is_symlink():
        raise ValueError("Linked output")
    if not args.out.exists():
        with args.out.open("xb") as stream:
            stream.write(raw)
    if args.out.read_bytes() != raw:
        raise ValueError("Different brief at destination")
    print(hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
