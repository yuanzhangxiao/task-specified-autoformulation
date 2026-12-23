"""Produce the six-page paper brief with ReportLab from the verified exports."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

from scripts.ordered_assessment.brief import (
    BOLD,
    HEIGHT,
    LEFT,
    LIGHT,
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

PAPER = "19b04dcdcb7c399c74916bc2b4e91fbf46620569135be737b9c67a7afe09dffa"


class Sheet(Page):
    """Positions are in points from the upper left corner of the page."""

    def __init__(self, canvas, folder):
        super().__init__(canvas)
        self.folder = folder

    def heading(self, n, section, title, lead):
        self.box(0, 0, WIDTH, 5, TEAL)
        self.text(LEFT, 32, "AUTOFORMALISM    /    PHASE C", 9, BOLD, TEAL)
        self.text(
            RIGHT, 32, "PAPER BRIEF     /     23 DEC 2026", 8.7, BOLD, SOFT, right=True
        )
        self.line(LEFT, 44, RIGHT, 44)
        self.text(LEFT, 67, f"0{n}     {section.upper()}", 9.3, BOLD, TEAL)
        self.text(LEFT, 99, title, 25, SERIF, NAVY, width=528)
        self.para(122, lead, size=11.4, step=15, ink=NAVY)
        self.line(LEFT, 747, RIGHT, 747)
        self.text(
            LEFT,
            766,
            "Research notes    /    Frozen forecasts and separate controlled studies",
            9,
            REG,
            SOFT,
        )
        self.text(RIGHT, 766, f"{n}   /   6", 9, BOLD, TEAL, right=True)
        self.c.bookmarkPage(str(n))
        self.c.addOutlineEntry(section, str(n), level=0)

    def chart(self, name, top):
        from reportlab.lib.utils import ImageReader

        graphic = ImageReader(str(self.folder / (name + ".png")))
        w, h = graphic.getSize()
        self.c.drawImage(
            graphic, LEFT, HEIGHT - top - 528 * h / w, width=528, height=528 * h / w
        )

    def block(self, y, title, content, rows=3):
        self.text(LEFT, y, title, 12.3, BOLD, NAVY, width=528)
        self.para(y + 18, content, size=10.6, step=14.1, rows=rows)


def headline(p, f):
    p.heading(
        1,
        "The paper in one page",
        "Can a fitted model challenge its assumptions?",
        "Scientific requirements narrow the search for differential equations. "
        "Those equations can then help "
        "identify a measurement pattern that would contradict a requirement. Each "
        "direction needs its own evidence.",
    )
    p.block(
        182,
        "01    Construct and revise an equation graph",
        "The algorithm checks proposed dependencies against the task and training "
        "trajectories. "
        "It ranks changes that can address errors left after refitting and "
        "protects responses it already gets right. "
        "The primary run starts from reviewed formal tasks and uses no language model.",
    )
    p.block(
        257,
        "02    Test what a hypothesis implies for observations",
        "A fitted model helps choose which differences to look for. A calibrated "
        "test decides which "
        "behaviors the data rule out. In a separate blind study, this challenged "
        "75 of 96 incorrect bans "
        "on input effects. It left multiple explanations in 128 of 144 cases.",
    )
    p.section(343, "03    Report every forecast, including the failures")
    groups = f["counts"]["groups"]["family"]

    def fraction(t):
        return f"{t[0]}/{t[1]}" if t[1] else "—"

    cells = [["Task group", "Events", "Validation", "Test", "Features", "Responses"]]
    for k, label in (
        ("T1", "T1"),
        ("T2", "T2"),
        ("CSTR", "CSTR"),
        ("Alien", "Alien device"),
        ("Basin", "Basins"),
    ):
        r = groups[k]
        cells.append(
            [
                label,
                r["events"],
                f"{r['validation']:.6f}",
                f"{r['test']:.6f}",
                fraction(r["feature"]),
                fraction(r["response"]),
            ]
        )
    cells.append(
        [
            "All groups",
            168,
            f"{f['means']['validation']:.6f}",
            f"{f['means']['test']:.6f}",
            "720/944",
            "209/240",
        ]
    )
    p.table(
        360,
        [115, 61, 87, 78, 90, 97],
        cells,
        step=21,
        highlights={(6, i): TEAL for i in range(6)},
    )
    p.para(
        526,
        "Lower NMSE is better. Errors use training variance. Average first over "
        "time, then targets, "
        "events and presentations. The 108 validation and 168 test forecasts use "
        "different schedules. "
        "Final columns count complete test features and response checks. CSTR had "
        "no eligible pairs.",
        size=9.9,
        step=13.5,
        rows=3,
    )
    p.text(LEFT, 592, "Share of total test loss", 11, BOLD)
    s = f["counts"]["largest_four_share"]
    p.box(LEFT, 603, 528, 12, LIGHT)
    p.box(LEFT, 603, 528 * s, 12, RUST)
    p.text(
        LEFT, 631, f"{s:.1%}    Two fast inputs, each presented twice", 10, BOLD, RUST
    )
    p.text(RIGHT, 631, "Other 164 forecasts", 9.6, REG, SOFT, right=True)
    p.note(
        651,
        "All 168 forecasts used their selected model",
        "Median event NMSE was 0.00430. Weighting the 16 numerical panels equally "
        "gave 0.06453. "
        "The 28 presentations share data. Results cover new schedules on familiar "
        "systems, including "
        "24 basin events designed after validation and fixed before generating "
        "their outcomes.",
    )
    p.end()


def search(p, r):
    p.heading(
        2,
        "Construction and revision",
        "Which change improved the forecasts?",
        "Adding equation terms reduced mean validation error by 10.05% compared "
        "with a longer refit "
        "of the existing equations. This comparison used similar numbers of "
        "optimizer evaluations after construction.",
    )
    data = [["Validation policy", "Evaluations", "Mean NMSE", "Features", "Responses"]]
    for key, title in [
        ("parent", "Constructed parent"),
        ("refit", "Refit fixed equations"),
        ("equations", "Expand equations"),
        ("frozen", "Full frozen procedure"),
    ]:
        v = r["validation"][key]
        data.append(
            [
                title,
                f"{int(v['calls']):,}",
                f"{float(v['nmse']):.6f}",
                f"{v['feature_passed']}/574",
                f"{v['contrast_passed']}/108",
            ]
        )
    p.table(
        167,
        [176, 85, 93, 77, 97],
        data,
        step=21,
        highlights={(3, 2): TEAL, (2, 2): TEAL},
    )
    p.para(
        288,
        "All policies share the fitted parent. Calls exclude initial construction, "
        "screening and other work. "
        "Expansion improved 11 presentations materially and tied on 17. Detailed "
        "controls followed primary "
        "validation. Only the frozen procedure went to test.",
        size=9.9,
        step=13,
        rows=3,
    )
    p.block(
        344,
        "Early screening saved work on the same finite graph menus",
        "Checking public requirements and trajectory contradictions first avoided "
        "130 of 508 fits. Both orders "
        "admitted the same 368 candidates. CPU time went from 141 to 102 seconds "
        "on 24 presentations. "
        "This measures the cost of that search step.",
    )
    p.section(426, "A required path can still give the wrong response")
    p.chart("insulin", 437)
    p.para(
        629,
        "Canonical T2, named versions. Left compares a held-out infusion to a "
        "meal-only training event. "
        "At minute 37 the measured change was +25.55 pmol/L. Hard predicted +25.24 "
        "and easy -0.19. "
        "The easy task also supplies changing auxiliary histories. This is a "
        "descriptive comparison.",
        size=10.1,
        step=13.6,
        rows=3,
    )
    p.para(
        687,
        "Right shows a held-out large meal. Across T2, 44 of 48 insulin forecasts "
        "passed main peak "
        "timing, but only 3 of 28 eligible patterns met every double-peak "
        "criterion. Two visible peaks "
        "can still have an incorrect depth or timing.",
        size=10.2,
        step=13.7,
        ink=NAVY,
    )
    p.end()


def assessment(p, r):
    p.heading(
        3,
        "Theoretical contribution",
        "Which explanations can the data exclude?",
        "Fit equations on one set of interventions. On independent events, vary "
        "one input with other histories "
        "and starting conditions matched. A response after that input returns to "
        "its original level can demonstrate memory.",
    )
    p.block(
        179,
        "Use the fitted model to rank evidence",
        "Predictive likelihood ratios emphasize patterns expected under a current "
        "effect or a history effect. "
        "A rank test limits how many outcomes can reject no effect and, within "
        "each row of its simulated table, "
        "how many can also reject a current-only response.",
    )
    p.block(
        256,
        "Use a calibrated decision to retain alternatives",
        "For one prespecified input and target, the probability of excluding the "
        "true behavior is at most 2.5% "
        "under the matched design and stated error assumptions. The same set "
        "supports five readings of a "
        "requirement. Several pairs need a shared error budget.",
    )
    p.section(341, "Blind comparison on 144 cases in 126 design blocks")
    data = [["Procedure", "Effects / 96", "History / 48", "Truth lost / 144"]]
    for k, desc in [
        ("energy", "Size of differences alone"),
        ("ordinary", "Fitted ranking"),
        ("ordered", "Fitted with history bonus"),
        ("posterior", "95% posterior threshold"),
    ]:
        d = r["blind"][k]
        data.append([desc, d["effects"], d["memory"], d["truth_lost"]])
    p.table(
        357,
        [205, 95, 101, 127],
        data,
        step=22,
        highlights={(3, 1): TEAL, (3, 2): TEAL, (3, 3): TEAL, (4, 3): RUST},
    )
    p.para(
        487,
        "Of 48 valid no-effect bans, none was challenged by the ordered rule. One "
        "current-only system "
        "was incorrectly judged to require memory. Of the 16 unique answers, 15 "
        "were correct. The extra "
        "history weight gave no incremental gain here.",
        size=10.3,
        step=14,
    )
    p.block(
        553,
        "Where optimality applies",
        "The allocation maximizes expected correct exclusions under the assumed "
        "mixture and table limits. "
        "With both contrast blocks, exact ranking and symmetric ties, 400 rows "
        "retain at least 82.23% of "
        "the ideal conditional reward. This says nothing about power on a "
        "particular system.",
    )
    p.note(
        640,
        "What happens when the error assumptions fail?",
        "The Gaussian procedure requires a known error law. A separate permutation "
        "test allows "
        "exchangeable whole-event errors. It lost the truth in 10 of 768 such "
        "cases and 22 of 192 "
        "cases designed to violate that symmetry. Neither procedure identifies a "
        "unique internal path.",
        True,
    )
    p.end()


def device(p, d):
    p.heading(
        4,
        "The hard device",
        "Two fast inputs, two opposite failures",
        "The fastest sustained training sine had period 8. The new sine kept the "
        "same amplitude but had period 5. "
        "The accelerating wave crossed period 8 at time 30. Its amplitude also "
        "changed.",
    )
    p.chart("fast-inputs", 158)
    p.para(
        458,
        "The hard task supplies the command and the initial output. The easy task "
        "also supplies two sensor "
        "histories and fits different equations. Shading marks two recoveries and "
        "the last third of the sweep.",
        size=9.8,
        step=13.5,
        rows=2,
    )
    rows = [["Input", "Hard NMSE", "Easy NMSE", "Max. absolute error"]]
    for k, label in [
        ("test_fast_frequency", "Period 5"),
        ("test_unseen_chirp", "Period 20 to 5"),
        ("test_amplitude_extrapolation", "Larger pulse"),
    ]:
        r = d["events"][k]
        rows.append(
            [
                label,
                f"{r['nmse']:.5f}",
                f"{r['other_nmse']:.5f}",
                f"{r['max_error']:.2f}",
            ]
        )
    p.table(
        491,
        [183, 100, 106, 139],
        rows,
        step=20,
        highlights={(1, 1): RUST, (2, 1): RUST},
    )
    p.block(
        598,
        "A    The device recovered twice. The hard model stayed low.",
        "From time 20 to 25 the output rose from -6.63 to -0.08. The forecast fell "
        "from -8.75 to -9.48. "
        "In the final third, the standard deviation of the observed output was "
        "3.93 versus 0.12 predicted.",
    )
    p.block(
        670,
        "B    The output fell sharply after the forecast had nearly matched.",
        "At time 40 the device measured 0.37 and the model predicted 0.34. At time "
        "55 they were -9.23 "
        "and +3.87. The final third accounted for 97% of this event's squared "
        "error. A second integrator "
        "reproduced both fast forecasts within one billionth of a training "
        "standard deviation.",
    )
    p.end()


def hidden(p, d):
    p.heading(
        5,
        "A check on the fitted dynamics",
        "Similar internal states, opposite outcomes",
        "We reconstructed the three hidden states of the frozen model. An output "
        "equation that sees only "
        "these states and a constant decay has limited ability to distinguish "
        "histories the model treats as similar.",
    )
    p.chart("matched-windows", 157)
    p.para(
        421,
        "A compares times 50-55 and 55-60. Each hidden state nearly repeats. B "
        "compares times "
        "45-50 in the test sweep with 53.2-58.2 in the training sweep. Each lower "
        "trace starts at zero "
        "to show change from the start of its own window.",
        size=10,
        step=13.5,
        rows=3,
    )
    c = d["events"]["test_fast_frequency"]["cycles"]
    r = next(x for x in d["matched_chirp"] if x["start"] == 45)
    p.block(
        484,
        "On the fast sine the model treats two cycles as nearly identical",
        f"Across {c['stage_pairs']:,} corresponding solver stages, the largest "
        "distance between model states "
        f"was {c['max_state_distance']:.6f}. The measured output rose 2.02 and then "
        "fell 5.06. "
        "Even changing the decay leaves at least one endpoint error of about 1.77 "
        "under the sensitivity limit below.",
    )
    p.block(
        561,
        "The accelerating wave resembles the wrong training behavior",
        "We matched each window to training by hidden states alone. In B, the "
        "average contribution needed "
        f"from the states differs by {r['drive_gap']:.2f}. At the fitted decay, a "
        "comparably sensitive output "
        f"law allows at most {r['drive_gap_limit']:.2f}. At least one of the four "
        "endpoint errors must reach about 1.67.",
    )
    p.note(
        642,
        "These are conditional bounds from an analysis after scoring",
        "They hold on the fixed numerical state paths for a time-independent "
        "function of those states with "
        "sensitivity no larger than the fitted bound (4.012 in these coordinates). "
        "A new hidden equation or different output "
        "structure could change the conclusion. The minimum number of states "
        "remains unknown.",
    )
    p.end()


def next_steps(p, f):
    p.heading(
        6,
        "Experiments that would change the claims",
        "Two experiments take priority",
        "Keep the registered method and all its test errors intact. Spend the next "
        "experimental budget on "
        "the link between construction and statistical assessment, then on a fair "
        "comparison with other methods.",
    )
    p.block(
        177,
        "1    Assess a requirement with models from the actual search",
        "The blind study used a small, separate bank of fitted alternatives. The "
        "forecast suite supplied no "
        "measurement law. All 28 scientific judgments remained unresolved. Only 12 "
        "of 40 distinct input-target "
        "queries had an exact training comparison, even before reserving events "
        "for fitting.",
    )
    p.para(
        242,
        "Choose a query before fitting. Keep alternatives that disagree with the "
        "queried restriction. "
        "Fit on training events. Freeze the models, then use independent "
        "intervention pairs with matched starts, "
        "returning pulses and a known error law. Compare automatic construction, "
        "the smaller fitted bank "
        "and a test based only on difference size. Report false exclusions, power "
        "and unresolved cases.",
        size=10.4,
        step=14,
        rows=4,
        ink=NAVY,
    )
    p.block(
        326,
        "2    Compare methods on identical information and interventions",
        "The 19 archived development plan files cover nine exact prompts. Even "
        "accepting any other description "
        "of those numerical panels leaves seven panels unrepresented, including "
        "the hard device, all four "
        "perturbed T1 and T2 panels, and two noisy basins.",
    )
    o = f["overlap"]
    p.box(LEFT, 390, 528, 61, LIGHT)
    p.text(LEFT + 11, 430, f"{o['outside_share']:.1%}", 24, BOLD, RUST)
    p.para(
        410,
        "of the frozen method's total test loss came from those missing panels. "
        "This measures the coverage gap. There is no matched external score in "
        "this test packet.",
        x=LEFT + 110,
        width=404,
        rows=3,
        size=10.3,
        step=13.5,
        ink=NAVY,
    )
    p.para(
        476,
        "Lock at least one sparse equation method and one latent dynamical model. "
        "Include a control "
        "that receives the same scientific information. Match training access, "
        "auxiliary signals, starts, "
        "rollout rules, budgets and scoring. Retain failures. Use fresh outcomes "
        "for a prospective comparison.",
        size=10.4,
        step=14,
        rows=4,
        ink=NAVY,
    )
    p.block(
        547,
        "If the paper claims transfer to unfamiliar dynamics",
        "Freeze the available equation families before an independent group "
        "supplies new systems. "
        "Count unsupported tasks. To diagnose the device, independently vary "
        "speed, amplitude, recent "
        "history and exposure to fast training events on fresh schedules.",
    )
    p.note(
        634,
        "Where to stop",
        "The current evidence supports bounded search, useful equation revision "
        "and calibrated checks on "
        "specific observable implications. More tuning on these test schedules "
        "cannot establish recovery "
        "of physical hidden states, superiority over baselines or generality "
        "across arbitrary domains.",
    )
    p.end()


def render(folder: Path, destination: Path):
    from reportlab.pdfgen import canvas

    rec = json.loads((folder / "paper.json").read_bytes())
    if (
        rec.pop("artifact_sha256") != PAPER
        or hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest() != PAPER
    ):
        raise ValueError("Unverified table")
    files = json.loads((folder / "sources.json").read_bytes())["files"]
    for name in ("fast-inputs.png", "matched-windows.png", "insulin.png"):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != files[name]:
            raise ValueError("Changed illustration")
    output = io.BytesIO()
    c = canvas.Canvas(output, pagesize=(WIDTH, HEIGHT), invariant=1, pageCompression=1)
    c.setTitle(
        "Autoformalism | Forecasts, specification assessment and remaining experiments"
    )
    c.setAuthor("Autoformalism research team")
    p = Sheet(c, folder)
    headline(p, rec["forecast"])
    search(p, rec["controls"])
    assessment(p, rec["assessment"])
    device(p, rec["device"])
    hidden(p, rec["device"])
    next_steps(p, rec["forecast"])
    c.save()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(output.getvalue())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    render(args.folder, args.output)


if __name__ == "__main__":
    main()
