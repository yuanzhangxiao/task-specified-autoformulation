"""Render a self-contained, script-free research report from sealed summaries."""

from __future__ import annotations

import argparse
import csv
from html import escape
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.shape_screen.review import summary

from . import audit, curves, figures, metrics, pages, specificity, supplement
from .pages import (
    cards,
    controls,
    counts,
    details,
    figure,
    names,
    num,
    paired,
    signed,
    table,
)


def load(root: Path, kind: str):
    data, cfg = summary(root / "audit", kind)
    code = {
        f.name: content_hash(f.read_text())
        for f in (Path(audit.__file__), Path(metrics.__file__))
    }
    if (
        data["receipts"] != cfg
        or sealed_read(root / "audit" / kind / "plan.json")["code"] != code
    ):
        raise ValueError("Stale report inputs")
    return data


def matching(root: Path, study: dict) -> dict:
    """Require the scored choices and reassignment experiment to agree."""
    rows, cfg = summary(root, "specificity")
    exchange, case = summary(root, "exchange")
    if (
        cfg["scores"] != study["receipts"]["fresh"]
        or cfg["exchange"] != exchange["artifact_sha256"]
        or case["selection"] != study["receipts"]["choices"]
        or sealed_read(root / "specificity" / "plan.json")["code"]
        != specificity.identity()
    ):
        raise ValueError("Reassignment study uses different proposals or data")
    return rows


def reassignment_report(experiment: dict) -> str:
    """Describe the question addressed by exchanging entire sets of suggestions."""
    rows = []
    for label, policy in (("Wide", "combined"), ("Starter", "proposed")):
        for arm in ("catalog", "surface", "difference"):
            record = experiment["rows"][f"{arm}_{policy}"]
            counts_better = sum(z < -metrics.TIE for z in record["differences"])
            rows.append(
                [
                    label,
                    figures.NAMES.get(arm, "Surface minus catalog"),
                    num(record["own"]),
                    num(record["others"]),
                    signed(record["delta"]),
                    f"{counts_better} / {len(record['differences'])}",
                    num(record["random_mean"]),
                    num(record["random_sd"]),
                ]
            )
    return (
        """<h3>Does a suggestion work best for the equation it came from?</h3>
    <p>We took each set of suggestions and fitted it separately on all 12
    equations. We kept each recipient's inputs, training observations and
    fitting budget. Only the proposed formulas crossed over. We compared
    each equation's own suggestions with the average of the other 11 sets
    in the same draw. Nobody selected the best donor.</p>"""
        + table(
            [
                "Library",
                "Prompt",
                "Own",
                "Other 11",
                "Own minus others",
                "Own lower",
                "Random mean",
                "Random SD",
            ],
            rows,
        )
        + """<p class="small">A negative difference favors giving each equation
    its own suggestions. On the third row of each block, a negative difference
    means that showing the joint effect improved this advantage over the
    catalog. The last two columns give the exact mean and standard deviation
    under random permutations of the 12 suggestion sets, after averaging
    across draws. They describe these equations only.</p>"""
    )


def write_assignments(path: Path, study: dict, experiment: dict) -> None:
    """Export all 12 by 12 average losses per method and the paired contrasts."""
    with path.open("w", newline="") as stream:
        csvout = csv.writer(stream)
        csvout.writerow(["recipient", "source", "same", "method", "mean_fresh"])
        laws = [e["truth"] for e in study["cases"]]
        for key, record in experiment["rows"].items():
            for x, row in zip(laws, record["matrix"], strict=True):
                for y, value in zip(laws, row, strict=True):
                    csvout.writerow([x, y, x == y, key, value])


def proposals(p: dict) -> str:
    rows = []
    for case in p["cases"]:
        for sample in case["rows"]:
            for arm in ("catalog", "surface"):
                s = sample["ideas"][arm]
                choice = sample["arms"][arm + "_combined"]["exhaustive"]
                selected = [
                    f"{t['family']} on {', '.join(t['arguments'])}, scale {t['scale']}"
                    for t in choice["terms"]
                ]
                rows.append(
                    [
                        escape(case["truth"]),
                        sample["seed"],
                        figures.NAMES[arm],
                        names(s["forms"]),
                        "Yes" if s["match"]["match"] else "No",
                        names(selected) if selected else "Parent",
                        num(choice["fresh"]),
                    ]
                )
    return details(
        "All proposals, selected terms and independent scores",
        table(
            [
                "Hidden shape",
                "Seed",
                "Prompt",
                "Valid proposals",
                "Shape match",
                "Retained in wide search",
                "Fresh NMSE",
            ],
            rows,
        ),
    )


def transfer_tables(t: dict) -> str:
    m = t["metrics"]["exhaustive"]
    data = m["methods"]
    main = m["contrasts"]["surface_combined/catalog_combined"]
    items = cards(
        [
            (counts(main["counts"]), "surface lower / tied / higher, against catalog"),
            (f"{main['relative_mean']:+.1%}", "change in mean fresh NMSE"),
            (
                str(m["hits"]["surface"]["draws"]) + " / 36",
                "surface proposals matching the hidden form",
            ),
        ]
    )
    records = []
    for k in (
        "small",
        "three_shapes",
        "catalog_proposed",
        "surface_proposed",
        "wide",
        "catalog_combined",
        "surface_combined",
        "reassigned_combined",
    ):
        r = data[k]
        records.append(
            [
                pages.METHOD[k],
                num(r["training"]),
                num(r["mean"]),
                num(r["median"]),
                num(t["metrics"]["greedy"]["methods"][k]["mean"]),
                f"{r['supports']:,}",
            ]
        )
    items += table(
        ["Search", "Training", "New · mean", "New · median", "Greedy · new", "Subsets"],
        records,
    )
    items += """<p class="small">We add up to three terms and refit the affine
    gains. The primary solver exhausts allowed subsets. Greedy adds one term at
    a time. The number of subsets depends on argument counts and overlap.
    The transfer experiment uses a fixed decay and input-only changes, so
    fitting is linear in coefficients. The solver checks its projection
    against full ODE rollouts.</p>"""
    items += paired(
        m["contrasts"],
        [
            "surface_combined/catalog_combined",
            "surface_combined/reassigned_combined",
            "surface_combined/wide",
            "catalog_combined/wide",
            "surface_proposed/catalog_proposed",
            "surface_proposed/reassigned_proposed",
        ],
    )
    items += f"""<p>The comparison uses the same seed within each prompt pair.
    Mean differences by draw were {", ".join(f"{v:+.5g}" for v in main["per_round"])}.
    Removing each equation in turn gives mean differences from
    {main["omit_one_range"][0]:+.5g} to {main["omit_one_range"][1]:+.5g}.
    The surface prompt had lower error on all three draws for
    {main["all_rounds_better"]} equations and higher error on all three for
    {main["all_rounds_worse"]}. These are sensitivity checks.</p>"""
    rows = []
    for i, case in enumerate(t["cases"]):
        before = data["catalog_combined"]["cases"][i]
        after = data["surface_combined"]["cases"][i]
        hits = m["hits"]
        rows.append(
            [
                f"<code>{escape(case['truth'])}</code>",
                num(data["wide"]["cases"][i]),
                num(before),
                num(after),
                signed(after - before),
                f"{hits['catalog']['per_law'][i]} / {hits['surface']['per_law'][i]}",
                num(case["oracle"]["fresh"]),
            ]
        )
    items += table(
        [
            "Withheld shape",
            "Wide",
            "Wide + catalog",
            "Wide + surface",
            "Surface minus catalog",
            "Matches · catalog / surface",
            "Supplied truth",
        ],
        rows,
    )
    items += f"""<p>In {m["hits"]["catalog"]["draws"]} of 36 catalog calls and
    {m["hits"]["surface"]["draws"]} of 36 surface calls, at least one
    suggestion could reproduce the missing shape up to a gain on 192 independent
    input pairs. The relative tolerance was 10⁻¹⁰. Agreement here is numerical.
    Supplying the actual shape in a separate control, with all gains estimated
    from training events, gave a maximum fresh NMSE of {num(m["worst_oracle"])}.</p>"""
    return (
        items
        + proposals(t)
        + details(
            "Anonymous requests for every equation",
            "".join(details(v["truth"], pages.prompts(v)) for v in t["cases"]),
        )
    )


def section(number, label, title, body):
    return (
        f'<section id="{label}"><small>Study {number}</small>'
        f"<h2>{title}</h2>{body}</section>"
    )


def render(
    p: dict,
    output: Path,
    t: dict | None = None,
    brief: str = "",
    assignments: dict | None = None,
    traces: list[dict] | None = None,
    original: list[dict] | None = None,
    extra: list[tuple[str, str, str]] | None = None,
) -> str:
    """Build one browsable report without external assets or embedded scripts."""
    cases = p["cases"]
    comparisons = p["scalar"]["contrasts"]
    new = comparisons["surface_combined/wide"]
    curves = [
        (c["name"].capitalize(), c["evidence"])
        for c in cases.values()
        if c["group"] == "control" and c["evidence"]["status"] == "estimated"
    ]
    figures.style()
    figures.profile(curves, output / "evidence.png")
    figures.scalar(p, output / "training.png")
    navigation = [
        ("original", "Original comparison"),
        ("messages", "What 20B saw"),
        ("scalar", "Scalar fits"),
        ("control", "Four simulations"),
        ("coupled", "Coupled rates"),
    ]
    if t:
        navigation.append(("transfer", "Twelve hidden laws"))
    navigation.extend((key, heading) for key, heading, _ in extra or [])
    navigation.append(("details", "Prompts and equations"))
    nav = "".join(f'<a href="#{k}">{v}</a>' for k, v in navigation)
    intro = (
        escape(brief)
        if brief
        else (
            "Across 11 variants, adding suggestions based on rate surfaces to the wide "
            f"library gave lower error on {new['counts'][0]}, numerical ties on "
            f"{new['counts'][1]} and higher error on {new['counts'][2]}."
        )
    )
    header = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Communicating missing dependencies to GPT-OSS-20B</title>
    <style>{pages.STYLES.read_text()}</style></head><body>
    <header><div class="eyebrow">Autoformalism · equation family study</div>
    <h1>Can 20B infer which mathematical dependence is missing?</h1>
    <p class="lead">{intro}</p>
    <p>All benchmark scores use training events. Only the simulations have
    independent schedule scores. No benchmark validation or test data entered
    these experiments.</p><nav>{nav}</nav></header><main>"""
    body = section(
        "01",
        "original",
        "What counts as a win?",
        pages.text_treatment(p)
        + (pages.disagreement(original, output) if original else ""),
    )
    body += section(
        "02",
        "messages",
        "What did we tell 20B?",
        """
    <ol><li><b>Original.</b> Show the parent equations, task, and average training
    errors in separate ranges of each argument.</li>
    <li><b>Catalog.</b> Add the ten available shapes. Ask for three different
    formulas beyond what is already expressible.</li>
    <li><b>Scores.</b> Also show how strongly a small change to the rate using
    one argument or a pair would reduce the unexplained trajectory error.</li>
    <li><b>Surface.</b> Also show the estimated missing rate over occupied
    input combinations, with counts and evidence of stability across events.</li></ol>
    <p>The task and model are identical across conditions. 20B proposes H(X,Y).
    The algorithm chooses arguments and scale, then fits a shared gain multiplying
    H(X,Y) minus H(0,0). A valid expression can duplicate an existing family.
    Invalid replies still count. Generation uses a constrained grammar of
    eight operations or fewer.</p>"""
        + figure(
            output / "evidence.png",
            "Three control systems. Top bars show signed alignment. The grids "
            "show an inferred rate correction on the two tanh-compressed coordinates. "
            "Green is positive, rust negative and gray unsampled. The names "
            "and true equations were hidden from the proposer.",
        )
        + """<p>For example, the product control and attenuation control call for
    different changes. In the first, the sign switches when either input changes
    sign. In the second, the second input acts almost symmetrically. The
    attenuation and oscillation controls look similar even in these summaries.
    Both illustrate why strong evidence for an interaction may still leave its
    analytic form unresolved.</p>
    <p class="small">The score is the cosine between the weighted post-start
    errors and the change in the rollout from an infinitesimal rate adjustment.
    After projecting away refittable gain effects, its square measures recoverable
    loss in the one-term linear approximation. The surface fits powers through
    degree five to the same local problem. Its stability calculation omits
    one event at a time while holding the parent and projection fixed.</p>"""
        + pages.communication(p)
        + """<p class="small">Each row covers 11 variants,
    four simulations and two coupled cases. The original replies were cached.
    All use seed 100, temperature 0.2 and up to 3,584 completion tokens.
    The two richer prompts for the linear control were identical because
    almost no error remained. Their replies differed despite the matching
    seeds. Interpret single replies cautiously.</p>""",
    )
    body += section(
        "03",
        "scalar",
        "Does better evidence lower the training error?",
        """<p>The starter library contains X and XY. Three fixed additions give
        sine, hyperbolic tangent and a Gaussian shape. The wide library has ten
        forms including interactions. Every search gets up to three edits, two
        fitting starts per edit and 100 evaluations per start. Each proposal
        starts from the same fitted parent. Without usable formulas it keeps
        that parent. A larger library can change early choices and lead to a
        worse final fit.</p>"""
        + figure(
            output / "training.png",
            "Percent change relative to the indicated reference. "
            "Points left of zero mean lower error. Each row is one variant.",
        )
        + paired(
            comparisons,
            [
                "surface_proposed/three_shapes",
                "catalog_proposed/three_shapes",
                "scores_proposed/three_shapes",
                "surface_combined/wide",
                "scores_combined/wide",
                "catalog_combined/wide",
                "surface_combined/catalog_combined",
                "surface_proposed/catalog_proposed",
            ],
        )
        + pages.examples(p, "scalar")
        + pages.scalar_tables(p),
    )
    body += section(
        "04",
        "control",
        "Do the proposed terms predict new schedules?",
        """<p>These are post-start NMSEs on six new simulated schedules after
      fitting on ten. The four controls use the same affine parent. The
      hidden additions are zero, a product, X/(1+Y²) and sin(X) exp(-Y²),
      respectively, up to scaling and a gain. The pilot allows the output
      itself to be an argument. This can introduce feedback.</p>"""
        + controls(p)
        + pages.examples(p, "control"),
    )
    body += section(
        "05",
        "coupled",
        "Can a change preserve an intervention response?",
        """<p>The algorithm chose a coupled rate from training evidence. It held
      existing gains fixed and compared one- and two-term changes using the
      same response protections and nonlinear checks. These trials test
      eligibility for a later refit. Their scores stay separate from the scalar
      comparison.</p>"""
        + pages.protected(p),
    )
    if t:
        figures.transfer(t, output / "transfer.png")
        example = ""
        if traces:
            figures.rollouts(traces, output / "forecasts.png")
            example = (
                "<h3>What do the differences look like?</h3>"
                + figure(
                    output / "forecasts.png",
                    "The first draw and the first independent input schedule for "
                    "each equation. The plot shows every third observation. "
                    "Scores use all 24 independent schedules and all three draws. "
                    "The curves often overlap.",
                )
                + details(
                    "Fitted equations for these curves",
                    "".join(
                        details(
                            r["law"] + " · seed " + str(r["seed"]),
                            pages.code(r["equations"]),
                        )
                        for r in traces
                    ),
                )
            )
        body += section(
            "06",
            "transfer",
            "Do suggestions transfer to withheld rate laws?",
            """<p>Each of 12 hidden laws combines one of three nonlinear functions with
          one of four ways of combining two inputs. All have the same affine
          background, initial value and decay. Each prompt receives ten training
          events. We fit and seal every choice before generating 24 new schedules.
          We average three paired draws within each equation, then weight each
          equation equally. Each draw uses temperature 0.8. The reassigned control
          moves every set of surface suggestions to the next equation and fits it
          from scratch. These synthetic systems share schedules and have no
          measurement noise.</p>"""
            + figure(
                output / "transfer.png",
                "Each row is a different hidden rate shape. "
                "Lower error lies to the left. Each point averages three draws.",
            )
            + transfer_tables(t)
            + supplement.uptake(
                [trial for case in t["cases"] for trial in case["rows"]],
                {"catalog": "Catalog", "surface": "Surface"},
            )
            + example
            + (reassignment_report(assignments) if assignments else ""),
        )
    for i, (key, heading, fragment) in enumerate(extra or [], start=7):
        body += section(f"{i:02d}", key, heading, fragment)
    body += section(
        f"{len(navigation):02d}",
        "details",
        "Prompts, proposals and fitted equations",
        """<p>Open any case to inspect the available evidence, the formulas
       that passed parsing and the selected model. Case names appear only in
       this report. Opaque and named versions can describe the same numerical
       trajectories.</p>"""
        + "".join(pages.case_notes(k, v) for k, v in cases.items()),
    )
    return (
        header
        + body
        + "</main><footer>Study receipts"
        + pages.code(
            {
                "pilot": p["receipts"],
                "transfer": t["receipts"] if t else "separate study",
                "reassignment": (
                    assignments["artifact_sha256"] if assignments else "separate study"
                ),
            }
        )
        + "</footer></body></html>"
    )


def write(root: Path, include_transfer=False, brief="", scales=False, compact=False):
    if (scales or compact) and not include_transfer:
        raise ValueError("Additional diagnostics require the transfer comparison")
    output = root / ("report" if include_transfer else "pilot-report")
    output.mkdir(exist_ok=True)
    data = load(root, "pilot")
    comparison = load(root, "transfer") if include_transfer else None
    assignments = matching(root / "transfer", comparison) if comparison else None
    traces = curves.verify(root / "transfer", comparison) if comparison else None
    original = curves.original(root / "pilot", data)
    extra = []
    if scales:
        extra.append(
            (
                "scale",
                "Fitting the input scale",
                supplement.scales(root, output, comparison),
            )
        )
    if compact:
        extra.append(
            (
                "compact",
                "Compact clues for 20B",
                supplement.briefing(root, output, data),
            )
        )
    html = render(data, output, comparison, brief, assignments, traces, original, extra)
    (output / "REPORT.html").write_text(html)
    with (output / "pilot.csv").open("w", newline="") as stream:
        csvout = csv.writer(stream)
        csvout.writerow(
            ["case", "group", "name", "method", "status", "training", "finer", "fresh"]
        )
        for tag, row in data["cases"].items():
            for k, m in row["arms"].items():
                csvout.writerow(
                    [
                        tag,
                        row["group"],
                        row["name"],
                        k,
                        m.get("status", "scored"),
                        m.get("nmse"),
                        m.get("nmse16"),
                        row.get("fresh", {}).get(k),
                    ]
                )
    if comparison and assignments and traces:
        write_assignments(output / "specificity.csv", comparison, assignments)
        curves.write(output / "forecasts.csv", traces)
        with (output / "schedules.csv").open("w", newline="") as stream:
            csvout = csv.writer(stream)
            csvout.writerow(
                [
                    "law",
                    "round",
                    "seed",
                    "menu",
                    "method",
                    "training",
                    "fresh",
                    "supports",
                ]
            )
            for case in comparison["cases"]:
                for record in case["rows"]:
                    for key, arm in record["arms"].items():
                        for method in ("exhaustive", "greedy"):
                            m = arm[method]
                            csvout.writerow(
                                [
                                    case["truth"],
                                    record["round"],
                                    record["seed"],
                                    key,
                                    method,
                                    m["training"],
                                    m["fresh"],
                                    arm["supports"],
                                ]
                            )
    return output / "REPORT.html"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--include-transfer", action="store_true")
    cli.add_argument("--scales", action="store_true")
    cli.add_argument("--compact", action="store_true")
    cli.add_argument("--brief", default="")
    print(write(**vars(cli.parse_args())))
