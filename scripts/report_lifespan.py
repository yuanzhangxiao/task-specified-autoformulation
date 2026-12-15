"""Validate frozen curves outside development and render a portable review."""

# The report embeds HTML with typographic punctuation and long inline elements.
# ruff: noqa: E501, RUF001
from __future__ import annotations

import argparse
import base64
import csv
import json
import subprocess
import sys
from html import escape
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from scripts import lifespan_validation as validation
from scripts import prompt_20b_transport as api
from scripts.fit_public_age_proposals import _save_once

PANEL = Path("output/cancer-incidence-20261214/final/results.json")
AGES = [f"{i}–{i + 4}" for i in range(0, 85, 5)] + ["85+"]
LABELS = {
    "linear-power": "Collaborators’ model",
    "rate-z-2_1": "Previous three-state model",
    "rate-z-2_1-revision": "Revised three-state",
    "growth-exp-1-revision": "Revised one-state (growth)",
    "growth-exp-1": "One-state (growth)",
    "constant-exp-4": "One-state (constant source)",
    "loss-exp-4": "One-state (loss)",
    "loss-exp-4-revision": "Revised one-state (loss)",
}


def read(path):
    return json.loads(path.read_text())


def validate(root, arms, archive, folder):
    """Check all locks before evaluating any population. Only score primary fits."""
    fits = {}
    for arm in arms:
        home = root / "frozen" / f"{arm}-2"
        current = read(home / "locked.json")
        for kind, field in [("locked", "predicted"), ("split", "split")]:
            saved = read(home / f"{kind}-rates.json")
            if saved != {k: v[field] for k, v in current.items()}:
                raise ValueError("Frozen rates differ")
        if fits.keys() & current.keys():
            raise ValueError("Repeated model name")
        fits.update(current)
    levels = {k: v["predicted"] for k, v in fits.items()}
    split = {k: v["split"] for k, v in fits.items()}
    _save_once(folder / "locked-rates.json", levels)
    _save_once(folder / "split-rates.json", split)
    external = validation.run(levels, archive, folder / "ci5")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.lifespan_seer",
            str(folder / "locked-rates.json"),
            "--split-rates",
            str(folder / "split-rates.json"),
            "--out",
            str(folder / "us"),
            "--snapshot",
            str(root / "us/table-2.7.html"),
        ],
        check=True,
    )
    return fits, external["models"], read(folder / "us/scores.json")


def score_table(head, rows):
    def cells(tags, values):
        return (
            "<tr>"
            + "".join(f"<{tags}>{escape(str(v))}</{tags}>" for v in values)
            + "</tr>"
        )

    return (
        '<div class="scroll"><table>'
        + cells("th", head)
        + "".join(cells("td", r) for r in rows)
        + "</table></div>"
    )


def curves(folder, fits, us, selection):
    """Use split group means on the external panel, keeping the last group open."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    plt.rcParams.update(
        {
            "text.color": "#193746",
            "xtick.color": "#355462",
            "ytick.color": "#355462",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
        }
    )
    fig, axes = plt.subplots(
        2, 3, figsize=(14.4, 7.8), gridspec_kw={"width_ratios": [1.05, 1.35, 1]}
    )
    fig.subplots_adjust(
        left=0.068, right=0.982, top=0.921, bottom=0.17, wspace=0.26, hspace=0.57
    )
    for r, (region, labels, y) in enumerate(
        [
            ("Europe · fit", AGES, next(iter(fits.values()))["observed"]),
            ("US · transfer", us["ages"], us["observed"]),
        ]
    ):
        parts = [
            (0, 5 + r, "Early life"),
            (5 + r, 17 + r, "Adulthood"),
            (14 + r, 18 + r, "Late life"),
        ]
        for ax, (i, j, title) in zip(axes[r], parts, strict=True):
            ax.set_title(
                f"{region}   /   {title}", loc="left", size=12, weight="bold", pad=11
            )
            ticks = list(range(i, j))
            for name, color, style in zip(
                selection,
                ["#007568", "#8d49b1", "#d1681d", "#075ba4"],
                ["-", "--", ":", "-."],
                strict=False,
            ):
                p = (
                    fits[name]["predicted"]
                    if r == 0
                    else us["scores"][name]["predicted_19"]
                )
                ax.plot(
                    ticks,
                    p[i:j],
                    color=color,
                    linestyle=style,
                    lw=2.4,
                    label=LABELS.get(name, name),
                )
            ax.scatter(
                ticks,
                y[i:j],
                s=37,
                color="#142a3a",
                lw=0.8,
                edgecolor="white",
                zorder=4,
                label="Observed",
            )
            ax.set_xticks(
                ticks, labels[i:j], rotation=36 if j - i >= 6 else 0, fontsize=9
            )
            ax.grid(axis="y", alpha=0.25)
            ax.tick_params(length=0, pad=5)
            ax.margins(x=0.06, y=0.11)
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axes[r, 0].set_ylabel("Cases per 100,000 person-years", labelpad=10)
    handles, legends = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        legends,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=5,
        frameon=False,
    )
    fig.savefig(folder / "curves.png", dpi=150)
    plt.close(fig)


def audit(root, arms):
    """Make the full development ledger independent of the transfer ranking."""
    chapters = []
    for a in arms:
        folder = root / "frozen" / f"{a}-2"
        parent = read(folder / "parents.json")
        rows = []
        for n, v in parent["roster"].items():
            b = v.get("baseline")
            rows.append(
                [
                    n,
                    v["status"],
                    f"{b['mape']:.2f}%" if b else "—",
                    f"{b['deviance']:,.1f}" if b else "—",
                    v.get("reason", ""),
                    "yes" if n in parent["selected"].values() else "",
                ]
            )
        chapters.append(
            f"<details><summary>{a} · all {len(rows)} parents</summary>"
            + score_table(
                ["ID", "Status", "MAPE", "Deviance", "Issue", "Advanced"], rows
            )
            + "</details>"
        )
        for n in parent["selected"].values():
            if n is None:
                continue
            edits = read(folder / n / "decision.json")
            msg = edits["choice"] or "abstain"
            b = parent["roster"][n]
            equation = b["spec"]["formula"]["equations"]
            if msg not in ("parent", "abstain"):
                graph = edits["edits"][msg.split("/")[0]]["spec"]
                equation = graph["formula"]["equations"]
            eq = "\n".join(
                f"{k} = {v}" if k == "rate" else f"d{k}/dt = {v}"
                for k, v in equation.items()
                if k != "integral"
            )
            eq += "\n" + ", ".join(
                f"{k}(0) = {v}"
                for k, v in b["spec"]["formula"]["initializers"].items()
                if k != "integral"
            )
            if msg not in ("parent", "abstain"):
                params = edits["edits"][msg.split("/")[0]][msg.split("/")[1]]["params"]
            else:
                params = b["params"]
                eq += (
                    "\nScale the original output by gain and add floor_gain if present."
                )
            eq += "\n" + ", ".join(f"{k} = {v:.7g}" for k, v in params.items())
            details = f"<h3>{escape(n)} · {escape(msg)}</h3><pre>{escape(eq)}</pre>"
            if a == "fresh":
                reply = api.responses(root / "batch")[n]
                details += "<p>20B hypothesis · " + escape(reply["hypothesis"]) + "</p>"
                details += (
                    "<p>Original model prediction proposed by 20B · "
                    + escape(reply["prediction"])
                    + "</p>"
                )
            rows = []
            for ed, rec in edits["edits"].items():
                for mode in ["count", "protected"]:
                    z = rec.get(mode)
                    rows.append(
                        [
                            ed,
                            mode,
                            *(
                                [
                                    f"{z['mape']:.2f}%",
                                    f"{z['maximum']:.2f}%",
                                    f"{z['deviance']:,.1f}",
                                    ", ".join(z["fails"]) or "cleared",
                                ]
                                if z
                                else ["—", "—", "—", "no verified candidate"]
                            ),
                        ]
                    )
            chapters.append(
                details
                + "<details><summary>All edits and coefficient-only control</summary>"
                + score_table(
                    ["Edit", "Fit", "MAPE", "Worst", "Deviance", "Checks"], rows
                )
                + "</details>"
            )
    return "".join(chapters)


def report(root: Path, archive: Path = PANEL, fresh=False):
    """Publish the development audit even if all new proposals fail."""
    arms = ["control", "stock"] + (["fresh"] if fresh else [])
    folder = root / ("with-20b" if fresh else "review")
    fits, external, us = validate(root, arms, archive, folder)
    growth = "growth-exp-1-revision"
    earlier = "rate-z-2_1-revision"
    chosen = [k for k in (growth, earlier, "linear-power") if k in fits]
    new = []
    if fresh:
        for key in read(root / "frozen/fresh-2/decisions.json"):
            new.append(key if key + "-revision" not in fits else key + "-revision")
        if new:
            chosen = [growth, earlier, *new]
    curves(folder, fits, us, chosen)
    chart = base64.b64encode((folder / "curves.png").read_bytes()).decode()
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Cancer incidence across populations</title>
<style>body{margin:auto;max-width:1140px;padding:4%;color:#192f3e;background:#fff;font:16px/1.55 -apple-system,Arial,sans-serif}
h1,h2,h3{line-height:1.18;letter-spacing:-.02em}h1{font-size:clamp(31px,4vw,47px);max-width:900px;margin:16px 0}
h2{margin:1.7em 0 .7em}h3{margin-top:1.5em}p{max-width:880px}pre{background:#f4f7f8;padding:16px;white-space:pre-wrap;overflow-wrap:anywhere}
small,.note{color:#526978}aside{border-left:4px solid #08776d;background:#edf7f6;padding:15px 20px}
summary,a,.tag{color:#006b62}summary{cursor:pointer;font-weight:bold}img{width:100%}
.tag{font-size:12px;letter-spacing:.12em;font-weight:700}.scroll{overflow-x:auto}
table{border-collapse:collapse;text-align:right;font-size:14px;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{padding:9px;border-bottom:1px solid #d6e4e5}th{background:#eef4f5}td:first-child,th:first-child{text-align:left}
details{padding:11px 0;border-bottom:1px solid #e4eee8}.equation{font:19px/1.6 Georgia,serif;background:#f3f5fc;padding:18px}
</style><main><div class="tag">AUTOFORMALISM &nbsp; / &nbsp; LIFESPAN INCIDENCE &nbsp; / &nbsp; RETROSPECTIVE STUDY</div>
<h1>Can the same equation explain the early fall, adult rise and late decline?</h1>"""
    page += (
        "<aside>Includes the completed ACES proposal batch. The full roster and rejection reasons are below.</aside>"
        if fresh
        else """<aside>This report covers automatic construction from a one-state library and revision of the earlier three-state model. The separate fresh 20B arm is excluded.</aside>"""
    )
    if fresh:
        counts = read(root / "frozen/fresh-2/parents.json")
        page += f"<p>Of 24 calls, {sum(x['status'] == 'fit' for x in counts['roster'].values())} fitted. One parent per available arm advanced on European deviance. The public prompt includes biological cues. The shorter prompt omits those cues.</p>"
        page += score_table(
            ["Arm", "Parent", "Decision"],
            [
                [
                    arm,
                    n or "none",
                    read(root / "frozen/fresh-2/decisions.json").get(n) or "abstain",
                ]
                for arm, n in counts["selected"].items()
            ],
        )
    page += f"""<p>The one-state search generated 36 equations. It crossed three ways a quantity can accumulate with four powers and three ways to convert the quantity into a rate. Each class advanced one candidate by European count likelihood. The algorithm held its differential equation fixed in form, attempted a coefficient-only repair, then considered changes in the observable rate.</p>
<img src="data:image/png;base64,{chart}" alt="European calibrated rates and unchanged predictions for US age groups. Early and late ages are enlarged.">
<p class="note">Lines join group means. Each model uses the same fitted parameters in both rows. The US registry reports infancy and ages 1–4 separately. We integrate the fitted equation over each interval. The last group uses uniform person-time over ages 85–94 throughout. The late-life panels zoom in on four age groups.</p>
<h2>Which improvements transfer?</h2>
<p>Every number is mean absolute percentage error, with each reported group weighted equally. The European column measures in-sample fit. The external columns use the original European level and shape without fitting any population-specific parameters. Comparisons within a column use the same groups.</p>"""

    def pct(x):
        return f"{x:.2f}%"

    order = sorted(fits, key=lambda k: fits[k]["deviance"])
    rows = []
    for k in order:
        v = fits[k]
        u = us["scores"][k]
        z = external[k]
        cells = [
            LABELS.get(k, k),
            pct(v["mape"]),
            pct(v["maximum"]),
            pct(u["mape_19"]),
            pct(u["mape_25_84"]),
        ]
        rows.append(
            cells
            + [
                pct(z["populations"][n]["fixed"]["mape"])
                for n in validation.POPULATIONS
            ]
        )
    page += score_table(
        [
            "Model",
            "Europe · 18",
            "Europe · worst",
            "US · 19",
            "US · 25–84",
            "Canada*",
            "Israel*",
        ],
        rows,
    )
    page += """<p class="note">* Ages 55–69 only, three groups per population. Canada denotes a subset. Registry coverage, definitions and population composition differ. The cohorts overlap in calendar years. A population rate describes different people at each age.</p>"""
    if growth in fits and earlier in fits:
        v = fits[growth]
        late = v["predicted"][16] - v["predicted"][15]
        page += """<h2>One state, three contributions to the rate</h2>
<div class="equation">x′ = 0.007767 + 10.8510 x, &nbsp; x(0) = 0<br>
I(t) = 7.097 + 30.837 exp(−50 t) + 3986.46 [1 − exp(−x)] exp(−0.7931 t)</div>
<p>Age t is in centuries. The rate has a constant background, an early component that fades, and a contribution from an accumulating quantity. The effect of accumulation saturates. Its influence weakens at older ages. The three-state revision uses the same two kinds of edits. Its original contribution is a product of a precursor term and a squared change in protection.</p>
<p>The data are consistent with an early contribution distinct from the process dominating adulthood. The exposure, precursor and protection interpretations need independent measurements. A changing mixture of cancer sites or age-dependent detection could also change the pooled curve. Neither revision identifies the biological cause or establishes novelty.</p>
<h3>How much did the shape constraints buy?</h3>"""
        contrast = []
        for arm, name in [("stock", "growth-exp-1"), ("control", "rate-z-2_1")]:
            d = read(root / "frozen" / (arm + "-2") / name / "decision.json")
            edit = d["edits"][d["choice"].split("/")[0]]
            for mode in ["count", "protected"]:
                x = edit[mode]
                r = x["predicted"]
                contrast.append(
                    [
                        LABELS[name + "-revision"] + " · " + mode,
                        pct(x["mape"]),
                        pct(x["adult"]),
                        f"{r[1] - r[0]:+.2f}",
                        f"{r[16] - r[15]:+.4f}",
                        f"{r[-1] - r[-2]:+.2f}",
                    ]
                )
        page += score_table(
            [
                "Same edited equations",
                "Europe",
                "25–84",
                "Early change",
                "75–79 to 80–84",
                "Final change",
            ],
            [["Observed", "—", "—", "−8.88", "+39.7980", "−193.81"], *contrast],
        )
        page += f"""<aside>With the one-state model, the unconstrained fit peaks one age group early. Requiring the right direction makes the last two closed groups almost equal. Its increase of {late:.5f} per 100,000 barely clears the sign constraint. Both fitted declines are genuine changes in the curve. The largest remaining one-state error is {pct(v["maximum"])}. Neither leading revision meets the 10% target in every age group.</aside>
<p>The decay rate reaches its allowed maximum of 50 per century. The first five years are a single observation in the development data. Thus an infant prediction is a strong extrapolation within that group. Report the split ages separately before interpreting the fitted decay.</p>"""
    if growth in fits and earlier in fits:
        page += """<h3>Which features transferred?</h3>
<p>The one-state revision reduces US all-age mean error from 23.41% to 10.67%. The three-state revision improves from 12.95% to 9.51%. Neither improvement holds uniformly. For US ages 25–84 the one-state error rises from 6.95% to 8.20%, and the collaborators’ reference has 6.45%. Giving infancy and ages 1–4 separate weight matters. Over the 17 common groups starting at age 5, the two revisions differ by just 0.27 percentage points.</p>
<p>For the US split, the one-state equation gives 31.52 under age one and 16.28 at ages 1–4. The observations are 24.2 and 21.6. The model drops too sharply. Both revisions underpredict the high US rates in the oldest age groups. The near equality of their Canadian and Israeli results suggests little ability to tell the two explanations apart there.</p>"""
    page += "<h2>Age-by-age evidence</h2>"
    with (folder / "age-groups.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "sample",
                "age",
                "model",
                "observed",
                "prediction",
                "signed percentage error",
            ]
        )
        for tag, ages, y in [
            ("Europe", AGES, fits[order[0]]["observed"]),
            ("US", us["ages"], us["observed"]),
        ]:
            series = {
                k: fits[k]["predicted"]
                if tag == "Europe"
                else us["scores"][k]["predicted_19"]
                for k in order
            }
            rows = []
            for i, age in enumerate(ages):
                rows.append(
                    [age, f"{y[i]:,.2f}"] + [f"{series[n][i]:,.2f}" for n in chosen]
                )
                for name, z in series.items():
                    writer.writerow(
                        [tag, age, name, y[i], z[i], 100 * (z[i] / y[i] - 1)]
                    )
            page += (
                f"<details><summary>{tag} · observed and predicted rates per 100,000 person-years</summary>"
                + score_table(
                    ["Age", "Observed"] + [LABELS.get(k, k) for k in chosen], rows
                )
                + "</details>"
            )
    page += """<details><summary>External sensitivity checks</summary><p>Only this secondary Canada and Israel diagnostic learns a new scale from ages 55–59 in each population. It scores 60–69 alone. US 5+ omits the split first group. No such recalibration affects the primary comparison.</p>"""
    page += (
        score_table(
            ["Model", "US 5+", "Canada + Israel · fixed 60–69", "Scaled 60–69"],
            [
                [
                    LABELS.get(k, k),
                    pct(us["scores"][k]["mape_5plus"]),
                    pct(external[k]["fixed_60_69_mape"]),
                    pct(external[k]["scaled_60_69_mape"]),
                ]
                for k in order
            ],
        )
        + "</details>"
    )
    page += "<details><summary>Open age group sensitivity · European refits</summary><p>Each scenario independently reruns selection on Europe using a different uniform age range for the last group. This is a sensitivity study only.</p>"
    sensitivity = []
    for a in arms:
        for t in (1, 2, 3):
            home = root / "frozen" / f"{a}-{t}"
            for k, decision in read(home / "decisions.json").items():
                scores = read(home / "locked.json")
                selected = scores.get(k + "-revision", scores[k])
                sensitivity.append(
                    [
                        a,
                        f"85–{84 + t * 5}",
                        k,
                        decision or "abstain · parent shown",
                        pct(selected["mape"]),
                    ]
                )
    page += (
        score_table(["Arm", "Assumption", "Parent", "Edit", "MAPE"], sensitivity)
        + "</details>"
    )
    page += """<h2>What was automatic?</h2>
<p>We specified the libraries, bounds and protection rules using experience with the pooled data. The deterministic search crossed source alone, source plus linear growth, and source with linear loss with powers 1, 2, 4 and 8 and three response types (direct, rational saturation, exponential saturation). It started each stock at zero. The earlier P108 control began with the previously selected all-age form. The collaborators’ equations were a separate reference, never an input to either search.</p>
<p>For each selected parent the algorithm tested a decaying additive term, an optional constant, and multiplicative attenuation with powers 1, 2, 4 or 8. It compared count-only fitting and fitting subject to age-group limits. This adapts the idea of protecting difficult examples from Orion’s T2 work. Active coefficients were fitted jointly. No age-group switches or external outcomes were supplied.</p>
<p>A protected fit must have every adjacent change in the right direction, at least half of each observed decrease, and no loss in the worst original group. Other errors are capped at the larger of 5% or 110% of the original error. Adult mean error and total count deviance also have caps. Simpler admissible edits within 5% of best deviance take priority. A passing edit can still be inadequate. A missing result is neither a scientific rejection nor a proof that no fit exists.</p>"""
    page += audit(root, arms)
    page += """<h2>Data and limits</h2><p>Development uses all 18 groups pooled across 15 European registries, 2008–2017, both sexes, excluding C44. The Canadian subset and Israeli comparison data come from earlier <a href="https://ci5.iarc.who.int/ci5plus/">IARC CI5plus</a> analyses. <a href="https://seer.cancer.gov/archive/csr/1975_2017/browse_csr.php?pageSEL=sect_02_table.07&amp;sectionSEL=2#table2">NCI SEER table 2.7</a> provides 2013–2017 US incidence across 21 areas for both sexes, all races and all invasive cancer sites. It does not represent the entire US population. Results are descriptive and retrospective. Neither the absolute age-specific incidence nor the site definitions are guaranteed to coincide between registries.</p></main></html>"""
    (folder / "REPORT.html").write_text(page)
    with ZipFile(folder / "review.zip", "w", compression=ZIP_DEFLATED) as z:
        for f in [
            "REPORT.html",
            "curves.png",
            "age-groups.csv",
            "ci5/results.json",
            "us/scores.json",
            "locked-rates.json",
            "split-rates.json",
        ]:
            z.write(folder / f, f)
        for a in arms:
            home = root / "frozen" / (a + "-2")
            for f in [
                home / "locked.json",
                home / "parents.json",
                home / "decisions.json",
                *home.glob("*/decision.json"),
            ]:
                z.write(f, f.relative_to(root))
    return folder / "REPORT.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--archive", type=Path, default=PANEL)
    args = parser.parse_args()
    print(report(args.root, args.archive, args.fresh))
