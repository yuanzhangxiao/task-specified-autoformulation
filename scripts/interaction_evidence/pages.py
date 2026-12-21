"""Offline HTML fragments. Treat proposed equations and prompt text as data."""

from __future__ import annotations

import base64
import json
from html import escape
from pathlib import Path

from . import figures, metrics

STYLES = Path(__file__).with_name("page.css")
METHOD = {"small": "Starter", "wide": "Wide", "three_shapes": "Starter + three fixed"}
for arm, label in figures.NAMES.items():
    METHOD[arm + "_proposed"] = "Starter + " + label
    METHOD[arm + "_combined"] = "Wide + " + label
    METHOD[arm + "_arity"] = "Starter + matched arity"
METHOD["reassigned_combined"] = "Wide + reassigned"
METHOD["reassigned_proposed"] = "Starter + reassigned"


def num(x: float) -> str:
    return f"{x:.6g}" if x >= 1e-4 or x == 0 else f"{x:.3g}"


def counts(items: list[int]) -> str:
    return " / ".join(map(str, items))


def signed(value: float, percent=False) -> str:
    if abs(value) <= metrics.TIE:
        return '<span class="neutral">≈ 0</span>'
    color = "good" if value < 0 else "bad"
    text = f"{value:+.2%}" if percent else f"{value:+.4g}"
    return f'<span class="{color}">{text}</span>'


def table(header: list[str], rows: list) -> str:
    """Column names are static. All untrusted cells are escaped by the caller."""

    def tab(data, kind):
        return "<tr>" + "".join(f"<{kind}>{v}</{kind}>" for v in data) + "</tr>"

    if any(len(row) != len(header) for row in rows):
        raise ValueError("Misaligned results table")
    body = "".join(tab(row, "td") for row in rows)
    return (
        '<div class="scroll"><table><thead>'
        + tab(header, "th")
        + "</thead><tbody>"
        + body
        + "</tbody></table></div>"
    )


def cards(items: list[tuple[str, str]]) -> str:
    rows = "".join(
        f'<div class="card"><b>{escape(k)}</b><span>{escape(v)}</span></div>'
        for k, v in items
    )
    return '<div class="cards">' + rows + "</div>"


def figure(path: Path, label: str) -> str:
    raw = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        f'<figure><img src="data:image/png;base64,{raw}" alt="{escape(label)}">'
        f"<figcaption>{escape(label)}</figcaption></figure>"
    )


def details(label: str, body: str) -> str:
    return f"<details><summary>{escape(label)}</summary>{body}</details>"


def code(value) -> str:
    if not isinstance(value, str):
        value = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    return f"<pre>{escape(value)}</pre>"


def names(forms: list[str]) -> str:
    return "<br>".join(f"<code>{escape(v)}</code>" for v in forms) or "No valid shape"


def prompts(record: dict) -> str:
    body = ""
    for key, packet in record["prompts"].items():
        system, user = packet
        content = code(system["content"]) + code(json.loads(user["content"]))
        body += details(figures.NAMES[key] + " prompt", content)
    return body


def case_notes(label: str, record: dict) -> str:
    rows = []
    for arm in metrics.ARMS:
        item = record["ideas"][arm]
        usage = item["provider"].get("usage", {})
        rows.append(
            [
                figures.NAMES[arm],
                names(item["forms"]),
                escape(item["provider"]["status"]),
                usage.get("total_tokens", "—"),
            ]
        )
    body = table(["Prompt", "Usable suggestions", "Reply", "Tokens"], rows)
    body += details("Response checks", code(record["ideas"]))
    if record["group"] != "coupled":
        decisions = []
        for key, item in record["arms"].items():
            terms = [
                f"{t['family']} on {', '.join(t['arguments'])} at scale {t['scale']}"
                for t in item["terms"]
            ]
            decisions.append(
                [
                    METHOD[key],
                    num(item["nmse"]),
                    num(item["nmse16"]),
                    names(terms) if terms else "Original parent",
                    item["solves"],
                ]
            )
        body += table(
            ["Search", "NMSE", "Finer grid", "Retained changes", "Starts"], decisions
        )
        body += details(
            "Fitted equations and parameters",
            code({key: v["fit"] for key, v in record["arms"].items()}),
        )
        body += details(
            "Independent numerical checks",
            code(
                {
                    k: {
                        t: v[t]
                        for t in (
                            "novelty",
                            "masked_replays",
                            "max_scaled_change",
                            "visits",
                        )
                        if t in v
                    }
                    for k, v in record["arms"].items()
                }
            ),
        )
    else:
        body += details(
            "Selected changes and status",
            code(
                {
                    key: {k: v for k, v in item.items() if k != "comparisons"}
                    for key, item in record["arms"].items()
                }
            ),
        )
    body += prompts(record)
    return details(f"{label}   ·   {record['name']}", body)


def communication(p: dict) -> str:
    rows = []
    for arm in metrics.ARMS:
        item = p["calls"][arm]
        rows.append(
            [
                figures.NAMES[arm],
                item["calls"],
                item["usable"],
                item["valid_slots"],
                f"{item['prompt_tokens']:,}",
                f"{item['completion_tokens']:,}",
            ]
        )
    return table(
        [
            "Prompt",
            "Requests",
            "Usable replies",
            "Usable slots / 51",
            "Input tokens",
            "Output tokens",
        ],
        rows,
    )


def examples(p: dict, group: str) -> str:
    """Describe the largest training or independent differences after selection."""
    cases = [e for e in p["cases"].values() if e["group"] == group]
    series = []
    for case in cases:
        arms = case["arms"]
        for arm in metrics.ARMS[1:]:
            for suffix, ref in (("combined", "wide"), ("proposed", "three_shapes")):
                key = f"{arm}_{suffix}"
                new, old = [
                    case["fresh"][k] if group == "control" else arms[k]["nmse"]
                    for k in (key, ref)
                ]
                if old > metrics.TIE:
                    series.append(((new - old) / old, case, ref, key, new, old))
    if not series:
        return ""
    rows = []
    for method, mark in (("proposed", "Starter"), ("combined", "Wide")):
        pool = [v for v in series if v[3].endswith(method)]
        if not pool:
            continue
        for check in (min, max):
            change, case, ref, key, new, old = check(pool, key=lambda r: r[0])
            if abs(new - old) <= metrics.TIE or ((change < 0) != (check is min)):
                continue
            terms = case["arms"][key]["terms"]
            picked = [v["family"] + " on " + ", ".join(v["arguments"]) for v in terms]
            rows.append(
                [
                    escape(figures.short(case["name"])),
                    mark,
                    figures.NAMES[key.split("_")[0]],
                    num(old),
                    num(new),
                    signed(change, percent=True),
                    names(picked) if picked else "Parent",
                ]
            )
    if not rows:
        return ""
    return (
        "<h3>Where did the choice matter?</h3>"
        + table(
            ["Case", "Base", "Prompt", "Reference", "With 20B", "Change", "Selected"],
            rows,
        )
        + """<p class="small">Examples show the largest relative improvements and
        setbacks with each library among the three new prompt styles. The
        references are the starter with the three fixed additions and the wide
        library alone. We omit references below 10⁻¹⁰ and numerical ties.
        These examples illustrate how the fits changed after selection.</p>"""
    )


def text_treatment(p: dict) -> str:
    d = p["scalar"]["contrasts"]["bins_proposed/three_shapes"]
    body = cards(
        [
            (counts(d["counts"]), "lower / tied / higher error"),
            (num(d["median_absolute"]), "median absolute NMSE difference"),
            (counts(d["relative_05"]), "with a 5% relative margin"),
        ]
    )
    body += f"""<p><strong>Lower error is a win.</strong> Each difference is the
    NMSE of the first method minus the reference NMSE. The original means were
    {d["left"]:.7f} with 20B and {d["right"]:.7f} with the three fixed additions.
    The most favorable difference for 20B was {min(d["differences"]):+.7f}.
    Its biggest loss was {max(d["differences"]):+.7f}. Two presentations of the
    same device observations account for the two largest gaps.</p>"""
    rows = []
    for title, key in (
        ("10⁻¹⁰ NMSE (numerical)", "counts"),
        ("0.0001 NMSE", "abs_0001"),
        ("0.0005 NMSE", "abs_0005"),
        ("0.001 NMSE", "abs_001"),
        ("5% of comparator NMSE", "relative_05"),
    ):
        rows.append([title, *d[key]])
    return (
        body
        + table(["Tie margin", "Lower error", "Tied", "Higher error"], rows)
        + """
    <p class="small">The wider margins illustrate practical choices. None is
    an established scientific equivalence margin. A difference of 0.00026 can
    matter when the reference error is 0.00203.</p>"""
    )


def scalar_tables(p: dict) -> str:
    overview = p["scalar"]["methods"]
    order = (
        ["small", "three_shapes"]
        + [a + "_proposed" for a in metrics.ARMS]
        + ["wide"]
        + [a + "_combined" for a in metrics.ARMS]
    )
    rows = []
    for k in order:
        r = overview[k]
        extra = (
            f"{r['new_offered']} / {r['novel']}"
            if k not in ("wide", "three_shapes", "small")
            else "—"
        )
        rows.append(
            [
                METHOD[k],
                f"{r['mean']:.7f}",
                f"{r['grouped_mean']:.7f}",
                f"{r['mean16']:.7f}",
                extra,
                f"{r['screened']:,}",
                r["solves"],
            ]
        )
    body = table(
        [
            "Method",
            "11 variants",
            "6 data sets",
            "Finer grid",
            "New · offered / kept",
            "Bindings",
            "Starts",
        ],
        rows,
    )
    body += """<p class="small">Each variant gets equal weight in the first mean.
    The second gives the same total weight to each distinct set of trajectories.
    Finer grid doubles the number of integration substeps from 8 to 16.
    Novelty counts cases in which at least one expression differed from every
    single rescaled wide term at 192 independent coordinates. This numerical
    check cannot certify a new mechanism or exclude representability by a sum.
    Binding counts include all search rounds.</p>"""
    for method, base in (("proposed", "three_shapes"), ("combined", "wide")):
        keys = [base, *(arm + "_" + method for arm in metrics.ARMS)]
        rows = []
        for key, r in p["cases"].items():
            if r["group"] != "scalar":
                continue
            values = [r["arms"][k]["nmse"] for k in keys]
            rows.append(
                [
                    escape(key[-2:] + " · " + figures.short(r["name"])),
                    *(num(v) for v in values),
                    signed(values[-1] - values[1]),
                ]
            )
        body += details(
            "All variants against " + METHOD[base].lower(),
            table(
                [
                    "Data",
                    METHOD[base],
                    "Original",
                    "Catalog",
                    "Scores",
                    "Surface",
                    "Surface minus original",
                ],
                rows,
            ),
        )
    return body


def disagreement(original: list[dict], path: Path) -> str:
    """Describe observed differences between paired predictions in output units."""
    path = path / "original.png"
    figures.original(original, path)
    rows = []
    for item in original:
        first, second = item["loss"]
        peak = item["largest"]
        name = escape(item["key"][-2:] + " · " + figures.short(item["name"]))
        rows.append(
            [
                name,
                escape(item["target"]),
                num(first),
                num(second),
                signed(second - first),
                num(item["rms"]),
                f"{100 * item['relative']:.2f}%",
                num(peak["peak"]),
                "Yes" if item["identical"] else "No",
            ]
        )
    same = sum(item["identical"] for item in original)
    return (
        f"""<h3>Did the predicted trajectories actually differ?</h3>
        <p>The fits were identical on {same} of {len(original)} variants. Across
        the other variants, the largest root mean square difference between
        forecasts was {max(item["relative"] for item in original):.2%} of the
        output standard deviation. This measures disagreement between two
        trajectories directly. Nearly equal NMSEs alone need not imply
        similar trajectories.</p>"""
        + figure(
            path,
            "In each highlighted variant, the event shown contains the "
            "largest gap between predictions. The dot shows that gap. The "
            "lower axes have different scales and use the original output "
            "units. Case numbers refer to the table below.",
        )
        + table(
            [
                "Variant",
                "Output",
                "Fixed NMSE",
                "20B NMSE",
                "Δ NMSE",
                "RMS gap",
                "Gap / SD",
                "Max gap",
                "Same model",
            ],
            rows,
        )
        + """<p class="small">The RMS gap uses equal event weights and omits
        the initial point. The last column compares the complete stored model,
        including fitted parameters. Absolute gaps use the units of each output.</p>"""
    )


def paired(data: dict, keys: list[str]):
    records = []
    for pair in keys:
        v = data[pair]
        left, right = pair.split("/")
        records.append(
            [
                METHOD[left] + " vs " + METHOD[right],
                signed(v["delta"]),
                signed(v["relative_mean"], True),
                counts(v["counts"]),
                counts(v["relative_05"]),
            ]
        )
    return table(
        [
            "Comparison",
            "Mean Δ",
            "Δ / mean reference",
            "Lower / tied / higher",
            "At 5%",
        ],
        records,
    )


def controls(p: dict) -> str:
    cases = [r for r in p["cases"].values() if r["group"] == "control"]
    rows = []
    for key in (
        "small",
        "three_shapes",
        *(a + "_proposed" for a in metrics.ARMS),
        "wide",
        *(a + "_combined" for a in metrics.ARMS),
    ):
        rows.append([METHOD[key], *(num(r["fresh"][key]) for r in cases)])
    return table(["Search", *(escape(r["name"].capitalize()) for r in cases)], rows)


def protected(p: dict) -> str:
    body = ""
    for r in p["cases"].values():
        if r["group"] != "coupled":
            continue
        body += f"<h3>{escape(figures.short(r['name']))}</h3>"
        checked = [v for v in r["arms"].values() if v["status"] == "checked"]
        if not checked:
            reason = ", ".join(sorted({v["status"] for v in r["arms"].values()}))
            body += (
                "<p>Unresolved under every menu. "
                f"The recorded reason was {escape(reason)}.</p>"
            )
            continue
        reference = next(
            (v["comparisons"][0]["pair"] for v in checked if v["comparisons"]), None
        )
        rows = []
        if reference:
            body += f"""<p>Training contrast for {escape(reference["target"])} at time
            {reference["peak_time"]:g} between {escape(reference["on"])} and
            {escape(reference["off"])}. The observed difference was
            {reference["observed"]:.5f}.</p>"""
            rows.append(
                [
                    "Parent",
                    num(checked[0]["base"]),
                    0,
                    num(reference["parent"]),
                    num(reference["parent_rmse"]),
                ]
            )
        for k, v in r["arms"].items():
            if v["status"] != "checked":
                rows.append([METHOD[k], escape(v["status"]), "—", "—", "—"])
                continue
            cmp = v["comparisons"]
            effect = cmp[0]["pair"] if cmp else None
            rows.append(
                [
                    METHOD[k],
                    f"{v['nmse']:.8f}",
                    len(v["edits"]),
                    num(effect["candidate"]) if effect else "—",
                    num(effect["candidate_rmse"]) if effect else "—",
                ]
            )
        body += table(
            [
                "Method",
                "Training NMSE",
                "Terms added",
                "Predicted difference",
                "Response RMSE",
            ],
            rows,
        )
    return body
