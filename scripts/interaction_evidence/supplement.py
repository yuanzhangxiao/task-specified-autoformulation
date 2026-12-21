"""Descriptive follow-ups to the 20B study. No new selection from forecast scores."""

from __future__ import annotations

import csv
import json
from html import escape
from pathlib import Path
from statistics import fmean

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as api
from scripts.shape_screen.review import summary

from . import argument_scale, compact, compact_eval, figures, metrics
from .pages import code, counts, details, names, num, signed, table

LABELS = {
    "plain": "Instructions",
    "guided": "Instructions + clues",
    "fixed": "Fixed projection",
}


def read(root: Path, group: str, p: dict) -> dict:
    """Require a common fit and prompt identity for the three extra panels."""
    path = root / "compact" / group
    solved, fit_cfg = summary(path, "fit")
    result, cfg = summary(path, "assess")
    if (
        fit_cfg["group"] != group
        or cfg["fitted"] != solved["artifact_sha256"]
        or set(fit_cfg["cases"]) != set(result["cases"])
        or (group == "replay" and cfg["pilot"] != p["receipts"]["reference"])
        or sealed_read(path / "assess" / "plan.json")["code"] != compact_eval.identity()
    ):
        raise ValueError("Unmatched follow-up")
    return result


def observations(db, p):
    """Separate forecast and training error, including inadmissible edits."""
    for g, entries in db.items():
        for k, r in entries["cases"].items():
            bench = g == "replay"
            group = p["cases"][k]["group"] if bench else g
            values = {}
            if bench:
                old = p["cases"][k]
                if r["name"] != old["name"]:
                    raise ValueError("Changed pilot name")
                label = figures.short(old["name"])
                for a in ["wide", *LABELS]:
                    key = a if a == "wide" else a + "_combined"
                    source = old if a == "wide" else r
                    if group == "control":
                        values[a] = source["fresh"][key]
                    else:
                        values[a] = source["arms"][key].get("nmse")
            else:
                label = r["truth"]
                for a in ["wide", *LABELS]:
                    key = a if a == "wide" else a + "_combined"
                    values[a] = r["arms"][key]["exhaustive"]["fresh"]
            yield group, k, label, values, r


def leave_one(v):
    return [fmean(v[:i] + v[i + 1 :]) for i in range(len(v))]


def panel(records: list, title: str) -> str:
    """Highlight the same paired estimand on each collection of tasks."""
    values = [
        line[3] for line in records if all(x is not None for x in line[3].values())
    ]
    intro = ""
    if len(values) > 1:
        a, b = ([v[k] for v in values] for k in ("guided", "plain"))
        change = metrics.contrast(a, b)
        omit = leave_one(change["differences"])
        means = [num(fmean(v[k] for v in values)) for k in values[0]]
        intro = (
            table(
                [
                    "Mean",
                    "Wide",
                    *LABELS.values(),
                    "Δ with clues",
                    "Lower / tied / higher",
                    "At 5%",
                ],
                [
                    [
                        str(len(values)) + " cases",
                        *means,
                        signed(change["delta"]),
                        counts(change["counts"]),
                        counts(change["relative_05"]),
                    ]
                ],
            )
            + f"""<p>Omitting any one equation from this summary gives mean changes from
        {min(omit):+.4g} to {max(omit):+.4g}.</p>"""
        )
    rows = []
    synthetic = records[0][0] in ("random", "crossed")
    for _, _, label, arms, rec in records:
        clue = rec["clue"]
        line = [
            escape(label),
            escape(str(clue.get("direction", "—"))),
            *(num(v) if v is not None else "Unresolved" for v in arms.values()),
        ]
        if synthetic:
            line.append(
                " / ".join(
                    "Yes" if rec["matches"][k]["match"] else "No" for k in LABELS
                )
            )
        rows.append(line)
    more = ["Match in prompt order"] if synthetic else []
    if synthetic:
        hits = [sum(r["matches"][k]["match"] for *_, r in records) for k in LABELS]
        intro += f"""<p>The numbers of sets with a matching term were
        {counts(hits)} in the order of the three additions below. Each comparison
        uses 192 independent coordinates and the original two allowed scales.
        Supplying the actual expression gave maximum fresh NMSE
        {num(max(r["oracle"]["fresh"] for *_, r in records))}.</p>"""
    return (
        "<h3>"
        + escape(title)
        + "</h3>"
        + intro
        + table(["Case", "Direction", "Wide", *LABELS.values(), *more], rows)
    )


def draw_notes(root: Path, group: str, records: list) -> str:
    requests = api._load(root / "compact" / group / "20b")["requests"]
    content = ""
    for _, _, label, _, case in records:
        rows = []
        for arm, v in case["answers"].items():
            choice = case["arms"][arm + "_combined"]
            retained = choice.get("exhaustive", choice)
            selected = retained.get("terms", retained.get("edits", []))
            terms = [
                f"{w['family']} on {', '.join(w['arguments'])}"
                if "family" in w and "arguments" in w
                else json.dumps(w)
                for w in selected
            ]
            rows.append(
                [
                    LABELS[arm],
                    v.get("seed", "—"),
                    names(v["forms"]),
                    names(terms)
                    if selected
                    else escape(choice.get("status", "Parent")),
                ]
            )
        prompt = requests[case["answers"]["guided"]["tag"]]["messages"]
        body = table(["Method", "Seed", "Available shapes", "Selected additions"], rows)
        body += code(case["clue"])
        body += details(
            "Prompt with clues",
            code(prompt[0]["content"]) + code(json.loads(prompt[1]["content"])),
        )
        if "matches" not in case:
            body += details(
                "All selected equations or protected edits",
                code(
                    {
                        k: v.get("fit", v.get("edits", []))
                        for k, v in case["arms"].items()
                    }
                ),
            )
        content += details(label, body)
    return content


def briefing(root: Path, output: Path, p: dict) -> str:
    data = {g: read(root, g, p) for g in compact.SETS}
    records = list(observations(data, p))
    text = """<p>After the main comparison we tested an alternative to the grid.
    We ask if changes to the fitted rate depend mainly on one linear combination
    aX + bY. The runtime compares 36 directions, independent additive curves and
    a general two-variable polynomial. It also asks how well a function can fit
    if reversing the sign of X, Y, or both must preserve or reverse its effect.
    The best direction is a clue. In particular, one driver can dominate the
    score even when an interaction matters.</p>
    <ul><li><strong>Instructions</strong> add advice to consider combinations
    and sign changes to the catalog prompt.</li>
    <li><strong>Instructions + clues</strong> give the identical prompt with
    scores for those tests, the best direction and nine curve samples when
    available. Each pair shares a seed. There is one draw per equation.</li>
    <li><strong>Fixed projection</strong> rounds the direction to a ratio of small
    integers and applies sine, tanh and a Gaussian when allowed. It uses no
    language model. Without an informative direction it falls back to the
    three original fixed shapes.</li></ul>
    <p>All three extend the wide library. A reply with no usable shape retains
    the fitted parent, under the original rule. The score change is the error
    with clues minus the error with instructions alone.</p>"""
    sections = [
        ("random", "New randomly composed equations · independent schedules"),
        ("crossed", "Original twelve equations · independent schedules"),
        ("scalar", "Scalar benchmarks · training data only"),
        ("control", "Four original controls · independent schedules"),
        ("coupled", "Coupled benchmarks · training data only"),
    ]
    text += """<p>The first group consists of twelve new interactions sampled from a
    fixed expression grammar, with no filtering on fit quality. In the second,
    six true laws were built from sums or differences and one of the three
    fixed functions. That design favors the projection rule. Both sets use
    ten training schedules, 24 new schedules and exhaustive selection of up
    to three additional terms. The benchmark cases retain the previous budgets.
    The coupled case marked unresolved already lacked the mandatory response
    in its starting model.</p>"""
    notes = ""
    for k, title in sections:
        rows = [r for r in records if r[0] == k]
        if rows:
            text += panel(rows, title)
            notes += draw_notes(
                root, k if k in ("crossed", "random") else "replay", rows
            )
    with (output / "compact.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["group", "case", "name", "measurement", "wide", *LABELS, "direction"]
        )
        for g, k, name, entries, r in records:
            writer.writerow(
                [
                    g,
                    k,
                    name,
                    "training" if g in ("scalar", "coupled") else "fresh",
                    *entries.values(),
                    json.dumps(r["clue"].get("direction")),
                ]
            )
    return (
        text
        + details("All compact prompts, clues and proposed formulas", notes)
        + details(
            "Call budgets and receipts",
            code({g: [q["artifact_sha256"], q["calls"]] for g, q in data.items()}),
        )
    )


def scales(root: Path, output: Path, t: dict) -> str:
    """Describe the separate single-addition calibration diagnostic."""
    fitted, cfg = summary(root / "transfer", "scales")
    replay, seed = summary(root / "transfer", "scale-replay")
    plan = sealed_read(root / "transfer" / "scales" / "plan.json")
    if (
        cfg["selection"] != t["receipts"]["choices"]
        or seed["fit"] != fitted["artifact_sha256"]
        or plan["code"]["driver"]
        != content_hash(Path(argument_scale.__file__).read_text())
    ):
        raise ValueError("Changed scale diagnostic")
    rows = []
    for example, law in zip(replay["rows"], t["cases"], strict=True):
        for k, value in example.items():
            draw = "—" if k == "wide" else law["rows"][int(k.split("-")[1])]["seed"]
            left = value["grid"]
            right = value["fitted"]
            rec = right["term"] or {}
            rows.append(
                [
                    law["truth"],
                    k.split("-")[0],
                    draw,
                    left["fresh"],
                    right["fresh"],
                    rec.get("family", "none"),
                    rec.get("scale", "—"),
                    right["training"],
                ]
            )
    with (output / "scales.csv").open("w", newline="") as f:
        csvout = csv.writer(f)
        csvout.writerow(
            [
                "law",
                "source",
                "seed",
                "grid_fresh",
                "fitted_fresh",
                "family",
                "scale",
                "fitted_train",
            ]
        )
        for row in rows:
            data = row[:]
            if data[5].lstrip().startswith(("=", "+", "-", "@")):
                data[5] = "'" + data[5]
            csvout.writerow(data)
    aggregate = []
    for k in ("wide", "catalog", "surface"):
        records = [r for r in rows if r[1] == k]
        delta = metrics.contrast([v[4] for v in records], [v[3] for v in records])
        aggregate.append(
            [
                k,
                len(records),
                num(delta["right"]),
                num(delta["left"]),
                counts(delta["counts"]),
                sum(v[4] < 1e-12 for v in records),
            ]
        )
    detail = [
        [
            escape(q[0]),
            q[1],
            q[2],
            num(q[3]),
            num(q[4]),
            escape(q[5]),
            num(q[6]) if isinstance(q[6], float | int) else q[6],
            num(q[7]),
        ]
        for q in rows
    ]
    examples = [
        f"<p>For <code>{escape(shape)}</code>, the {source} prompt with seed "
        f"{seed} led to <code>{escape(family)}</code> at fitted scale "
        f"{scale:.9g}. The independent NMSE went from {num(grid)} to "
        f"{num(fitted)}.</p>"
        for shape, source, seed, grid, fitted, family, scale, _ in rows
        if source != "wide" and grid > 1e-6 and fitted < 1e-12 and scale != "—"
    ]
    return (
        """<p>This diagnostic followed a reply containing sin(XY) when
    the omitted interaction was sin(XY/3). The primary comparison fixed
    the scale of both arguments to 1 or 3. Here we fit at most one added
    term from each source in isolation, with the three affine gains refitted.
    We try nine scales between 1 and 3 and refine near the best for each
    binding that is safe over the interval. The fitting data alone determine
    the term and scale. Each row compares this with the same one-term problem
    at scales 1 and 3. These are extra fits and use a different budget from
    the original three-term experiment.</p>"""
        + "".join(examples)
        + table(
            [
                "Source",
                "Fits",
                "Fixed scale",
                "Fitted scale",
                "Lower / tied / higher",
                "Below 10⁻¹²",
            ],
            aggregate,
        )
        + details(
            "All one-term predictions on new schedules",
            table(
                [
                    "Shape",
                    "Source",
                    "Seed",
                    "Fixed scale",
                    "Fitted scale",
                    "Chosen",
                    "Scale",
                    "Training",
                ],
                detail,
            ),
        )
        + code({"receipt": replay["artifact_sha256"]})
    )
