"""Descriptive follow-ups to the 20B study. No new selection from forecast scores."""

from __future__ import annotations

import csv
import json
import math
from html import escape
from pathlib import Path
from statistics import fmean, median

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as api
from scripts.curve_families import arity, search
from scripts.shape_screen.review import summary

from . import (
    argument_scale,
    compact,
    compact_eval,
    compact_exchange,
    figures,
    metrics,
    symmetry,
)
from .pages import code, counts, details, figure, names, num, signed, table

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


def adoption(slots: dict, proposals: list[str], terms: list[dict]) -> tuple[bool, bool]:
    """Check if a simulator fit had or used a term beyond the wide library."""
    menu = search.menu(slots, search.families("combined", 0, tuple(proposals)))
    selected = []
    for term in terms:
        matches = [expr for expr, option in menu.items() if term == option]
        if len(matches) != 1:
            raise ValueError("Equation contains a term outside the offered choices")
        selected.append({"expression": matches[0]})
    check = arity.compare(slots, proposals, selected)
    return check["counts"]["distinct"] > 0, any(
        t["class"] == "distinct" for t in check["terms"]
    )


def uptake(trials: list[dict], labels: dict[str, str]) -> str:
    """Explain proposal availability, fit uptake and proximity separately."""
    # Recover the common coordinates from the frozen selections themselves.
    keys = {
        name
        for trial in trials
        for arm in trial["arms"].values()
        for term in arm["exhaustive"]["terms"]
        for name in term["arguments"]
    }
    if len(keys) != 2:
        raise ValueError("Expected two independent coordinates across the panel")
    slots = {s: {"text": s} for s in sorted(keys)}
    stats = []
    for arm, label in labels.items():
        offered = selected = 0
        errors = []
        for trial in trials:
            if "ideas" in trial:
                entry = trial["ideas"][arm]
                match = entry["match"]
            else:
                entry = trial["answers"][arm]
                match = trial["matches"][arm]
            opt = trial["arms"][arm + "_combined"]["exhaustive"]
            new, kept = adoption(slots, entry["forms"], opt["terms"])
            offered += new
            selected += kept
            errors.append(match.get("relative_error", 1.0))
        stats.append([label, len(trials), offered, selected, num(median(errors))])
    return (
        "<h4>Which suggestions survived fitting?</h4>"
        "<p>Count each draw once if any offered or selected term differs from "
        "every individual wide term up to a fitted multiplier on 192 probe points. "
        "This check allows both arguments to name the same input. A combination "
        "of existing terms might still reproduce a new term. The last column "
        "measures how closely the best single suggestion approximated the hidden "
        "rate shape up to a multiplier, irrespective of selection. It is the "
        "median relative Euclidean error across draws, with one for an empty set "
        "and zero for a perfect match. These comparisons are retrospective.</p>"
        + table(
            ["Source", "Draws", "New term offered", "New term used", "Shape error"],
            stats,
        )
    )


def examples(records: list) -> str:
    """Show both extremes of the paired change without choosing a model by it."""

    def difference(row):
        return row[3]["guided"] - row[3]["plain"]

    rows = []
    for caption, choose in [("Largest decrease", min), ("Largest increase", max)]:
        _, _, name, values, case = choose(records, key=difference)
        delta = values["guided"] - values["plain"]
        if (delta if choose is min else -delta) >= -metrics.TIE:
            continue
        for arm in ("plain", "guided"):
            terms = case["arms"][arm + "_combined"]["exhaustive"]["terms"]
            rows.append(
                [
                    caption + "<br>" + names([name]),
                    LABELS[arm],
                    names(case["answers"][arm]["forms"]),
                    names(
                        [
                            f"{t['family']} on {', '.join(t['arguments'])}"
                            f", scale {t['scale']}"
                            for t in terms
                        ]
                    )
                    if terms
                    else "No addition",
                    num(values[arm]),
                ]
            )
    if not rows:
        return ""
    return (
        "<p>These examples show the largest absolute changes in each direction. "
        "We chose them for illustration after scoring. The solver chose the "
        "terms on training data, from the wide library and the listed proposals.</p>"
        + table(
            ["Hidden shape", "Prompt", "20B offered", "Solver used", "New NMSE"], rows
        )
    )


def reply_comparison(records: list) -> str:
    """Separate unsuccessful generations from the effect of usable suggestions."""
    methods = ("plain", "guided")
    eligible = []
    backed = []
    missing = []
    for _, _, label, errors, case in records:
        absent = [k for k in methods if not case["answers"][k]["forms"]]
        if not absent:
            eligible.append(errors)
        item = dict(errors)
        for k in absent:
            missing.append(
                [escape(label), LABELS[k], num(errors[k]), num(errors["wide"])]
            )
            item[k] = errors["wide"]
        backed.append(item)
    if not missing:
        return ""
    rows = []
    for label, entries in (("Both usable", eligible), ("Wide fallback", backed)):
        if entries:
            a, b = ([r[key] for r in entries] for key in ("guided", "plain"))
            obs = metrics.contrast(a, b)
            rows.append(
                [
                    label,
                    len(entries),
                    num(obs["right"]),
                    num(obs["left"]),
                    signed(obs["delta"]),
                    counts(obs["counts"]),
                ]
            )
    return (
        "<h4>Did a missing reply change the result?</h4>"
        "<p>The main result retains the parent after an unusable reply. "
        "The first sensitivity check restricts the comparison to cases with "
        "usable proposals from both prompts. The second keeps every case and "
        "substitutes the independently fitted wide model only on missing replies. "
        "This alternative uses additional fitting, with no score-based switch.</p>"
        + table(
            [
                "Check",
                "Cases",
                "Instructions",
                "With clues",
                "Change",
                "Lower / tied / higher",
            ],
            rows,
        )
        + table(["Missing reply", "Method", "Parent NMSE", "Wide NMSE"], missing)
    )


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
    body = (
        "<h3>"
        + escape(title)
        + "</h3>"
        + intro
        + table(["Case", "Direction", "Wide", *LABELS.values(), *more], rows)
    )
    if synthetic:
        body += uptake([r[-1] for r in records], LABELS) + examples(records)
    elif records[0][0] == "scalar":
        body += reply_comparison(records)
    return body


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


def reassignment(root: Path, group: str, scored: dict) -> dict:
    """Attach an exchange matrix only to the corresponding locked simulation."""
    path = root / "compact" / group
    table_data, meta = summary(path, "specificity")
    fit, _ = summary(path, "fit")
    exchange, upstream = summary(path, "exchange")
    if (
        upstream["fit"] != fit["artifact_sha256"]
        or meta
        != {
            "exchange": exchange["artifact_sha256"],
            "assess": scored["artifact_sha256"],
        }
        or any(
            sealed_read(path / stage / "plan.json")["code"]
            != compact_exchange._identity()
            for stage in ("exchange", "specificity")
        )
    ):
        raise ValueError("Unmatched compact exchange")
    return table_data


def swap_report(verified: dict, scored: dict) -> str:
    """Report all assignments with no selection from a new schedule."""
    sources = verified["rows"]
    rows = []
    for key, name in LABELS.items():
        v = sources[key]
        rows.append(
            [
                name,
                num(v["own"]),
                num(v["others"]),
                signed(v["delta"]),
                sum(d < -metrics.TIE for d in v["differences"]),
            ]
        )
    a = sources["guided"]["matrix"]
    b = sources["plain"]["matrix"]
    n = len(a)
    i = min(range(n), key=lambda j: a[j][j] - b[j][j])
    note = ""
    if a[i][i] < b[i][i] - metrics.TIE:
        count = sum(
            j != i and abs(value - a[i][i]) <= metrics.TIE
            for j, value in enumerate(a[i])
        )
        count_plain = sum(
            j != i and abs(value - a[i][i]) <= metrics.TIE
            for j, value in enumerate(b[i])
        )
        law = escape(scored["cases"][f"case-{i:02d}"]["truth"])
        note = (
            f"<p>For the largest decrease, <code>{law}</code>, "
            f"{count} of {n - 1} sets proposed with clues for other equations and "
            f"{count_plain} of {n - 1} proposed without clues for other equations "
            "gave the same NMSE as the original guided set within 10⁻¹⁰. "
            "A shared term can produce the same result in several sets.</p>"
        )
    return (
        "<h4>Did the suggestions work best on their own equation?</h4>"
        "<p>After seeing one large gain in the random study we refitted each "
        "set of suggestions on each other equation. Only the proposed shapes "
        "change. The receiving equation keeps its own training data and solver. "
        "The other column averages all other sets, with no pooling or choosing. "
        "A negative difference favors matching the suggestions to the task. "
        "Parent coefficients, seed and clues can all vary between prompts.</p>"
        + table(["Source", "Own", "Other", "Own minus other", "Lower on own"], rows)
        + note
        + details("Reassignment audit digest", code(verified["artifact_sha256"]))
    )


def reflection_report(records: list[dict]) -> str:
    """Separate true reflections, training preferences and proposed interactions."""
    actual = sum(len(x["true_signs"]) for x in records)
    suggested = sum(len(x["preferred"]) for x in records)
    correct = sum(len(x["indicated"]) for x in records)
    informative = sum(bool(x["indicated"]) for x in records)
    hits = [sum(x["matches"][k] is True for x in records) for k in LABELS]

    def fmt(data):
        return ", ".join(escape(k + " " + v) for k, v in data.items()) or "—"

    rows = [
        [
            escape(r["truth"]),
            fmt(r["true_signs"]),
            fmt(r["preferred"]),
            *[{True: "Yes", False: "No", None: "—"}[r["matches"][k]] for k in LABELS],
        ]
        for r in records
    ]
    return (
        "<h4>Did the formulas capture the effect of reversing an input?</h4>"
        f"<p>Of {actual} true sign symmetries, {correct} had the higher local "
        f"score and beat zero. Applying that test blindly also gives "
        f"{suggested - correct} unsupported symmetries. Neither sign restriction "
        "has to hold. These clues are unsuitable as hard constraints.</p>"
        f"<p>In {informative} equations with at least one correctly indicated "
        "symmetry, we asked if any single two-input interaction could reproduce "
        "all such symmetries. In the order shown below the counts were "
        f"{counts(hits)}. This retrospective check probes the centered terms "
        "at 192 independent argument pairs, allowing the solver to choose argument "
        "order and scale. It gives no evidence that an exact formula was found.</p>"
        + details(
            "All sign tests",
            table(["Hidden shape", "True", "Preferred", *LABELS.values()], rows),
        )
    )


def choose(training: dict[str, float]) -> str:
    """Select using only comparable finite scores from two training fits."""
    if set(training) != {"fixed", "guided"} or not all(
        math.isfinite(v) and v >= 0 for v in training.values()
    ):
        raise ValueError("Expected both finite training losses")
    return "fixed" if training["fixed"] + metrics.TIE < training["guided"] else "guided"


def train_choices(folder: Path) -> dict:
    """Read only the training files, with all model receipts required."""
    solved, _ = summary(folder, "fit")
    decisions = {}
    for k, row in solved["cases"].items():
        record = sealed_read(folder / "fit" / k / "fitted.json")
        if record["artifact_sha256"] != row["fit"]:
            raise ValueError("Changed training models")
        choices = record["value"]["arms"]
        values = {
            a: choices[a + "_combined"]["exhaustive"]["training"][-1]
            for a in ("guided", "fixed")
        }
        decisions[k] = {"train": values, "method": choose(values)}
    return decisions


def chosen_report(decisions: dict, scored: dict) -> tuple[str, list]:
    """Evaluate the locked choice and also record the score of each alternative."""
    rows = []
    if set(scored["cases"]) != set(decisions):
        raise ValueError("Selection and evaluation tasks differ")
    for k, entry in decisions.items():
        law = scored["cases"][k]
        arms = law["arms"]
        values = entry["train"]
        if entry["method"] != choose(values) or any(
            arms[name + "_combined"]["exhaustive"]["training"] != values[name]
            for name in values
        ):
            raise ValueError("Selection changed after training")
        fresh = {a: arms[a + "_combined"]["exhaustive"]["fresh"] for a in values}
        rows.append(
            [
                k,
                law["truth"],
                values["guided"],
                values["fixed"],
                entry["method"],
                fresh["guided"],
                fresh["fixed"],
                fresh[entry["method"]],
            ]
        )
    guided = sum(r[4] == "guided" for r in rows)
    tied = sum(abs(r[2] - r[3]) <= metrics.TIE for r in rows)
    errors = sum(r[-1] > min(r[-3:-1]) + metrics.TIE for r in rows)
    mean = num(fmean(r[-1] for r in rows))
    margins = metrics.contrast(
        [r[-1] for r in rows],
        [r[-2] if r[4] == "guided" else r[-3] for r in rows],
    )
    text = (
        "<h4>Choosing between 20B and the fixed projection on training data</h4>"
        f"<p>The training rule chose the guided fit {guided} times "
        f"(including {tied} ties) and the fixed fit {len(rows) - guided} times. "
        f"The mean NMSE on new schedules was <strong>{mean}</strong>. "
        f"The choice had higher new-schedule error than its alternative on {errors} of "
        f"{len(rows)} equations. This retrospective comparison uses the fits from "
        "both searches and one 20B call per case. It picks the lower training NMSE "
        "and retains 20B for ties within 10⁻¹⁰. It never pools terms.</p>"
        + table(
            ["Selected vs unchosen", "Lower error", "Tied", "Higher error"],
            [
                ["Numerical tie at 10⁻¹⁰", *margins["counts"]],
                ["Absolute tolerance 0.0001", *margins["abs_0001"]],
                ["5% of the unchosen error", *margins["relative_05"]],
            ],
        )
    )
    return text, rows


def briefing(root: Path, output: Path, p: dict) -> str:
    choices = {k: train_choices(root / "compact" / k) for k in ("random", "crossed")}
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
    comparison = []
    for panel_key, label in (
        ("random", "New compositions"),
        ("crossed", "Original 12"),
    ):
        group = [r for r in records if r[0] == panel_key]
        results = [num(fmean(r[3][a] for r in group)) for a in ("wide", *LABELS)]
        chosen = [r[3][choices[panel_key][r[1]]["method"]] for r in group]
        comparison.append([label, *results, num(fmean(chosen))])
    text += (
        "<h3>Mean forecast NMSE on new schedules</h3>"
        + table(
            ["Equations", "Wide", *LABELS.values(), "Pick by training NMSE"], comparison
        )
        + "<p>In the last column we fit the guided 20B and fixed projection "
        "alternatives separately. We choose the lower training error and favor "
        "20B on numerical ties. This extra comparison followed the first results. "
        "It uses both searches and needs a prospective test.</p>"
    )
    notes = ""
    swaps = []
    picked = []
    for k, title in sections:
        rows = [r for r in records if r[0] == k]
        if rows:
            if k in ("random", "crossed"):
                path = output / f"compact-{k}.png"
                figures.compact_panel(rows, path)
                text += figure(
                    path,
                    title + ". On the left, each training event is left out "
                    "of the local regression in turn, while keeping the fitted parent "
                    "fixed. Negative values indicate worse error than no local change. "
                    "On the right, a green dot left of its ring favors giving clues. "
                    "Overlapping markers indicate similar scores at the plotted scale.",
                )
            text += panel(rows, title)
            if k in ("random", "crossed"):
                exchange = reassignment(root, k, data[k])
                text += swap_report(exchange, data[k])
                coords = tuple(compact.examples(k).training(0)["slots"])
                text += reflection_report(symmetry.evaluate(data[k]["cases"], coords))
                explanation, decisions = chosen_report(choices[k], data[k])
                text += explanation
                picked.extend([k, *row] for row in decisions)
                for method in LABELS:
                    for i, line in enumerate(exchange["rows"][method]["matrix"]):
                        for j, nmse in enumerate(line):
                            swaps.append(
                                [k, method, rows[i][2], rows[j][2], i == j, nmse]
                            )
            notes += draw_notes(
                root, k if k in ("crossed", "random") else "replay", rows
            )
    with (output / "compact-selection.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "group",
                "id",
                "shape",
                "guided_train",
                "fixed_train",
                "selected",
                "guided_fresh",
                "fixed_fresh",
                "selected_fresh",
            ]
        )
        writer.writerows(picked)
    with (output / "compact-assignments.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["group", "method", "receiving_shape", "source_shape", "same", "fresh"]
        )
        writer.writerows(swaps)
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
