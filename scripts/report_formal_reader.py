"""Inspect the three interpretation controls, exact concept choices and failures."""

from __future__ import annotations

import argparse
from collections import Counter
from html import escape
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import report_role_reader as report
from scripts import run_formal_reader as run

_table = report._table
_detail = report._detail
GROUPS = {"archive": "Earlier 16", "fresh": "Later 20", "blind": "New documents"}


def _format(row: dict) -> str:
    """Show only the fields actually asserted, retaining force and direction."""
    if not row:
        return "No decision"
    r = row["relation"]
    if r["type"] == "influence":
        terms = [f"{r['source']} → {r['target']}"]
        if r["delay"] == "required":
            terms.append("delay")
        if r["feedback"] == "nonlinear":
            terms.append("nonlinear feedback")
    else:
        terms = [r["type"]] + [f"{n}={v}" for n, v in r.items() if n != "type"]
    return row["force"] + " · " + ", ".join(terms)


def _section(title: str, content: str) -> str:
    return f"<section><h2>{escape(title)}</h2>{content}</section>"


def _full_short(record: dict, reference: dict, score: dict) -> bool:
    """Compare the relationship inside a permission as well as its force."""
    claims = {
        k: {a: b for a, b in v.items() if a != "feedback_review"}
        for k, v in record["statements"].items()
    }
    return (
        score["match"]
        and claims == reference["statements"]
        and record["quantities"].keys() == reference["quantities"].keys()
    )


def _cases(
    public: dict,
    contracts: dict,
    scores: dict,
    control: dict,
    bucket: str,
    review: dict,
    later: dict,
) -> str:
    rows, details = [], []
    for key, info in sorted(scores.items(), key=lambda item: item[1]["match"]):
        group, suffix = key.split("/", 1)
        if group != bucket:
            continue
        candidate = contracts[key]
        expected = control[key]
        clauses = public[key]["data"]["lines"]
        label = clauses["L1"][:70]
        correct = info["match"]
        verdict = (
            "Correct" if correct else "Abstained" if candidate["issues"] else "Mismatch"
        )

        if correct and bucket != "blind" and not _full_short(candidate, expected, info):
            verdict = "Earlier label only"

        def show(c):
            return " / ".join(_format(s) for s in c["statements"].values()) or "None"

        updated = review[key]
        if later[key]["match"]:
            decision = (
                "Correct"
                if bucket == "blind" or _full_short(updated, expected, later[key])
                else "Earlier label only"
            )
        else:
            decision = "Abstained" if updated["issues"] else "Mismatch"
        rows.append(
            [suffix, show(expected), show(candidate), verdict, show(updated), decision]
        )
        table = _table(
            ["Symbol", "Group", "Grounded phrase", "Control phrase", "Phrase matches"],
            [
                [
                    n,
                    (candidate["quantities"].get(n) or expected["quantities"][n])[
                        "group"
                    ],
                    candidate["quantities"].get(n, {}).get("phrase", "Missing"),
                    expected["quantities"].get(n, {}).get("phrase", "—"),
                    info["grounding"].get(n, "—"),
                ]
                for n in sorted(
                    set(candidate["quantities"]) | set(expected["quantities"])
                )
            ],
        )
        quotes = "".join(
            f"<p><b>{escape(n)}</b> {escape(s)}</p>" for n, s in clauses.items()
        )
        details.append(f"""<details>
        <summary>{escape(suffix)} · {verdict} → {decision} · {escape(label)}</summary>
        {quotes}{table}{_detail("Saved 20B interpretation", candidate)}
        {_detail("Separate feedback question", updated)}
        {_detail("Reviewed control", expected)}</details>""")
    return _section(
        GROUPS[bucket],
        _table(
            [
                "ID",
                "Reference",
                "20B and runtime",
                "Decision",
                "After review",
                "Decision",
            ],
            rows,
        )
        + "<h3>Public wording and intermediate statements</h3>"
        + "".join(details),
    )


def _documents(root: Path, reference: str, reviewed: str) -> str:
    frozen = sealed_read(root / "documents/interpretations.json")
    if frozen["formal"] != reference:
        raise ValueError("Mismatched construction preview")
    older, initial, version = report._read(run.old.ROOT / "results/archive/reviewed")
    tasks, scores, current = report._read(root / "documents")
    audit = root / "feedback/documents"
    if sealed_read(audit / "interpretations.json")["formal"] != reviewed:
        raise ValueError("Wrong reviewed construction preview")
    updated, after, version_after = report._read(audit)
    if version_after != current or after.keys() != scores.keys():
        raise ValueError("Reviewed cohort differs")
    if scores.keys() != initial.keys() or version != current:
        raise ValueError("Document cohorts differ")
    result, detail = [], []
    for k, r in tasks.items():
        if r["text"] != older[k]["text"] or r["text"] != updated[k]["text"]:
            raise ValueError("Mismatched public document")
        name = report._name(r["release"]) + " · " + report.VARIANTS[k.split("/")[-1]]
        result.append(
            [
                name,
                report._differences(initial[k]),
                report._differences(scores[k]),
                report._differences(after[k]),
                report._preview(updated[k], after[k]),
            ]
        )
        detail.append(
            _detail(
                name,
                {
                    "earlier": older[k]["decision"].get("reply"),
                    "new": r["decision"].get("reply"),
                    "reviewed": updated[k]["decision"].get("reply"),
                    "reference": scores[k]["label"],
                    "issues": r["decision"].get("issues"),
                    "projection": r["decision"].get("reason"),
                    "assumed_signs": r["decision"].get("assumed_nonnegative"),
                },
            )
        )
    summary = report.metrics(list(scores.values()))
    review = report.metrics(list(after.values()))
    previous = report.metrics(list(initial.values()))
    return _section(
        "Existing Phase C documents",
        f"""<p>The new reader matches
    <b>{summary["expanded"]}/{summary["texts"]}</b> full specifications.
    After review it matches <b>{review["expanded"]}/{review["texts"]}</b>.
    The previous reviewed reader matched {previous["expanded"]}/{previous["texts"]}.
    This replacement experiment reuses the earlier extracted passages, input rules,
    sign and initialization readings. A preview counts at least one eligible graph
    from the unchanged training-only constructor.
    After review, {review["incorrect_previews"]}
    of {review["constructed"]} previews with candidates have interpretation errors.
    No model was fitted.</p>
    <p class="bad">In the original opaque device specification, the public wording
    explicitly includes “nonlinear feedback”. The second question incorrectly
    reported it absent. The constructor then admitted five graphs under the weaker
    requirement of a delayed pathway. These graphs are excluded from fitting.</p>"""
        + _table(
            [
                "Wording",
                "Previous reading",
                "Replacement",
                "After review",
                "Reviewed preview",
            ],
            result,
        )
        + "<details><summary>Full decisions</summary>"
        + "".join(detail)
        + "</details>",
    )


def _overview(root: Path, baseline: dict, summary: dict, strict: Counter) -> str:
    rows = []
    for group, title in GROUPS.items():
        stats = summary[group]
        rows.append(
            [
                title,
                stats["total"],
                baseline[group]["match"],
                f"{stats['phrases']}/{stats['names']}",
                stats.get("force", stats.get("force_lines")),
                stats["match"],
                stats["supported"],
            ]
        )
    overview = _table(
        [
            "Set",
            "Cases",
            "Control",
            "Phrase matches",
            "Force",
            "20B exact",
            "With evidence",
        ],
        rows,
    )
    short = []
    for group in ("archive", "fresh"):
        old = sealed_read(run.old.ROOT / f"results/{group}/short-scores.json")[
            "summary"
        ]["clarified"]
        new = summary[group]
        short.append(
            [
                GROUPS[group],
                old["match"],
                new["match"],
                new["joint"],
                strict[group],
                new["accepted"],
                new["wrong_positive"],
                new["wrong_dismissal"],
                new["missing"],
            ]
        )
    b = summary["blind"]
    return _section(
        "What each experiment measures",
        f"""<p><b>1. Reviewed formal statements.</b>
    Supplying the intended participants and claims tests the runtime and the range
    of the language. This is a translation check with the answers provided.</p>
    <p><b>2. GPT-OSS-20B formalization.</b> The earlier 36 examples identify the
    passage. Exact agreement uses the old positive relationship label, including
    explicit uncertainty. The joint score additionally requires the correct force.</p>
    <p><b>3. New documents.</b> The model locates effects without highlights.
    Exact agreement requires every effect, its force, direction, timing, the hidden
    symbols and no extra claim. Support also checks the operative sentence.</p>
    {overview}
    <p class="caption">A phrase match uses an independently supplied list of verbatim
    descriptions. It can miss valid alternative wording. Force on new documents
    checks all the operative sentences together with their force. Context alone,
    permission and prohibition are separate in the new record.</p>
    <p class="caption">On the short cases, support means the reviewed sentence
    was among the locations of the symbol. This may include fallback to the bare
    symbol. The earlier projection merges permissions and exclusions into
    no required mechanism. The new documents score their participants as well.</p>
    <h3>Paired short cases</h3>"""
        + _table(
            [
                "Set",
                "Previous exact",
                "New exact",
                "Joint",
                "All roles",
                "Accepted",
                "Wrong claims",
                "Wrong dismissals",
                "Missing",
            ],
            short,
        )
        + f"""<p>The previous and new readers use different numbers of
    calls. All roles compares the complete statement, including the subjects
    of optional or forbidden influences, and requires the right inventory.
    These examples have already informed development.</p>
    <h3>New documents without highlights</h3>
    <p>Matched {b["correct_claims"]} of {b["expected_claims"]} intended claims,
    returned {b["returned_claims"]}, and identified the exact hidden inventory in
    {b["hidden"]} of {b["total"]} documents. A correct claim inside an otherwise
    incomplete document contributes only to the claim count.</p>""",
    )


def _review(root: Path, decisions: dict, scores: dict) -> tuple[dict, dict, dict]:
    """Match the follow-up to the frozen inputs, scoring code and references."""
    base = root / "feedback"
    index = sealed_read(base / "review.json")
    revised = sealed_read(base / "contracts.json")
    result = sealed_read(base / "results/scores.json")
    summary = sealed_read(base / "results/summary.json")
    if (
        index["original"] != decisions["artifact_sha256"]
        or index["order"] != run.old.transport._load(base)["ordered_sha256"]
        or revised["review"] != index["artifact_sha256"]
        or result["contracts"] != revised["artifact_sha256"]
        or summary["contracts"] != revised["artifact_sha256"]
        or result["reference"] != scores["reference"]
        or result["score_source"] != scores["score_source"]
        or result["tasks"].keys() != scores["tasks"].keys()
        or revised["tasks"].keys() != decisions["tasks"].keys()
    ):
        raise ValueError("Feedback review does not belong to this study")
    for k, original in decisions["tasks"].items():
        checked = revised["tasks"][k]
        if (
            original["quantities"] != checked["quantities"]
            or original["statements"].keys() != checked["statements"].keys()
        ):
            raise ValueError("Inventory or claim list changed")
        for n, row in original["statements"].items():
            current = checked["statements"][n]
            if row["relation"]["type"] == "influence":
                row = row | {
                    "relation": row["relation"]
                    | {"feedback": current["relation"]["feedback"]}
                }
            if row != {
                field: v for field, v in current.items() if field != "feedback_review"
            }:
                raise ValueError("A non-feedback field changed")
    return revised, result, summary["scores"]["documents"]


def _diagnosis(raw: dict, control: dict, scores: dict, later: dict) -> str:
    """Identify type and participant errors without using the qualifier as a proxy."""
    kinds = {}
    hidden = []
    previous = {
        f"{group}/{case}": row["scores"]["clarified"]["match"]
        for group in ("archive", "fresh")
        for case, row in sealed_read(
            run.old.ROOT / f"results/{group}/short-scores.json"
        )["tasks"].items()
    }
    for key, ref in control.items():
        predicted = raw[key]["statements"]
        if key.startswith("blind/"):
            names = scores[key]["expected_hidden"]
            if not names:
                continue
            found = sorted(
                n for n, q in raw[key]["quantities"].items() if q["group"] == "hidden"
            )
            hidden.append(
                [
                    key.split("/")[1],
                    ", ".join(names),
                    ", ".join(found) or "None",
                    scores[key]["force_lines"],
                ]
            )
        else:
            expected = ref["statements"]["m1"]["relation"]
            actual = predicted["m1"]["relation"]
            kind = expected["type"]
            counts = kinds.setdefault(kind, Counter())
            counts["total"] += 1
            counts["kind"] += expected["type"] == actual["type"]
            counts["basic"] += actual["type"] == "influence"
            counts["previous"] += previous[key]
            counts["reviewed"] += later[key]["match"]
            if kind == "influence":
                counts["pair"] += all(
                    expected.get(field) == actual.get(field)
                    for field in ("type", "source", "target", "delay")
                )
    rows = [
        [k, c["total"], c["kind"], c["basic"], c["previous"], c["reviewed"]]
        for k, c in sorted(kinds.items())
    ]
    influences = kinds["influence"]
    return _section(
        "Where the first pass failed",
        "<h3>36 highlighted passages · What kind of relationship?</h3>"
        + _table(
            [
                "Reference type",
                "Cases",
                "Correct type",
                "Read as influence",
                "Previous exact",
                "Exact after review",
            ],
            rows,
        )
        + f"""<p>For {influences["pair"]} of {influences["total"]} influences, 20B
        found the right source, endpoint and delay status. Counting those fields
        alone would overlook the extra feedback claim. Conversely a single
        influence omits information when a task specifies several roles,
        such as a stock, a loss rate and a regulator.</p>
        <h3>New documents · Did 20B list every named hidden quantity?</h3>"""
        + _table(
            ["Case", "Reference", "20B", "All statements located and classified"],
            hidden,
        )
        + """<p>The remaining new documents had no named hidden quantities.
        An incomplete dictionary can yield a well-formed but incorrect answer.
        For example, the pupil task names retinal activity (x) and muscle tension (y).
        Neither was listed. The next question could not select x → y.</p>""",
    )


def _followup(public, raw, audited, control, first, last, documents, count):
    """Separate a post-hoc question from the original experimental outcomes."""
    rows = []
    for group, name in GROUPS.items():
        base = first[group]
        later = last["summary"][group]
        old = (
            sealed_read(run.old.ROOT / f"results/{group}/short-scores.json")["summary"][
                "clarified"
            ]["match"]
            if group != "blind"
            else "—"
        )
        complete = (
            sum(
                _full_short(audited[k], control[k], s)
                for k, s in last["tasks"].items()
                if k.startswith(group + "/")
            )
            if group != "blind"
            else later["match"]
        )
        rows.append([name, base["total"], old, base["match"], later["match"], complete])
    _, initial, _ = report._read(run.old.ROOT / "results/archive/reviewed")
    rows.append(
        [
            "Existing documents",
            documents["texts"],
            report.metrics(list(initial.values()))["expanded"],
            first["documents"]["expanded"],
            documents["expanded"],
            "—",
        ]
    )
    table = _table(
        [
            "Set",
            "Cases",
            "Previous reader",
            "New reader",
            "Extra question",
            "All roles after review",
        ],
        rows,
    )
    q = [
        v["relation"]
        for t in raw.values()
        for v in t["statements"].values()
        if v["relation"]["type"] == "influence"
    ]
    found = sum(r["feedback"] == "nonlinear" for r in q)
    outcomes = Counter(
        v["feedback_review"].get("finding", "missing")
        for t in audited.values()
        for v in t["statements"].values()
        if "feedback_review" in v
    )
    positives = [
        k
        for k, c in control.items()
        if any(
            t["relation"].get("feedback") == "nonlinear"
            for t in c["statements"].values()
        )
    ]
    retained = sum(
        audited[k]["statements"]["m1"].get("feedback_review", {}).get("finding")
        == "required"
        for k in positives
    )
    key = "fresh/20b077951"
    lines = public[key]["data"]["lines"]
    before = raw[key]["statements"]["m1"]
    after = audited[key]["statements"]["m1"]
    inventory = _table(
        ["Symbol", "Description assigned by 20B", "Evidence"],
        [
            [n, row["phrase"], ", ".join(row["evidence"])]
            for n, row in raw[key]["quantities"].items()
        ],
    )
    text = "".join(f"<p>{escape(n)} · {escape(line)}</p>" for n, line in lines.items())
    b = last["summary"]["blind"]
    blind = [
        k
        for k, v in last["tasks"].items()
        if k.startswith("blind/") and v["expected_hidden"]
    ]
    coverage = sum(last["tasks"][k]["hidden"] for k in blind)
    return _section(
        "Exploratory check · Is nonlinear feedback explicitly required?",
        f"""
    <p>20B marked {found} of {len(q)} influences as requiring nonlinear feedback.
    After seeing this error, we asked one separate question on each of {count} affected
    documents. It showed the public wording and claim locations. The earlier names,
    endpoints and decisions were hidden. Only the feedback field could change.
    This reuses the same examples and costs additional calls.</p>
    {table}
    <p>20B reported the requirement absent {outcomes["absent"]} times, present
    {outcomes["required"]} times and unclear or missing
    {outcomes["unclear"] + outcomes["missing"]} times.
    Among the {len(positives)} short references that require nonlinear feedback,
    {retained} received a positive review. This measures the qualifier alone.
    A sentence identifier locates evidence but does not establish its meaning.</p>
    <p>After review, <b>{b["match"]}/{b["total"]} new documents</b> match in full.
    In total, {b["correct_claims"]}/{b["expected_claims"]} claims on the new
    documents match, with {b["correct_cited"]} also citing the intended sentence.
    Of the {len(blind)} documents naming hidden quantities, {coverage} have the
    full hidden inventory. A missing name restricts the choices at the next step.</p>
    <h3>The telescope</h3>{text}{inventory}
    <p>In the older experiment, the first answer chose U → Q but gave no citations
    for either quantity. Its clarification changed U to J. Here the description
    distinguishes three quantities that all appear in the first sentence.</p>"""
        + _table(
            ["Stage", "Statement"],
            [
                ["Control", _format(control[key]["statements"]["m1"])],
                ["First pass", _format(before)],
                ["After review", _format(after)],
            ],
        ),
    )


def render(root: Path) -> Path:
    public = run.cases(root)
    decisions = sealed_read(root / "contracts.json")
    perfect = sealed_read(root / "control/compiled.json")
    manual = sealed_read(root / "control/scores.json")
    scores = sealed_read(root / "results/scores.json")
    if (
        scores["contracts"] != decisions["artifact_sha256"]
        or manual["contracts"] != perfect["artifact_sha256"]
        or scores["reference"] != manual["reference"]
        or manual["tasks"].keys() != scores["tasks"].keys()
    ):
        raise ValueError("Changed outcomes or reference material")
    primary = sealed_read(root / "results/summary.json")
    if primary["contracts"] != decisions["artifact_sha256"]:
        raise ValueError("Wrong primary score summary")
    audited, later, docs = _review(root, decisions, scores)
    calls = []
    for phase in ("read", "bind"):
        plan = sealed_read(root / phase / "plan.json")
        for name in plan["map"]:
            status = Counter(
                v["status"]
                for v in run.old.transport.audit(root / phase / name).values()
            )
            calls.append(
                [phase, name, sum(status.values()), status["valid"], status["invalid"]]
            )
    status = Counter(
        s["status"] for s in run.old.transport.audit(root / "feedback").values()
    )
    count = sum(status.values())
    calls.append(
        [
            "Exploratory review",
            "Single batch",
            count,
            status["valid"],
            status["invalid"],
        ]
    )
    m = primary["scores"]
    comparison = _followup(
        public,
        decisions["tasks"],
        audited["tasks"],
        perfect["tasks"],
        m,
        later,
        docs,
        count,
    )

    def cases(group):
        return _cases(
            public,
            decisions["tasks"],
            scores["tasks"],
            perfect["tasks"],
            group,
            audited["tasks"],
            later["tasks"],
        )

    strict = Counter(
        k.split("/")[0]
        for k, row in scores["tasks"].items()
        if not k.startswith("blind/")
        and _full_short(decisions["tasks"][k], perfect["tasks"][k], row)
    )
    cards = "".join(
        f'<div class="stat"><b>{m[k]["match"]}/{m[k]["total"]}</b>{label}</div>'
        for k, label in GROUPS.items()
    )
    headers = ["Stage", "Batch", "Calls", "Valid JSON", "Invalid"]
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Reading scientific requirements</title><style>{report.STYLE}
    td{{overflow-wrap:anywhere}} summary{{padding:6px 0}}
    .stat{{color:white}} h3{{margin-top:1.7em}}</style><main>
    <header><small>PHASE C · CONTROLLED INTERPRETATION STUDY</small>
    <h1>From scientific prose to model requirements</h1>
    <p>Which quantity is which? Is an effect required, allowed or forbidden?
    Who influences whom? These decisions precede equation construction.</p>
    <small>ORIGINAL EXPERIMENT · EXACT AGREEMENT BEFORE REVIEW</small>
    <div class="grid">{cards}</div></header>
    {comparison}
    {_overview(root, manual["summary"], m, strict)}
    {_diagnosis(decisions["tasks"], perfect["tasks"], scores["tasks"], later["tasks"])}
    {cases("blind")}
    {_documents(root, decisions["artifact_sha256"], audited["artifact_sha256"])}
    {cases("fresh")}
    {cases("archive")}
    {_section("Generation receipts", _table(headers, calls))}
    </main></html>"""
    target = root / "REPORT.html"
    target.write_text(html, encoding="utf-8")
    return target


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=run.ROOT)
    print(render(cli.parse_args().root))
