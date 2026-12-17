"""Compare the two readings on paired public passages and inspect their ledgers."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import staged_reader as reader
from scripts import report_formal_reader as previous
from scripts import run_staged_reader as run
from scripts import score_staged_reader as scoring

ARMS = scoring.ARMS
GROUPS = {
    "novel": "New mixed specifications",
    "blind": "Earlier influence specifications",
    "archive": "First highlighted passages",
    "fresh": "Later highlighted passages",
    "documents": "Existing full documents",
}
NAMES = {"whole": "Whole", "serial": "Sentence"}
_table = previous._table
_detail = previous._detail
_section = previous._section


def _paired(rows: dict, keys: list[str], field: str = "exact") -> list[int]:
    """Count wins in both directions on the same documents."""
    counts = Counter(tuple(rows[a][key][field] for a in ARMS) for key in keys)
    return [
        counts[condition]
        for condition in ((True, True), (True, False), (False, True), (False, False))
    ]


def _locations(public: dict, rows: dict, contracts: dict) -> str:
    """Assess claim location and isolate errors given the reference lines."""
    records = []
    for group in ("blind", "novel"):
        for arm in ARMS:
            counts = Counter()
            for key, score in rows[arm].items():
                if not key.startswith(group + "/"):
                    continue
                lines = set(public[key]["data"]["lines"])
                expected = {x["evidence"][0]: x for x in score["expected"]}
                predicted = {
                    x["evidence"][0]: x
                    for x in contracts[arm][key]["statements"].values()
                }
                if (
                    len(expected) != len(score["expected"])
                    or len(predicted) != score["returned_claims"]
                ):
                    raise ValueError("Location comparison needs one claim per sentence")
                correct = sum(
                    i in predicted and scoring._roles(predicted[i]) == scoring._roles(x)
                    for i, x in expected.items()
                )
                counts.update(
                    target=len(expected),
                    located=len(expected.keys() & predicted.keys()),
                    background=len(lines - expected.keys()),
                    extra=len(predicted.keys() - expected.keys()),
                    roles=correct,
                    semantic=score["correct_cited"],
                    complete=score["hidden"]
                    and score["correct_cited"] == len(expected),
                    cases=1,
                )
            records.append(
                [
                    GROUPS[group],
                    NAMES[arm],
                    f"{counts['located']}/{counts['target']}",
                    f"{counts['extra']}/{counts['background']}",
                    counts["roles"],
                    counts["semantic"],
                    f"{counts['complete']}/{counts['cases']}",
                ]
            )
    return _section(
        "What happened without highlights?",
        """<p>Both readers found every requirement. They also labelled almost
        every definition as a requirement. In the pupil example, both retained
        the two hidden quantities and the correct delayed x → y and y → d
        relationships. They also inferred l → d from a list of input and output
        quantities, and another x → y from a list of unobserved quantities.</p>"""
        + _table(
            [
                "Cohort",
                "Reader",
                "Requirements found",
                "Other lines selected",
                "Right roles",
                "Right claims",
                "If extra lines ignored",
            ],
            records,
        )
        + """<p>The last three columns look only at the reference locations.
        Roles require the right type and participants. A right claim also needs
        the right obligation and qualifiers. The last column requires all those
        claims and the right hidden inventory. This post-hoc diagnostic ignores
        other lines and runtime flags. It uses the answer key and does not
        represent autonomous performance. Earlier decisions may already have
        influenced the later ones.</p>""",
    )


def _scoreboard(rows: dict, usage: dict) -> str:
    scores, pairs = [], []
    total = Counter()
    for group, label in GROUPS.items():
        keys = [k for k in rows["whole"] if k.startswith(group + "/")]
        pairs.append([label, *_paired(rows, keys)])
        for arm in ARMS:
            records = [rows[arm][k] for k in keys]
            u = Counter()
            for k in keys:
                u.update(usage[arm][k])
            total.update(u)
            hits = sum(x["correct_claims"] for x in records)
            needed = sum(x["expected_claims"] for x in records)
            emitted = sum(x["returned_claims"] for x in records)
            scores.append(
                [
                    label,
                    NAMES[arm],
                    f"{sum(x['exact'] for x in records)}/{len(keys)}",
                    f"{hits}/{needed}",
                    emitted,
                    u["calls"],
                    f"{u['tokens']:,}",
                    u["invalid"],
                ]
            )
    comparison = _table(
        [
            "Cohort",
            "Reader",
            "Exact",
            "Matched / expected claims",
            "Returned",
            "Calls",
            "Tokens",
            "Invalid",
        ],
        scores,
    )
    paired = _table(["Cohort", "Both", "Only whole", "Only sentence", "Neither"], pairs)
    return _section(
        "Paired results",
        f"""<p><b>{total["calls"]:,} requests</b> to GPT-OSS-20B.
    {total["invalid"]} failed validation, including {total["provider_error"]} provider
    errors and {total["reserved"]} unconfirmed calls. {total["unknown_usage"]}
    were missing token counts. Tokens include prompts and generated tokens.</p>
    {comparison}
    <p>Exact agreement requires the entire answer for one case. Individual
    claim counts can include correct parts of an incomplete answer. Counts
    of returned claims include extra claims. For existing documents, claims
    are the positive mechanisms projected into the earlier constructor.</p>
    <h3>Where did reading order change the outcome?</h3>{paired}
    <p>Each column counts documents with that pattern of exact agreement.
    The reader receives the same quantity groups and location hints in both
    runs. The sentence version costs additional calls. The two versions also
    differ in how they preserve context. This comparison does not isolate
    context length from all other factors.</p>""",
    )


def _diagnosis(rows: dict, raw: dict) -> str:
    short = [k for k in rows["whole"] if k.split("/")[0] in scoring.SHORT]
    by_type = []
    for kind in reader.KINDS:
        keys = [
            k
            for k in short
            if rows["whole"][k]["expected"][0]["relation"]["type"] == kind
        ]
        if not keys:
            continue
        for arm in ARMS:
            sample = [rows[arm][k] for k in keys]
            by_type.append(
                [
                    kind,
                    NAMES[arm],
                    len(keys),
                    sum(x["force"] for x in sample),
                    sum(kind in raw[arm][k] for k in keys),
                    sum(x["roles"] for x in sample),
                    sum(x["exact"] for x in sample),
                ]
            )
    fields = []
    for group in ("blind", "novel"):
        for arm in ARMS:
            sample = [v for k, v in rows[arm].items() if k.startswith(group + "/")]
            hidden = [v for v in sample if v["expected_hidden"]]
            fields.append(
                [
                    GROUPS[group],
                    NAMES[arm],
                    len(sample),
                    f"{sum(v['hidden'] for v in hidden)}/{len(hidden)}"
                    if hidden
                    else "—",
                    *[
                        sum(x[f] for x in sample)
                        for f in (
                            "force_lines",
                            "type",
                            "roles",
                            "claims_match",
                            "supported",
                            "wrong_accepted",
                        )
                    ],
                ]
            )
    documents = []
    for arm in ARMS:
        for key, x in rows[arm].items():
            if not key.startswith("documents/"):
                continue
            _, name, version = key.split("/")
            documents.append(
                [
                    previous.report._name(name),
                    version,
                    NAMES[arm],
                    previous.report._differences(x["comparison"]),
                    x["preview_size"],
                    "Yes" if x["wrong_preview"] else "",
                ]
            )
    return _section(
        "Where did information get lost?",
        "<h3>Highlighted passages · one relationship per case</h3>"
        + _table(
            [
                "Expected",
                "Reader",
                "Cases",
                "Obligation",
                "20B type",
                "All roles",
                "Exact",
            ],
            by_type,
        )
        + """<p>Type is the raw mechanism choice before binding. It is absent
        when the obligation stage skips the choice. An unclear answer can
        also arise later if a participant cannot be identified. Roles require
        the right type and all participant names. Timing and additional
        conditions enter the exact score.</p>
        <h3>Specifications without highlights</h3>"""
        + _table(
            [
                "Cohort",
                "Reader",
                "Cases",
                "Hidden names¹",
                "Locations + obligations",
                "Types",
                "Roles",
                "Claims",
                "Exact + citations",
                "Wrong, no flag",
            ],
            fields,
        )
        + """<p>¹ Among documents that actually name hidden quantities. Each
        other count requires all entries in that category to agree within a
        document. The last column counts erroneous readings with no runtime
        flag. Independent columns can fail for the same reason.</p>
        <h3>Full documents · training-only construction preview</h3>
        <p>The previous reader matched 15/16. Only the mechanism interpretation
        was replaced. The earlier locations, preparation, sign and input decisions
        remain in place, subject to compatibility checks. A preview shows how
        many candidate graphs would pass. No graph was fitted.</p>"""
        + _table(
            ["Task", "Wording", "Reader", "Differences", "Graphs", "Incorrect preview"],
            documents,
        ),
    )


def _ledger(root: Path, source: str, arm: str, calls: int) -> tuple[list[str], list]:
    """Display only schema-checked fields, excluding all private model reasoning."""
    decisions = []
    trace = []
    for i in range(calls):
        path = root / "job/receipts" / arm / f"{source}.{i:04d}.json"
        item = run.gpu._parse(path.read_bytes())
        event = item["input"]
        packet = event["request"]
        data = json.loads(packet["messages"][1]["content"])
        schema = packet["response_format"]["json_schema"]["schema"]
        answer = run.gpu._answer(item.get("response", {}), schema, reader.validate)
        if event["stage"] == "mechanism" and answer:
            decisions.append(answer["kind"])
        ids = data.get("focus", data.get("text", {}))
        trace.append(
            [
                event["stage"],
                ", ".join(ids),
                json.dumps(answer, ensure_ascii=False) if answer else "No valid answer",
            ]
        )
    return decisions, trace


def _example(
    key: str, task: dict, rows: dict, contracts: dict, traces: dict, notes: dict
) -> str:
    answers = [rows[a][key] for a in ARMS]
    outcomes = ["✓" if r["exact"] else "✗" for r in answers]
    lines = task["data"]["lines"]
    marks = {i for ids in (task["spans"] or {}).values() for i in ids}
    doc = "".join(
        f'<p class="{"focus" if n in marks else ""}"><b>{escape(n)}</b> {escape(s)}</p>'
        for n, s in lines.items()
    )
    expected = answers[0]["expected"]
    calls = []
    for arm, score in zip(ARMS, answers, strict=True):
        current = contracts[arm][key]
        calls.append(
            [
                NAMES[arm],
                " / ".join(map(previous._format, current["statements"].values()))
                or "None",
                ", ".join(score["issues"]) or "—",
            ]
        )
    truth = " / ".join(map(previous._format, expected)) or "None"
    title = key.split("/", 1)[1]
    if key.startswith("documents/"):
        release, v = title.split("/")
        title = previous.report._name(release) + " · " + v
    title = title + " · " + next(iter(lines.values()))[:85]
    traces_html = "".join(
        "<details><summary>"
        + NAMES[a]
        + " · per-call answers</summary>"
        + _table(["Question", "Sentences", "Reply"], traces[a][key])
        + "</details>"
        + _detail(NAMES[a] + " · compiled record", contracts[a][key])
        for a in ARMS
    )
    return (
        f"<details><summary>{outcomes[0]} &nbsp; {outcomes[1]} &nbsp; "
        f"{escape(title)}</summary>"
        + doc
        + _table(
            ["Reading", "Relationships", "Flags"], [["Reference", truth, "—"], *calls]
        )
        + _detail("Retained context in the sentence reader", notes[key])
        + traces_html
        + "</details>"
    )


def _continuation(root: Path, index: dict, rows: dict, usage: dict) -> str:
    """Identify every replacement and show the result excluding those pairs."""
    path = root / "bundle/prior.json"
    if not path.exists():
        return ""
    seed = run.gpu._parse(path.read_bytes())
    affected = set()
    replacements = []
    for name, original in seed["reserved"].items():
        item = run.gpu._parse((root / "job/receipts" / name).read_bytes())
        if run.gpu._encode(item["input"]) != run.gpu._encode(original["input"]):
            raise ValueError("Unmatched replacement request")
        call = item["input"]
        key = index[call["case"]]
        affected.add(key)
        replacements.append(
            [key, call["arm"], call["index"], call["stage"], item["status"]]
        )
    for name, original in seed["prior"].items():
        if run.gpu._encode(original) != (root / "job/receipts" / name).read_bytes():
            raise ValueError("Original response changed")
    sensitivity = []
    for group, title in GROUPS.items():
        keys = [
            k for k in index.values() if k.startswith(group + "/") and k not in affected
        ]
        sensitivity.append(
            [title, len(keys), *[sum(rows[a][k]["exact"] for k in keys) for a in ARMS]]
        )
    total = sum(v["calls"] for arm in usage.values() for v in arm.values())
    return _section(
        "Interruption and replacements",
        f"""<p>The first job hit an ACES file-count limit. The continuation
        reused {len(seed["prior"])} saved replies unchanged. For {len(replacements)}
        reservations there was no saved answer. Each received one replacement
        request with the identical input. The table above counts {total} final
        requests. At most {total + len(replacements)} could have reached the server.
        Token use for the original incomplete calls is unknown.</p>
        <p>Excluding both readings of any case with a replacement gives the
        following smaller, unevenly selected groups. This is a sensitivity
        check only.</p>"""
        + _table(
            ["Cohort", "Remaining pairs", "Whole exact", "Sentence exact"], sensitivity
        )
        + "<details><summary>Replaced requests</summary>"
        + _table(["Case", "Reader", "Call index", "Question", "Status"], replacements)
        + "</details>",
    )


def render(root: Path) -> Path:
    """Verify the frozen decisions and paired scoring before making the report."""
    frozen = run.freeze(root)
    index = sealed_read(root / "index.json")["map"]
    public = json.loads((root / "public.json").read_text())
    usage = json.loads((root / "usage.json").read_text())
    contracts, rows, stats, raw, traces = {}, {}, {}, {}, {}
    refs = None
    for arm in ARMS:
        c = sealed_read(root / arm / "contracts.json")
        result = sealed_read(root / arm / "results/scores.json")
        if (
            c["artifact_sha256"] != frozen["contracts"][arm]
            or result["contracts"] != c["artifact_sha256"]
            or result["tasks"].keys() != c["tasks"].keys()
            or (refs is not None and result["reference"] != refs)
        ):
            raise ValueError("Scores do not match the two frozen readings")
        refs = result["reference"]
        contracts[arm], rows[arm] = c["tasks"], result["tasks"]
        stats[arm] = {key: usage[arm][code] for code, key in index.items()}
        raw[arm], traces[arm] = {}, {}
        for code, key in index.items():
            raw[arm][key], traces[arm][key] = _ledger(
                root, code, arm, stats[arm][key]["calls"]
            )
    notes = json.loads((root / "serial/parsed.json").read_text())
    notes = {key: notes[code]["notes"] for code, key in index.items()}
    examples = []
    for group, label in GROUPS.items():
        cases = [
            (code, key) for code, key in index.items() if key.startswith(group + "/")
        ]
        cases.sort(key=lambda p: sum(rows[a][p[1]]["exact"] for a in ARMS))
        blocks = "".join(
            _example(k, public[n], rows, contracts, traces, notes) for n, k in cases
        )
        examples.append(
            _section(
                label,
                "<p>Whole · Sentence &nbsp; ✓ exact &nbsp; ✗ mismatch or unresolved</p>"
                + blocks,
            )
        )
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Four-stage interpretation</title><style>{previous.report.STYLE}
    td{{overflow-wrap:anywhere}} summary{{padding:4px 0}}
    .focus{{background:#edf6f3;padding:5px}}
    h3{{margin-top:1.5em}} details details{{margin-left:16px}}
    </style></head><body><main>
    <header><small>PHASE C · GPT-OSS-20B · PUBLIC SPECIFICATIONS</small>
    <h1>Should the interpreter read one sentence at a time?</h1>
    <p><b>Neither reader recovered a complete unhighlighted document.</b>
    Both correctly identified U → Q in the telescope passage. On the full
    documents, both trailed the earlier interpreter. Keep that version in place.</p>
    <p>Both readers identify the quantities, classify obligations, choose a
    mechanism and assign its participants. The whole reader sees the document
    each time. The sentence reader builds a dictionary incrementally, then
    interprets each requirement with the dictionary, selected context and the
    record of earlier decisions. A preselected passage can span several lines.</p>
    <p>The new mixed specifications are the fresh evaluation. The other
    examples have already informed development. Only the two short specification
    groups are unhighlighted. No validation or test trajectories were used.</p></header>
    {_scoreboard(rows, stats)}
    {_locations({key: public[code] for code, key in index.items()}, rows, contracts)}
    {_diagnosis(rows, raw)}
    {_continuation(root, index, rows, stats)}
    <section><h2>Individual decisions</h2><p>Open a case to see its original
    wording, the expected relationships and both readings. Highlighted text
    shows a supplied location hint. Every stage has its own answer record.</p></section>
    {"".join(examples)}</main></body></html>"""
    target = root / "REPORT.html"
    target.write_text(html, encoding="utf-8")
    return target


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=run.ROOT)
    print(render(cli.parse_args().root))
