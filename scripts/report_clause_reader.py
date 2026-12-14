"""Compare the clause experiment with the same texts in the previous 20B study."""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.prompt_20b_transport import _load as load_manifest
from scripts.report_public_interpretation import STYLE, _detail, _name, _table
from scripts.score_prose_reader import metrics

VARIANTS = {"original": "Original", "independent": "Reworded"}


def _study(root: Path) -> tuple[dict, dict]:
    """Load only linked scores and frozen interpretations."""
    answers = sealed_read(root / "interpretations.json")
    score = sealed_read(root / "comparison.json")
    if (
        score["readings"] != answers["artifact_sha256"]
        or score["tasks"].keys() != answers["tasks"].keys()
        or not score["tasks"]
    ):
        raise ValueError("Mismatched answers and scores")
    return answers, score["tasks"]


def _prompts(root: Path, answers: dict, *, shared: Path | None = None) -> dict:
    """Collect the public requests from the same stage manifests as the replies."""
    prompts = defaultdict(dict)
    for stage, usage in answers["usage"].items():
        if not usage:
            continue
        if not re.fullmatch(r"[A-Za-z0-9_-]+", stage):
            raise ValueError("Invalid stage name")
        folder = (shared if shared and stage == "extract" else root) / stage
        index = sealed_read(folder / "index.json")
        manifest = load_manifest(folder)
        if (
            index["artifact_sha256"] != answers["indices"][stage]
            or index["requests"] != manifest["sha256"]
            or usage.keys() != manifest["requests"].keys()
            or index.get("ordered_sha256") != manifest.get("ordered_sha256")
        ):
            raise ValueError("Mismatched prompts and replies")
        for key, record in index["tasks"].items():
            for role, label in record["calls"].items():
                prompts[key][f"{stage} / {role}"] = manifest["requests"][label]
    return prompts


def _ratio(n: int, total: int) -> str:
    return f"{n}/{total} ({n / total:.0%})" if total else "—"


def _comparison(before: dict, after: dict) -> str:
    rows = []
    for variant, name in VARIANTS.items():
        for label, records in (("Previous", before), ("Clauses", after)):
            group = metrics(
                [r for k, r in records.items() if k.endswith("/" + variant)]
            )
            hits, found, expected = group["mechanisms"]
            rows.append(
                [
                    name,
                    label,
                    _ratio(hits, found),
                    _ratio(hits, expected),
                    _ratio(*group["input_use"]),
                    _ratio(group["init"], group["texts"]),
                    _ratio(group["expanded"], group["texts"]),
                    group["new_correct"],
                    group["incorrect_previews"],
                ]
            )
    return _table(
        [
            "Wording",
            "Reader",
            "Precision",
            "Recall",
            "Input use",
            "Initialization",
            "Full match",
            "Fallbacks matched",
            "Previews in error",
        ],
        rows,
    )


def _costs(previous: dict, current: dict) -> str:
    rows = []
    for label, study in (("Previous", previous), ("Clauses", current)):
        usage = study["usage"]
        calls = [item for batch in usage.values() for item in batch.values()]
        for name, items in [(k, list(v.values())) for k, v in usage.items()] + [
            ("Total", calls)
        ]:
            tokens = [r.get("usage", {}).get("total_tokens") for r in items]
            rows.append(
                [
                    label,
                    name,
                    len(items),
                    sum(r["status"] == "valid" for r in items),
                    f"{sum(n for n in tokens if n is not None):,}",
                    tokens.count(None),
                ]
            )
    return _table(
        ["Reader", "Stage", "Calls", "Schema valid", "Known tokens", "Unknown usage"],
        rows,
    )


def _citations(decision: dict) -> str:
    """Pair every cited field with the exact text attributed to it."""
    rows = []
    for group, value in decision.get("evidence", {}).items():
        if not isinstance(value, dict):
            continue
        entries = {group: value} if "quote" in value else value
        for key, item in entries.items():
            if isinstance(item, dict) and item.get("quote"):
                rows.append(
                    [
                        key if key == group else f"{group} / {key}",
                        item.get("value", item.get("kind")),
                        ", ".join(item["evidence"])
                        if isinstance(item["evidence"], list)
                        else item["evidence"],
                        item["quote"],
                    ]
                )
    if not rows:
        return "<p>No cited claims were assembled.</p>"
    return _table(["Claim", "Decision", "ID", "Cited text"], rows)


def _requests(prompts: dict) -> str:
    """Keep the instructions readable and the precise request available for audit."""
    parts = ["<details><summary>20B requests and schemas</summary>"]
    for title, request in prompts.items():
        text = "\n\n".join(message["content"] for message in request["messages"])
        parts.append(_detail(title, text))
    parts.append(_detail("Complete structured requests", prompts))
    return "".join(parts) + "</details>"


def _panel(name: str, record: dict, row: dict, old: dict, prompts: dict) -> str:
    decision = record["decision"]
    verdict = "Full match" if row["expanded_exact"] else "Review"
    issues = [n for n, ok in row["additional"].items() if not ok]
    disagreements = {
        "input use": [n for n, ok in row["inputs"].items() if not ok],
        "initial policy differs": not row["init"],
        "other discrepancies": issues,
        "missing mechanisms": row["missing"],
        "extra mechanisms": row["extra"],
        "agreement ignoring the optional baseline": row["without_baseline"],
        "predicted roles": decision.get("reply"),
        "reference roles": row["label"],
        "issues": decision.get("issues"),
        "duplicate replay": record.get("replay"),
    }
    reason = escape(decision.get("reason") or row["status"])
    preview = len(decision.get("construction", {}).get("shortlist", []))
    clauses = record["clauses"]
    ids = sorted(clauses, key=lambda name: int(name[1:]))
    wording = "\n".join(f"{key}   {clauses[key]}" for key in ids)
    return (
        f"<details><summary>{name} · {verdict} · "
        f"{row['correct']}/{row['expected']} mechanisms matched · "
        f"{len(row['extra'])} extra</summary>"
        f"<p>Earlier reader matched {old['correct']}/{old['expected']} mechanisms. "
        f"Current construction preview produced {preview} candidates.</p>"
        f"<p>{reason}</p>"
        + _citations(decision)
        + _detail("Missing and extra roles, policy errors and reference", disagreements)
        + _detail("Source clauses", wording)
        + _detail("20B replies", record["raw"])
        + _requests(prompts)
        + "</details>"
    )


def _duplicates(study: dict, scores: dict) -> str:
    """Display strict scores first and isolate the after-the-fact replay."""
    rows = []
    for key, row in scores.items():
        if "replay" not in row:
            continue
        replay = row["replay"]
        task, variant = key.rsplit("/", 1)
        rows.append(
            [
                _name(task),
                VARIANTS[variant],
                ", ".join(study["tasks"][key]["replay"]["duplicates"]),
                row["returned"],
                replay["returned"],
                "Yes" if replay["expanded_exact"] else "No",
                "Yes" if replay["candidate"] else "No",
            ]
        )
    if not rows:
        return ""
    table = _table(
        [
            "Task",
            "Wording",
            "Repeated items",
            "Before",
            "After",
            "Full match after",
            "Preview after",
        ],
        rows,
    )
    return f"""<section><h2>What if we count identical claims once?</h2>
    <p>This separate exploratory replay removes a repeated claim only if the
    cited IDs, type and every channel role match. It preserves all other claims.
    It uses the saved answers and does not change the primary scores.</p>
    {table}</section>"""


def _support(root: Path, study: dict, scores: dict) -> str:
    """Report evidence locations separately from record-level label agreement."""
    path = root / "citations.json"
    if not path.exists():
        return ""
    audit = sealed_read(path)
    if (
        audit["readings"] != study["artifact_sha256"]
        or audit["tasks"].keys() != scores.keys()
    ):
        raise ValueError("Evidence audit differs from the frozen readings")
    rows = []
    complete = 0
    for key, audit_row in sorted(audit["tasks"].items()):
        task, variant = key.rsplit("/", 1)
        found, cited = audit_row["extracted"], audit_row["cited"]
        missing = [field for field, ok in cited.items() if not ok]
        exact = scores[key]["expanded_exact"]
        if exact and not missing:
            complete += 1
        rows.append(
            [
                _name(task),
                VARIANTS[variant],
                _ratio(sum(found.values()), len(found)),
                _ratio(sum(cited.values()), len(cited)),
                "Yes" if exact else "No",
                ", ".join(missing) or "—",
            ]
        )
    table = _table(
        [
            "Task",
            "Wording",
            "Located mechanisms",
            "Citations matched",
            "Full match",
            "Missing or unsupported citations",
        ],
        rows,
    )
    return f"""<section><h2>Did the reader find the supporting text?</h2>
    <p>Of {len(scores)} readings, {complete} matched all fields and located all
    the reviewed evidence. A separate agent reviewed the public text without
    seeing answers from either reader. Its list of acceptable passages can miss
    other valid citations. It was used only after the predictions were sealed.</p>
    <p>Located mechanisms counts the passages found before classification.
    Citation matches require a reviewed passage under the appropriate field
    or mechanism type. The separate full match column compares the field
    values and roles. These tests can disagree.</p>{table}</section>"""


def _control(root: Path, initial: dict, scores: dict, prompts: dict) -> str:
    """Check the paired requests and display the response-order comparison."""
    sub = root / "kind-first"
    if not (sub / "comparison.json").exists():
        return ""
    current, revised = _study(sub)
    if (
        scores.keys() != revised.keys()
        or initial["indices"]["extract"] != current["indices"]["extract"]
        or any(
            initial["tasks"][k]["raw"]["extract"]
            != current["tasks"][k]["raw"]["extract"]
            or revised[k]["label"] != scores[k]["label"]
            for k in scores
        )
    ):
        raise ValueError("Different extraction or reference for order control")
    ordered = _prompts(sub, current, shared=root)
    if prompts != ordered:
        raise ValueError("Different prompts or schema choices")
    # Dict equality above ignores order. Inspect the actual serialized keys too.
    pairs = 0
    for requests in ordered.values():
        for stage, request in requests.items():
            if not stage.startswith("resolve /"):
                continue
            pairs += 1
            schema = request["response_format"]["json_schema"]["schema"]
            if any(
                next(iter(v["properties"])) != "kind"
                for v in schema["properties"]["relation"]["anyOf"]
            ):
                raise ValueError("Kind must precede roles")
    if pairs != len(current["usage"]["resolve"]):
        raise ValueError("Unmatched follow-up count")

    rows, costs = [], []
    for label, records, run in [
        ("Alphabetical", scores, initial),
        ("Type first", revised, current),
    ]:
        group = metrics(list(records.values()))
        hits, found, expected = group["mechanisms"]
        collapsed = [record.get("replay", record) for record in records.values()]
        types = 0
        for k, score in records.items():
            reply = run["tasks"][k]["decision"].get("reply", {})
            wanted, returned = (
                Counter(v["kind"] for n, v in obj.items() if re.fullmatch(r"m\d+", n))
                for obj in (score["label"], reply)
            )
            types += (wanted & returned).total()
        rows.append(
            [
                label,
                _ratio(types, expected),
                _ratio(hits, expected),
                _ratio(hits, found),
                _ratio(hits, sum(r["returned"] for r in collapsed)),
                group["expanded"],
                sum(r["expanded_exact"] for r in collapsed),
                group["constructed"],
            ]
        )
        calls = run["usage"]["resolve"]
        kinds = Counter(
            r["relation"]["kind"] if r else "invalid"
            for case in run["tasks"].values()
            for r in case["raw"]["resolve"].values()
        )
        tokens = sum(r.get("usage", {}).get("total_tokens", 0) for r in calls.values())
        costs.append(
            [
                label,
                len(calls),
                kinds["unresolved"],
                kinds["no_requirement"],
                kinds["invalid"],
                f"{tokens:,}",
            ]
        )
    table = _table(
        [
            "Field order",
            "Type recall",
            "All roles recall",
            "All roles precision",
            "Precision after merging",
            "Full matches",
            "Full after merging",
            "Previews",
        ],
        rows,
    )
    cost = _table(
        [
            "Field order",
            "Calls",
            "Unresolved",
            "No requirement",
            "Invalid",
            "Known tokens",
        ],
        costs,
    )
    breakdown = []
    for key, item in revised.items():
        task, variant = key.rsplit("/", 1)
        record = item.get("replay", item)
        policies = []
        if not all(item["inputs"].values()):
            policies.append("input use")
        if not item["init"]:
            policies.append("initial policy")
        policies.extend(k for k, ok in item["additional"].items() if not ok)
        breakdown.append(
            [
                _name(task),
                VARIANTS[variant],
                _ratio(item["correct"], item["expected"]),
                len(record["extra"]),
                ", ".join(policies) or "—",
                "Yes" if record["expanded_exact"] else "No",
            ]
        )
    role_table = _table(
        [
            "Task",
            "Wording",
            "Roles",
            "Extra after merging",
            "Policy discrepancies",
            "Full after merging",
        ],
        breakdown,
    )
    section = f"""<section id="order"><h2>Does JSON field order affect the result?</h2>
    <p>This follow-up reuses every extraction. It repeats {pairs} role questions
    with the same messages, field names, alternatives, seed and sampling settings.
    Alphabetical order puts the area or baseline first for some mechanisms.
    The second run puts the mechanism type first for every alternative.
    There is one paired run. Generation can vary even under identical requests.</p>
    {table}{cost}<p>Token counts in this table cover the follow-ups only.
    A repeated citation can lead to identical requests. These calls share
    evidence and do not count as independent scientific tests.</p>
    <h3>Type first by task</h3>
    <p>Type recall ignores which channels play each role. The role check adds
    these assignments. Extra claims lower precision. Merging counts a repeated
    claim once only if every role and all citation IDs agree.</p>{role_table}"""
    for k, data in current["tasks"].items():
        task, variant = k.rsplit("/", 1)
        fields = {
            "alphabetical": initial["tasks"][k]["raw"]["resolve"],
            "type first": data["raw"]["resolve"],
            "reviewed roles": revised[k]["label"],
            "type first decision": data["decision"].get("reason"),
            "type first issues": data["decision"].get("issues"),
            "replay": revised[k].get("replay"),
        }
        name = f"{_name(task)} · {VARIANTS[variant]}"
        section += _detail(name, fields)
    return section + "</section>"


def render(root: Path, previous: Path) -> Path:
    """Create one portable HTML report, refusing comparisons across cohorts."""
    prior, old = _study(previous)
    current, new = _study(root)
    names = sorted({key.rsplit("/", 1)[0] for key in new})
    paired = {f"{name}/{v}" for name in names for v in VARIANTS}
    if (
        paired != new.keys()
        or paired != old.keys()
        or any(
            prior["tasks"][k]["text"] != current["tasks"][k]["text"]
            or new[k]["label"] != old[k]["label"]
            for k in paired
        )
    ):
        raise ValueError("A paired task, wording or reference label changed")
    prompts = _prompts(root, current)
    before, after = ({k for k in d if d[k]["expanded_exact"]} for d in (old, new))
    order = _control(root, current, new, prompts)
    jump = '<a href="#order">Response order experiment</a> · ' if order else ""
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Reading scientific requirements clause by clause</title>
    <style>{STYLE}details details{{margin-left:1em}}</style>
    <main><header><small>PHASE C / GPT-OSS-20B</small>
    <h1>Reading scientific requirements clause by clause</h1>
    <p>Before the field order experiment,
    full matches went from {len(before)} to {len(after)} of {len(new)} texts.
    The clause reader gained {len(after - before)} and lost {len(before - after)}.
    Each pair describes the same task in two wordings.</p>
    {jump}<a href="#review">Inspect claims and prompts</a> ·
    <a href="#usage">Compare token use</a></header>
    <section><h2>Where the readings agree with the reference</h2>
    <p>The previous reader had three mechanism slots. The new reader first
    selects passages for each required mechanism, with an empty list allowed.
    It answers separate questions about inputs and initial conditions, then
    receives a follow-up question for each selected mechanism.</p>
    <p>Precision counts correct mechanisms among those returned. Recall counts
    them among those expected. A match requires the type and all applicable
    roles. Full agreement also requires the input policy, initialization,
    explicit signs and a complete reading with no additional mechanisms.</p>
    {_comparison(old, new)}
    <p>Matched fallbacks are full matches that produced candidate equations
    where the existing rules abstained. A preview in error produced equations
    despite a discrepancy. These counts describe interpretation and construction
    only. No forecast is selected here.</p></section>
    {order}
    {_support(root, current, new)}
    {_duplicates(current, new)}
    <section id="review"><h2>Review each task</h2>
    <p>The automatic check can verify that a citation exists. Inspect the quoted
    text to judge whether it supports the claim. The decisions and reference
    roles appear separately from the original requests and replies.</p>"""
    for name in names:
        page += f"<article><h3>{escape(_name(name))}</h3>"
        for variant, title in VARIANTS.items():
            key = f"{name}/{variant}"
            page += _panel(
                title, current["tasks"][key], new[key], old[key], prompts[key]
            )
        page += "</article>"
    page += f"""</section><section id="usage"><h2>Calls and token use</h2>
    {_costs(prior, current)}</section></main></html>"""
    output = root / "REPORT.html"
    output.write_text(page, encoding="utf-8")
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("output/clause-reader-20261214"))
    cli.add_argument(
        "--previous", type=Path, default=Path("output/hybrid-public-reading-20261213")
    )
    args = cli.parse_args()
    print(render(args.root, args.previous))
