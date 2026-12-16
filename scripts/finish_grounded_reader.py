"""Report paired readings and optionally collect an existing ACES batch."""

from __future__ import annotations

import argparse
import json
import time
from html import escape
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import report_role_reader as display
from scripts import run_grounded_reader as run
from scripts import score_grounded_reader as study


def _transfer(root: Path, index: dict, requests: dict) -> str:
    """Show only decisions linked to the frozen transfer review."""
    probe = sealed_read(root / "transfer-decisions.json")
    scores = sealed_read(root / "transfer-scores.json")
    if (
        scores["frozen"] != probe["artifact_sha256"]
        or probe["review"] != index["artifact_sha256"]
    ):
        raise ValueError("Transfer decisions changed")
    prompts = {
        key: json.loads(requests[name]["messages"][1]["content"])
        for name, (cohort, key, _) in index["map"].items()
        if cohort == "transfer"
    }
    rows, details = [], []
    for k, row in scores["tasks"].items():
        result = probe["tasks"][k]
        rows.append(
            [
                k,
                row["expected"],
                result["relation"]["kind"],
                "Yes" if row["match"] else "No",
                "Yes" if row["supported"] else "No",
                ", ".join(result["issues"]) or "—",
            ]
        )
        details.append(
            display._detail(
                k,
                {
                    "public text": prompts[k]["lines"],
                    "highlighted": prompts[k]["highlighted"],
                    "channels": prompts[k]["channels"],
                    "answer": result.get("raw"),
                    "review": row,
                },
            )
        )
    m = scores["summary"]
    return (
        "<section><h2>Unfamiliar descriptions</h2>"
        f"<p>{m['match']} of {m['total']} relationship assignments matched, "
        f"including {m['supported']} with the reviewed citations. "
        f"The reader made {m['unsupported_positive']} incorrect positive "
        "assignments that passed its symbol checks. These excerpts come with "
        "highlighted clauses. They test the relationship question alone.</p>"
        + display._table(
            [
                "Example",
                "Expected",
                "Returned",
                "All roles",
                "Cited",
                "Citation issues",
            ],
            rows,
        )
        + "<h3>Public excerpts and assignments</h3>"
        + "".join(details)
        + "</section>"
    )


def render(root: Path, previous: Path) -> Path:
    """Keep the deterministic replay visible after the fresh reviews arrive."""
    complete = (root / "summary.json").exists()
    path = root / ("summary.json" if complete else "runtime-only.json")
    summary = sealed_read(path)
    index = sealed_read(root / "review/index.json")
    manifest = run.transport._load(root / "review")
    if (
        summary["plan"] != index["artifact_sha256"]
        or index["requests"] != manifest["sha256"]
        or index["order"] != manifest["ordered_sha256"]
    ):
        raise ValueError("Different request batch")
    old, prior, ref = display._read(previous)
    groups = [("Previous 20B", prior)]
    arms = {"runtime": "Same replies + checks"}
    if complete:
        arms["combined"] = "Checks + new 20B reviews"
    supplement, changes = "", {}
    if complete and (root / "completion/summary.json").exists():
        extra = sealed_read(root / "completion/summary.json")
        record = sealed_read(root / "completion/changes.json")
        if (
            record["previous"] != summary["artifact_sha256"]
            or extra["trace"] != record["artifact_sha256"]
        ):
            raise ValueError("Unlinked completion replay")
        changes = record["changes"]
        arms["completion"] = "One forced role · post hoc"
        summary["arms"]["completion"] = extra["paired"]
        probe = extra["transfer"]
        supplement = (
            "<section><h2>When is one correction forced?</h2>"
            "<p>After seeing the replies we tried changing one assignment at a "
            "time. We accept a change only when exactly one is legal and it "
            "identifies an unobserved quantity. For example, if both targets are "
            "already a regulator and its stock, a distinct removal rate cannot "
            "be either of them. The result depends on the assumed relationship "
            "type. It does not establish that type.</p>"
            "<p>This exploratory rule changed "
            f"{len(changes)} assignments across both studies. On the short "
            f"examples it produced {probe['match']}/{probe['total']} matches "
            f"and {probe['supported']} with citations. The detailed short-example "
            "scores below retain the original decisions.</p>"
            + display._detail("Inspect every proposed correction", changes)
            + "</section>"
        )
    for arm, label in arms.items():
        current, scores, reference = display._read(root / arm)
        if (
            reference != ref
            or current.keys() != old.keys()
            or any(
                item["text"] != old[k]["text"]
                or scores[k]["label"] != prior[k]["label"]
                for k, item in current.items()
            )
        ):
            raise ValueError("Different cohort or reference")
        if (
            summary["arms"][arm]["hash"]
            != sealed_read(root / arm / "interpretations.json")["artifact_sha256"]
        ):
            raise ValueError("Summary covers a different replay")
        groups.append((label, scores))
    calls = {}
    for name, (cohort, key, slot) in index["map"].items():
        if cohort == "paired":
            change = changes.get(f"{key}/{slot}")
            effective = (current[key]["reviews"] or {}).get(slot)
            calls.setdefault(key, {})[slot] = {
                "request": manifest["requests"][name],
                "answer": change["before"] if change else effective,
                "post hoc correction": effective if change else None,
                "audit": current[key]["checks"].get(slot),
            }
    table, panels = [], []
    for key in sorted(current, key=lambda k: (scores[k]["expanded_exact"], k)):
        item, row = current[key], scores[key]
        task, variant = key.rsplit("/", 1)
        title = display._name(task) + " · " + display.VARIANTS[variant]
        table.append(
            [
                title,
                *[
                    "Yes" if group[key]["expanded_exact"] else "No"
                    for _, group in groups
                ],
                display._differences(row),
                display._preview(item, row),
            ]
        )
        panels.append(
            display._panel(
                title, item | {"questions": calls.get(key, {})}, row, old[key]
            )
        )
    totals = []
    for label, group in groups:
        readings = list(group.values())
        m = display.metrics(readings)
        variants = [
            sum(v["expanded_exact"] for k, v in group.items() if k.endswith("/" + name))
            for name in display.VARIANTS
        ]
        totals.append(
            [
                label,
                *variants,
                display._ratio(m["expanded"], len(group)),
                sum(v["supported"] for v in readings),
                display._ratio(*m["input_use"]),
                m["constructed"],
                m["incorrect_previews"],
            ]
        )
    status = (
        "New replies included"
        if complete
        else "Saved replies only · Fresh requests await collection"
    )
    document = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Public requirements · 20B interpretation</title>
    <style>{display.STYLE}</style><main>
    <header><small>PHASE C · DEVELOPMENT · {escape(status)}</small>
    <h1>Can we trust the interpretation before constructing equations?</h1>
    <p>Each task appears twice. A match requires all reviewed input rules, initial
    conditions, signs and mechanism roles. The citation check additionally requires
    the reviewed passages. It cannot prove that a mechanism is true.</p></header>
    <section><h2>What each step contributes</h2>
    {
        display._table(
            [
                "Reader",
                "Originals",
                "Rewrites",
                "All correct",
                "Also cited",
                "Input use",
                "Previews",
                "Previews with errors",
            ],
            totals,
        )
    }
    <p>The runtime uses existing 20B answers first. It can restore a named
    baseline, join parts of one explicitly numbered balance and check whether
    a sign applies to a measured quantity. A disputed regulator can block a
    graph until an independent reading identifies the actor and its source.</p>
    <p>A preview counts one text with at least one candidate equation. Some
    correctly identified relationships still lack a compatible constructor.
    These are development results. No fits or forecast scores were used.</p></section>
    {supplement}<section><h2>Which readings changed?</h2>
    {
        display._table(
            [
                "Task and wording",
                *[label for label, _ in groups],
                "Latest comparison",
                "Latest preview",
            ],
            table,
        )
    }</section>
    {_transfer(root, index, manifest["requests"]) if complete else ""}
    <section><h2>Evidence by task</h2><p>Open a text to inspect the old and new
    assignments, source clauses and review questions. A null answer means no
    valid reply is available in this report.</p>{"".join(panels)}</section>
    </main></html>"""
    target = root / "REPORT.html"
    tmp = target.with_suffix(".html.tmp")
    tmp.write_text(document, encoding="utf-8")
    tmp.replace(target)
    return target


def finish(root: Path, fetch: bool = False, wait_minutes: int = 0) -> Path:
    """Never submit or resubmit. Wait only for the already staged manifest."""
    if wait_minutes:
        if not 0 < wait_minutes <= 1440:
            raise ValueError("Wait at most one day")
        run.earlier.study.controller.wait_until_complete(
            root / "review", time.monotonic() + 60 * wait_minutes
        )
        fetch = True
    result = study.score(root, fetch)
    if wait_minutes and not result["complete"]:
        raise RuntimeError("Incomplete result after collection")
    print(result["arms"], flush=True)
    return render(root, run.earlier.ROOT)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=run.ROOT)
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--wait-minutes", type=int, default=0)
    args = cli.parse_args()
    print(finish(args.root, args.fetch, args.wait_minutes))
