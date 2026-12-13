"""Show differences in public interpretations without exposing model reasoning."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import role_constraints
from scripts import sequence_public_contract as seq
from scripts.report_public_interpretation import STYLE, _detail, _name, _table


def _different(reply: dict, expected: dict) -> list:
    """Show each contract field only once, even if a single clause failed."""
    rows = []
    for key, value in expected.items():
        if isinstance(value, dict):
            for field, want in value.items():
                got = reply.get(key, {}).get(field)
                if got != want:
                    rows.append([key + "." + field, got, want])
        elif reply.get(key) != value:
            rows.append([key, reply.get(key), value])
    return rows


def _requests(root: Path, key: str) -> str:
    """Display delivered messages and allowed choices for review."""
    notes = ""
    for name in seq.STEPS:
        path = root / name
        if not (path / "index.json").exists():
            continue
        index = sealed_read(path / "index.json")
        plan = seq.transport.worker.load_manifest(path)
        if index["requests"] != plan["sha256"]:
            raise ValueError("Mismatched request")
        for field, label in index["tasks"][key]["calls"].items():
            system, task = plan["requests"][label]["messages"]
            payload = json.loads(task["content"])
            text = payload.pop("task")
            notes += _detail(
                f"Request · {field}",
                system["content"]
                + "\n\n"
                + text
                + "\n\n"
                + json.dumps(payload, ensure_ascii=False, indent=2),
            )
    return notes


def _measures(reply: dict, expected: dict) -> dict[str, tuple[int, int]]:
    """Distinguish whole mechanism matches from partial field credit."""
    bad = {row[0] for row in _different(reply, expected)}
    clauses = [k for k in expected if k.startswith("m")]
    return {
        "Input use": (
            sum("inputs." + n not in bad for n in expected["inputs"]),
            len(expected["inputs"]),
        ),
        "Initialization": (int("initialization" not in bad), 1),
        "Complete mechanisms": (
            sum(not any(f.startswith(k + ".") for f in bad) for k in clauses),
            len(clauses),
        ),
        "All earlier fields correct": (int(not bad), 1),
    }


def _progress(root: Path, prompts: dict, previous: dict, first: dict) -> str:
    """Show actual completed steps separately while later requests are pending."""
    folder = root / "inventory"
    ids = sealed_read(folder / "index.json")["tasks"]
    inventory = seq.transport.responses(folder)
    if not inventory:
        return ""
    init = root / "initialization"
    policies = {}
    if (init / "index.json").exists():
        calls = sealed_read(init / "index.json")["tasks"]
        answers = seq.transport.responses(init)
        for k, item in calls.items():
            ref = item["calls"].get("initialization")
            policies[k] = answers.get(ref, {}).get("initialization")
    rows = []
    for key, (task, _, data) in prompts.items():
        column = inventory.get(ids[key]["calls"]["inventory"])
        if not column:
            continue
        wrong = seq.inventory_errors(seq.common_prompt._roles(data), column)
        expected = previous[task]["audit"]["expected"]
        uses = [
            f"{name} = {column[name]}"
            for name, val in expected["inputs"].items()
            if column[name] != "input_" + val
        ]
        rows.append(
            [
                first[task]["label"] + (" (probe)" if task != key else ""),
                f"{len(column) - len(wrong)}/{len(column)}",
                ", ".join(wrong) or "—",
                ", ".join(uses) or "—",
                policies.get(key) or "Awaiting valid reply",
                expected["initialization"],
            ]
        )
    return "<h3>Completed steps</h3>" + _table(
        [
            "Text",
            "Column types",
            "Type errors",
            "Input use disagreements",
            "20B initialization",
            "Review label",
        ],
        rows,
    )


def render(root: Path = seq.ROOT) -> Path:
    """Report older answers separately from new measurements and wording probes."""
    first = sealed_read(seq.prior.REFERENCE.parent / "scores.json")["tasks"]
    previous = sealed_read(seq.prior.ROOT / "review.json")["tasks"]
    complete = (root / "review.json").exists()
    new = {}
    if complete:
        frozen = sealed_read(root / "frozen.json")
        review = sealed_read(root / "review.json")
        if review["frozen"] != frozen["artifact_sha256"]:
            raise ValueError("Different frozen answers")
        new = frozen["tasks"]
    status = "Complete" if complete else "Awaiting sequential results"
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>From text to requirements</title><style>{STYLE}</style><main>
    <header><small>PHASE C / PUBLIC REQUIREMENTS</small>
    <h1>What did the interpreter miss?</h1><p>{status}</p>
    <p>Eight distinct public prompts from twelve development variants.
    Two additional wording probes are scored separately.
    No model fitting, validation or test scores enter the questions.</p></header>
    <section><h2>How to read these comparisons</h2>
    <p>One call and parallel both used the full text and declared channel groups.
    Sequential starts with ungrouped names, then passes the inventory to
    initialization and both decisions to each mechanism question. The runtime
    reports incorrect groups to the next stage and counts the original errors.
    It uses sections A and B where available and retains the shared initialization
    instructions at the second step. It keeps unstructured tasks in full.</p>
    <p>Counts show agreement with the earlier field labels. The categories
    include a possible baseline for construction, even when optional in the task.
    One misunderstood relation may affect several fields. The new experiment
    also changes instructions and answer options. Its first stage adds a column
    classification check outside the previous field count.</p>"""
    sections, rows, probes = [], [], []
    counts = {"one": [0, 0], "parallel": [0, 0], "sequential": [0, 0]}
    metrics = {name: [] for name in counts}
    prompts = seq.cases()
    page += _progress(root, prompts, previous, first)
    for key, (ref, text, data) in prompts.items():
        old = first[ref]
        earlier = previous[ref]
        expected = earlier["audit"]["expected"]
        label = old["label"]
        probe = key != ref
        try:
            rules = role_constraints.bind(text, data)
            rule = "Agreement" if rules == expected else "Different"
        except ValueError as exc:
            rule = "Abstained"
            rules = str(exc)
        notes = f"<article><small>{escape(label)}</small><h2>{escape(_name(ref))}"
        notes += (" · wording change" if probe else "") + "</h2>"
        notes += _detail("Task text", text)
        summary = [label, _name(ref)]
        for name, case in [
            ("one", old),
            ("parallel", earlier),
            ("sequential", new.get(key)),
        ]:
            if probe and name != "sequential":
                continue
            if case is None:
                summary.append("Pending")
                continue
            diff = _different(case["reply"], expected)
            n = len(earlier["audit"]["field_matches"])
            if not probe:
                counts[name][0] += n - len(diff)
                counts[name][1] += n
                metrics[name].append(_measures(case["reply"], expected))
            summary.append(f"{n - len(diff)}/{n}")
            notes += f"<h3>{name.capitalize()}</h3>"
            notes += (
                _table(["Field", "20B", "Review label"], diff)
                if diff
                else "<p>All fields agree.</p>"
            )
            if name == "sequential":
                notes += _detail("Unmodified inventory and compilation", case)
        if complete:
            case = new[key]
            errors = case.get("inventory_errors")
            summary += [
                "Invalid" if errors is None else ", ".join(errors) or "OK",
                case["status"],
            ]
        else:
            summary += ["Pending", "Pending"]
        summary.append(rule)
        (probes if probe else rows).append(summary)
        notes += _detail("Review labels", expected) + _detail(
            "Rule-based reading", rules
        )
        sections.append(notes + _requests(root, key) + "</article>")
    labels = ["ID", "Prompt"]
    end = ["Sequential", "Column groups", "Compilation", "Rules"]
    scores = []
    for key in metrics["one"][0]:
        score = [key]
        for group in metrics.values():
            total = sum(item[key][1] for item in group)
            hits = sum(item[key][0] for item in group)
            score.append(f"{hits}/{total}" if total else "Pending")
        scores.append(score)
    page += _table(["Original texts", "One call", "Parallel", "Sequential"], scores)
    page += "<h3>Field counts by prompt</h3>"
    page += _table([*labels, "One call", "Parallel", *end], rows)
    page += "<p>" + escape(
        " · ".join(f"{k} {a}/{b}" for k, (a, b) in counts.items() if b)
    )
    page += "</p><h3>Wording probes</h3><p>These two examples were chosen because "
    page += (
        "the rule-based reading failed. They are stress tests. They do not estimate "
    )
    page += "a general failure rate. The original tasks stay unchanged.</p>"
    page += "".join(f"<p>{escape(a)} → {escape(b)}</p>" for a, b in seq.PROBES)
    page += (
        _table(labels + end, probes)
        + "</section>"
        + "".join(sections)
        + "</main></html>"
    )
    out = root / "REPORT.html"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(page)
    tmp.replace(out)
    return out


if __name__ == "__main__":
    print(render())
