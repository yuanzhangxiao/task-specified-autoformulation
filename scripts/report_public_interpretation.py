"""Render the signed-off interpretation, training choices and diagnostic forecasts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import public_interpretation as pilot
from scripts.report_input_routes import _chart, title
from scripts.report_t2_meal_revision_policy import _table

STYLE = """
:root{--ink:#143147;--blue:#0a5e71;--mist:#e8f3f1}
*{box-sizing:border-box}
body{margin:0;background:#f3f5f7;color:var(--ink);font:16px/1.55 system-ui,sans-serif}
main{max-width:1230px;margin:auto;padding:20px}
header,section,article{background:white;margin:15px 0;border:1px solid #dce4ea;
border-radius:12px;padding:clamp(14px,3vw,32px)}
header{background:#123649;color:white}
header a{color:#bcebe0}a{color:var(--blue)}
header p{color:#e3f3f7}
h1,h2,h3{line-height:1.24;margin:0 0 .55em}h1{font-size:clamp(27px,4vw,41px)}
p{max-width:92ch}small{color:#537181}
header small{color:#a8ddda;letter-spacing:1.2px}
.scroll{overflow:auto}
table{border-collapse:collapse;font-size:14px;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:8px 12px;text-align:left;vertical-align:top;
border-bottom:1px solid #dce6ed}
th{background:var(--mist)}tr:hover td{background:#f4f8fb}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px;background:#f2f6f8;
padding:14px;border-radius:6px}summary{color:var(--blue);cursor:pointer;font-weight:600}
details{margin:12px 0}img{width:100%;min-width:700px}
.grid{display:flex;flex-wrap:wrap;gap:16px;margin:25px 0}
.stat{flex:1;min-width:140px;border-left:3px solid #59baab;padding-left:14px}
.stat b{font-size:30px;display:block;font-weight:650}
.caption{font-size:14px;color:#526876}.bad{color:#903911}
"""


def _num(x):
    return "—" if x is None else f"{x:.6g}"


def _detail(label, data):
    text = (
        data
        if isinstance(data, str)
        else json.dumps(data, indent=2, ensure_ascii=False)
    )
    return (
        f"<details><summary>{escape(label)}</summary>"
        f"<pre>{escape(text)}</pre></details>"
    )


def _name(t):
    return (
        title(t)
        .replace("anonymous system task canonical obfuscated", "Anonymous balance")
        .replace("anonymous system task canonical opaque", "Opaque device")
        .replace("anonymous system ", "Anonymous ")
        .replace("canonical obfuscated ", "")
        .replace("perturbed obfuscated ", "perturbed ")
        .replace("detention independent noise", "Disconnected storage, noise ")
    )


def _status(c):
    if c.get("verified"):
        return "Verified"
    if c["stage"] == "selected":
        return "Review or rollout failed"
    if c["stage"] == "training":
        return "No passing fit" if c["fits"] else "No candidate"
    if c["detail"] == "Undetermined fixed geometry":
        return "Storage relation unresolved"
    return c["detail"]


def _intervention(root, receipts, exp):
    """Display the measured contrast behind a single-event admission decision."""
    records = []
    for k in dict.fromkeys(["original", "refit", exp["decision"]["nominated"]]):
        if not k:
            continue
        label = f"{exp['request']}-{k}"
        arm = sealed_read(root / "grid" / "arms" / f"{label}.json")
        if arm["artifact_sha256"] != receipts[label]:
            raise ValueError("Intervention evidence differs from the training freeze")
        inputs = arm["result"]["audit"].get("input_use", {})
        for name, info in inputs.items():
            for pair in info.get("contrast", {}).get("pairs", []):
                records.append(
                    [
                        "20B nomination" if k in exp["menu"] else k,
                        name,
                        info["comparison_target"],
                        f"{pair['on']} - {pair['off']}",
                        _num(pair["peak_time"]),
                        _num(pair["observed"]),
                        _num(pair["predicted"]),
                        _num(pair["rmse"]),
                        _num(pair["rms"]),
                        ", ".join(pair["changed_auxiliaries"]) or "—",
                    ]
                )
    if not records:
        return ""
    return (
        "<h3>Response to an input varied in one training event</h3>"
        "<p>Compare the predicted and measured differences at the time of the "
        "largest observed difference. Across the response, the RMSE of the "
        "difference must also stay within half its observed RMS. The peak error "
        "limit is 20%. Changes in auxiliaries limit causal attribution.</p>"
        + _table(
            [
                "Model",
                "Input",
                "Target",
                "Events",
                "Time",
                "Observed Δ",
                "Predicted Δ",
                "RMSE",
                "Observed RMS",
                "Other changes",
            ],
            records,
        )
    )


def _family(exp):
    d, menu = exp["decision"], exp["menu"]

    def label(k):
        x = menu.get(k)
        return f"{x['kind']}({x['source']})" if x else k or "—"

    names = [
        ("Original", "original"),
        ("Refit", "refit"),
        ("20B nomination", d["nominated"]),
        ("20B decision", d["single"]),
        ("Grid decision", d["grid"]),
        ("Best eligible new term", d["best_admissible"]),
        ("Lowest training error, diagnostic only", d["lowest_train"]),
    ]
    rows = []
    for note, k in names:
        v = exp["scores"].get(k, {})
        reasons = v.get("training_reasons", []) + v.get("reasons", [])
        rows.append(
            [
                note,
                label(k),
                _num(v.get("train")),
                _num(v.get("nmse")),
                ", ".join(reasons) or ("Pass" if v else "—"),
            ]
        )
    return _table(
        ["Arm", "Term or model", "Train", "Validation", "Checks"], rows
    ) + _detail(
        "All training decisions and the 20B reply",
        {
            "reply": exp["reply"],
            "choices": d,
            "terms": menu,
            "training": exp["diagnostics"],
        },
    )


def _section(root, idx, task, c, prompts, name, receipts):
    result = c.get("result")
    audit = c["audit"]
    request = prompts[c["label"]]["messages"]
    packet = json.loads(request[-1]["content"])
    public_text = packet.pop("public_text")
    body = [
        f'<article id="v{idx}"><small>{escape(c["label"])} · {escape(task)}</small>',
        f"<h2>{escape(name)}</h2><p>{escape(_status(c))}</p>",
        _detail("Public prompt", public_text),
        _detail("Channel names and numbered requirements", packet),
        _detail(
            "20B interpretation and independent comparison",
            {"reply": c["reply"], "review": audit},
        ),
    ]
    if "fits" in c:
        body.append(f"<p>{c['qualified']} of {c['fits']} parent fits qualified.</p>")
        body.append(_detail("First barrier per excluded parent", c["failures"]))
    if result:
        body.append(
            f"<p>Training NMSE <b>{_num(result['train'])}</b> · "
            f"Validation NMSE <b>{_num(result['nmse'])}</b></p>"
        )
        spec = {
            "equations": result["equations"],
            "initializers": result["initializers"],
            "parameters": result["parameters"],
        }
        body.append(_detail("Equations and fitted coefficients", spec))
        body.append(
            _detail(
                "Independent audit and validation errors",
                {
                    "review": result["profile"],
                    "reasons": result["reasons"],
                    "per_target": result["per_target"],
                },
            )
        )
        lines = [("Selected", result["curves"])]
        if exp := c.get("experiment"):
            body.append(_family(exp))
            body.append(_intervention(root, receipts, exp))
            messages = prompts[exp["request"]]["messages"]
            body.append(
                _detail("Equation expansion instructions", messages[0]["content"])
            )
            body.append(
                _detail(
                    "Training evidence supplied to 20B",
                    json.loads(messages[-1]["content"]),
                )
            )
            d = exp["decision"]
            lines[0] = ("Original", result["curves"])
            for legend, k in [
                ("20B proposal", d["nominated"]),
                ("Training minimum", d["lowest_train"]),
            ]:
                if k and (legend == "20B proposal" or k != d["nominated"]):
                    lines.append((legend, exp["scores"][k]["curves"]))
            body.append(
                '<p class="caption">Dashed lines show the original model. '
                "Other lines include rejected proposals for diagnosis.</p>"
            )
        body.append(_chart(root, f"case-{idx:02}", lines, sorted(result["per_target"])))
    body.append('<p><a href="#top">Return to summary</a></p></article>')
    return "".join(body)


def render(root: Path) -> Path:
    scores = sealed_read(root / "scores.json")
    frozen = sealed_read(root / "frozen.json")
    if scores["frozen"] != frozen["artifact_sha256"]:
        raise ValueError("Report refers to a different selection")
    prompts = pilot.transport.worker.load_manifest(root)["requests"]
    grid = sealed_read(root / "grid" / "frozen.json")
    if grid["artifact_sha256"] != frozen["family"]["grid"]:
        raise ValueError("Grid differs from the training freeze")
    tasks = sorted(scores["tasks"].items(), key=lambda p: (p[1]["protected"], p[0]))
    extra = [c for _, c in tasks if not c["protected"]]
    resolved = sum(c["verified"] for c in extra)
    unique = {c["label"]: c["audit"]["status"] for _, c in tasks}
    count = Counter(unique.values())
    stats = [
        (count["verified"], len(unique), "distinct texts matched"),
        (sum("fits" in c for c in extra), len(extra), "abstentions reaching search"),
        (resolved, len(extra), "abstentions now verified"),
        (
            sum(c["verified"] and c["protected"] for _, c in tasks),
            len(tasks) - len(extra),
            "prior winners retained",
        ),
    ]
    cards = "".join(
        f'<div class="stat"><b>{n} / {total}</b>{note}</div>'
        for n, total, note in stats
    )
    top = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Interpreting public specifications · Phase C</title><style>{STYLE}</style>
    </head><body><main><header id="top"><small>PHASE C / GPT-OSS-20B</small>
    <h1>From a public requirement to a forecast</h1>
    <p>The interpreter read only the task text and channel names. Matching prompts
    shared one response. The deterministic parser kept priority on all its earlier
    successes. We checked the model's interpretations of these tasks separately.</p>
    <div class="grid">{cards}</div><a href="#extensions">Equation expansion</a>
    &nbsp; · &nbsp; <a href="#inventory">Task details</a></header>"""
    overview = []
    comparison = []
    details = []
    for idx, (task, c) in enumerate(tasks):
        name = _name(task)
        audit = c["audit"]
        result = c.get("result", {})
        overview.append(
            [
                f"{idx + 1}. {name}",
                c["label"],
                "Prior" if c["protected"] else "Fallback",
                audit["status"],
                _status(c),
                (f"{c['qualified']}/{c['fits']}" if "fits" in c else "—"),
                _num(result.get("nmse")),
            ]
        )
        if exp := c.get("experiment"):
            d, s = exp["decision"], exp["scores"]
            nominated = exp["reply"].get("kind", "invalid")
            if d["nominated"]:
                nominated += f"({exp['reply']['source']})"
            comparison.append(
                [
                    name,
                    nominated,
                    f"{d['qualified']}/{len(exp['menu'])}",
                    d["single"],
                    _num(s["original"]["nmse"]),
                    _num(s.get(d["nominated"], {}).get("nmse")),
                    _num(s[d["single"]]["nmse"]),
                    _num(s[d["grid"]]["nmse"]),
                ]
            )
        details.append(_section(root, idx, task, c, prompts, name, grid["receipts"]))
    main = _table(
        ["Variant", "Text", "Route", "20B match", "Outcome", "Kept / fits", "Val NMSE"],
        overview,
    )
    for idx, (task, _) in enumerate(tasks):
        text = f"{idx + 1}. {escape(_name(task))}"
        main = main.replace(
            f"<td>{text}</td>", f'<td><a href="#v{idx}">{text}</a></td>'
        )
    summary = (
        """<section id="inventory"><h2>Coverage by public variant</h2>
    <p>Click a name to inspect the prompt, the 20B response and the evidence.
    A match requires every checked field to agree with the independent rubric.
    Model verification is separate. It requires training admission,
    independent checks of the selected equations and a numerical validation rollout.
    It does not imply a unique or scientifically correct mechanism. NMSE uses
    training standard deviations and weights events and targets equally.</p>"""
        + main
    )
    summary += _detail(
        "Shared interpretation instructions",
        prompts[tasks[0][1]["label"]]["messages"][0]["content"],
    )
    summary += _detail("Provider status and usage", scores["provider"]) + "</section>"
    counts = []
    for prior, label in [(False, "Earlier abstentions"), (True, "Previous winners")]:
        cohort = [c for _, c in tasks if c["protected"] == prior]
        replies = {c["label"]: c["audit"]["status"] for c in cohort}
        matched = sum(c["audit"]["status"] == "verified" for c in cohort)
        qualified = sum(c.get("qualified", 0) for c in cohort)
        fits = sum(c.get("fits", 0) for c in cohort)
        counts.append(
            [
                label,
                f"{sum(x == 'verified' for x in replies.values())}/{len(replies)}",
                f"{matched}/{len(cohort)}",
                sum("fits" in c for c in cohort),
                f"{qualified}/{fits}",
                sum(c["verified"] for c in cohort),
            ]
        )
    summary = (
        "<section><h2>Where the decisions changed</h2>"
        "<p>The original parser stopped before fitting when it could not encode "
        "a required relationship. The new route combines 20B with broader rules "
        "for constructing equations. Several variants share the same prompt. "
        "On previous winners the 20B interpretation is scored separately and "
        "cannot change a model.</p>"
        + _table(
            [
                "Group",
                "20B match by prompt",
                "20B match by variant",
                "Variants fitted",
                "Qualifying parents / fits",
                "Verified forecasts",
            ],
            counts,
        )
        + "</section>"
        + summary
    )
    comparison_path = root / "single-path-control" / "comparison.json"
    if comparison_path.exists():
        diagnostic = sealed_read(comparison_path)
        if (
            diagnostic["original"]
            != sealed_read(root / "new" / "plan.json")["artifact_sha256"]
        ):
            raise ValueError("Different reference search for the single-path control")
        if diagnostic["contracts_identical"] and diagnostic["shortlists_identical"]:
            summary = (
                "<section><h2>Did the recovered cases need 20B?</h2>"
                "<p>After scoring, we tried a control on all prior abstentions. "
                "For a single input, target and mechanism, we tried direct and "
                "delayed pathways under two initialization policies, keeping a "
                "unique interpretation only. The same checks reproduced "
                f"<b>all {diagnostic['variants']} newly accepted interpretations "
                f"and all {diagnostic['job_count']} shortlisted candidates</b> "
                "without using model replies. The expanded rules suffice for "
                "these cases. This retrospective comparison stops before "
                "fitting and cannot measure performance on unfamiliar tasks.</p>"
                "</section>" + summary
            )
    experiments = """<section id="extensions"><h2>Can a nonlinear term help?</h2>
    <p>Each eligible winner gets one 20B nomination from three functions on a
    standardized existing driver. A separate grid fits every option. We require
    a reduction of more than 5% in training NMSE over the better eligible simple
    model. Every event and target must retain NMSE at most the larger of
    110% of its original error and 0.0001. The original mechanism and input
    checks remain active. Validation of rejected proposals is diagnostic.</p>"""
    trials = [c["experiment"] for _, c in tasks if "experiment" in c]
    named = [x for x in trials if x["decision"]["nominated"]]
    eligible = sum(
        not trial["diagnostics"][trial["decision"]["nominated"]]["reasons"]
        for trial in named
    )
    improved = sum(
        trial["scores"][trial["decision"]["nominated"]]["nmse"] is not None
        and trial["scores"][trial["decision"]["nominated"]]["nmse"]
        < trial["scores"]["original"]["nmse"]
        for trial in named
    )
    experiments += (
        f"<p><b>{eligible} of {len(named)} nominated terms passed training checks.</b> "
        f"Of these {len(named)} nominations, {improved} had lower aggregate validation "
        "NMSE than the original. The training checks protect individual events, "
        "signed responses and interventions that an average can hide. "
        f"Across all {sum(len(x['menu']) for x in trials)} edits, "
        f"{sum(x['decision']['qualified'] for x in trials)} passed training checks "
        f"and {sum(len(x['decision']['improvements']) for x in trials)} also cleared "
        "the 5% improvement threshold. The last two columns are diagnostic "
        "experiments, including refits of unchanged equations.</p>"
    )
    experiments += _table(
        [
            "Variant",
            "20B nomination",
            "Eligible / tried",
            "20B decision",
            "Original val",
            "Proposed val",
            "Decision val",
            "Grid val",
        ],
        comparison,
    )
    experiments += "</section>"
    path = root / "REPORT.html"
    path.write_text(
        top + summary + experiments + "".join(details) + "</main></body></html>"
    )
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=pilot.ROOT)
    print(render(cli.parse_args().root))
