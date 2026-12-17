"""Show event losses and the empirical price of declining a forecast."""

from __future__ import annotations

import argparse
import base64
from html import escape
from io import BytesIO
from pathlib import Path

from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import forecast_warning_review as diagnostics
from scripts.report_joint_rehearsal import _curves
from scripts.report_revision_rehearsal import STYLE, _detail, number, table


def _tradeoff(risk: dict) -> str:
    """All numeric inputs come from the frozen additional events only."""
    if not risk:
        return ""
    mean, n, m = float(risk["mean"]), int(risk["count"]), int(risk["feature_misses"])
    return f"""
    <h2>How costly is declining a forecast?</h2>
    <p>Compare the two policies on the {n} events whose outcome changed.
    Charge one penalty λ per event with at least one missed excursion.
    The warning policy has lower average loss when the cost of declining
    exceeds <b>{mean:.6f} + ({m}/{n})λ</b>. The unchanged events cancel.</p>
    <section>
      <label for="price">Extra loss per event with an excursion miss</label>
      <input type="range" id="price" min="0" max="1" step=".01" value="0">
      <output id="weight">0</output>
      <p>Break-even cost of declining in normalized loss units</p>
      <strong id="total">{mean:.6f}</strong>
    </section>
    <script>
      const price = document.getElementById('price');
      price.addEventListener('input', () => {{
        const x = Number(price.value);
        document.getElementById('weight').textContent = x.toFixed(2);
        document.getElementById('total').textContent =
          ({mean!r} + {m}/{n} * x).toFixed(6);
      }});
    </script>
    <p>This is a sensitivity calculation on these events. The slider sets
    a preference and cannot estimate the value of an accurate peak or the
    loss on a new intervention. When a reference model is available, compare
    its actual cost on these same events instead of assigning a fixed cost.</p>
    """


def _risk(label: str, r: dict) -> list:
    return [
        label,
        r.get("count", 0),
        *[
            number(r.get(key))
            for key in ("mean", "worst", "persistence", "affine", "one_step")
        ],
        r.get("feature_misses", "—"),
    ]


def _comparison(rows: list[dict], root: Path) -> str:
    """Show a representative and worst rollout selected mechanically by loss."""
    if len(rows) < 2 or any(not r["affine"] for r in rows):
        return ""
    fig = Figure(figsize=(10.5, 3.45), constrained_layout=True)
    axes = fig.subplots(1, 2)
    for axis, item, title in zip(
        axes,
        [rows[len(rows) // 2], rows[0]],
        ["Lower median loss", "Largest loss"],
        strict=True,
    ):
        name = max(item["per_target"], key=item["per_target"].get)
        axis.plot(
            item["time"],
            item["observed"][name],
            label="Measured",
            color="#182943",
            lw=2.9,
        )
        axis.plot(
            item["time"],
            item["predicted"][name],
            label="ODE",
            color="#c84d24",
            lw=2.1,
            ls="--",
        )
        axis.plot(
            item["time"],
            item["affine"]["predicted"][name],
            label="Affine",
            color="#088080",
            lw=1.8,
            ls=":",
        )
        axis.set(xlabel="Time", ylabel=name)
        axis.set_title(
            f"{title} · {item['event']} · NMSE {item['nmse']:.4g}",
            loc="left",
            fontsize=11,
        )
        axis.legend(loc="best", frameon=False, fontsize=8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.18)
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=145)
    (root / "comparison.png").write_bytes(buf.getvalue())
    image = base64.b64encode(buf.getvalue()).decode()
    return (
        '<figure><img alt="Median and worst rollouts" src="data:image/png;base64,'
        + image
        + '"></figure>'
    )


def _gallery(rows: list[dict], flags: dict) -> str:
    items = []
    for r in rows:
        event = r["event"]
        outside = ", ".join(i["driver"] for i in flags[event])
        info = " · ".join(
            f"{p['target']} {p['kind']} at {p['time']:g}, error {p['error']:+.4g}"
            for p in r["misses"]
        )
        items.append(
            [
                event,
                r["fold"],
                r["route"],
                number(r["nmse"]),
                number((r["affine"] or {}).get("nmse")),
                outside or "—",
                info or "—",
            ]
        )
    parts = [
        table(
            [
                "Event",
                "Fold",
                "Decision",
                "NMSE",
                "Affine",
                "Outside range",
                "Excursion errors",
            ],
            items,
        )
    ]
    if rows:
        parts.append(
            _curves(rows[:2], "Two largest forecast losses", "the whole-event forecast")
        )
    if len(rows) > 2:
        parts.append("<details><summary>Remaining forecasts by error</summary>")
        for start in range(2, len(rows), 3):
            parts.append(
                _curves(
                    rows[start : start + 3], "Omitted training events", "the forecast"
                )
            )
        parts.append("</details>")
    return "".join(parts)


def render(root: Path) -> Path:
    report = sealed_read(root / "summary.json")
    check = sealed_read(root / "sensitivity.json")
    if report["artifact_sha256"] != check["source"]:
        raise ValueError("Different source assessment")
    cases = report["cases"]
    single = check["single"]
    task = single["task"]
    main = cases[task]
    rows = diagnostics.collect(root, task, main)
    issued = sorted(
        (r for r in rows if r["status"] == "forecast"), key=lambda r: -r["nmse"]
    )
    changed = main["additional"]
    scope = check["ranges"][task]
    groups = [
        _risk("All issued", main["all_issued"]),
        _risk("New forecasts", changed or {}),
        _risk("Inside input ranges", scope["inside"]),
        _risk("Outside input ranges", scope["outside"]),
        _risk("Omit one event · parents only", single["risk"]),
    ]
    policy = []
    for key, case in cases.items():
        cv = case["cv"]
        reviewed = [f["mechanisms"] for f in case["folds"].values() if f["mechanisms"]]
        policy.append(
            [
                key,
                case["original_count"],
                f"{cv['forecasted']}/{cv['expected']}",
                number(cv["nmse"]),
                case["full"],
                f"{reviewed.count('verified')}/{len(reviewed)}" if reviewed else "—",
            ]
        )
    full = sealed_read(root / "choices" / task / "full.json")
    if (
        full["artifact_sha256"]
        != sealed_read(root / "diagnostics" / task / "full.json")["choice"]
    ):
        raise ValueError("Different all-training model")
    page = [
        "<!doctype html><html lang=en><meta charset=utf-8>"
        "<meta name=viewport content='width=device-width, initial-scale=1'>"
        "<title>Forecasts with a feature warning</title><style>",
        STYLE,
        "section{background:#e6efeb;padding:1.4em;border-radius:10px}"
        "strong{font-size:2rem;color:#11796f}section input{width:42%}"
        "</style><body><header>PHASE C &nbsp; / &nbsp; TRAINING ONLY</header>"
        "<h1>When should a feature error prevent a forecast?</h1>"
        "<p>The original policy withheld a forecast when a peak or dip error "
        "persisted after revision. In this retrospective comparison, the search "
        "can return the best otherwise qualifying original parent with a warning. "
        "All original selections and other checks stay in force.</p>",
        table(
            [
                "Task",
                "Original forecasts",
                "With warnings allowed",
                "Issued NMSE",
                "Full fit",
                "Mechanisms verified",
            ],
            policy,
        ),
        "<p>The independent mechanism count includes all exported fold models "
        "and the full fit. Blank scores indicate missing forecasts. We withheld "
        "complete training schedules. Each one received at most one prediction, "
        "initialized with its actual first reading and supplied inputs. "
        "Official validation and test data stayed closed.</p>",
        f"<h2>{escape(task)} · What did the warning buy?</h2>",
        _comparison(issued, root),
        table(
            [
                "Events",
                "N",
                "Mean NMSE",
                "Worst",
                "Hold initial",
                "Affine rollout",
                "One step only",
                "Events with misses",
            ],
            groups,
        ),
        "<p>Each target and event gets equal weight. The affine reference "
        "learns a stable first-order transition from each fitting subset and then "
        "uses previous predictions. The one-step diagnostic receives a new "
        "measurement at every step and cannot be used at forecast time.</p>"
        "<p>An excursion miss uses the existing single-event check at a "
        "measured maximum or minimum with a nearby supporting sample. "
        "Its error exceeds both a scale and roughness floor and 20% of the "
        "excursion from the initial value. Training requires recurrence across "
        "events and fits. A missed excursion on one omitted schedule is a "
        "diagnostic, independent of the original selection.</p>",
        (
            f"<p>On the {changed['count']} newly covered events the model won "
            f"{changed['wins']} comparisons against the affine reference. "
            f"It missed at least one excursion on {changed['feature_misses']} "
            f"events. The reference missed on {changed['affine_misses']}.</p>"
            if changed and "wins" in changed
            else ""
        ),
        _tradeoff(changed or {}),
        "<h2>Which events were difficult?</h2>"
        "<p>The range column flags a supplied external input beyond its fitting "
        "minimum or maximum. We inspected this after seeing errors. It never "
        "changes model selection. Signed errors are prediction minus observation "
        "at the observed extremum, in the target's units.</p>",
        _gallery(issued, scope["range_flags"]),
        "<h2>How much does the split matter?</h2>"
        "<p>In a separate sensitivity run we rebuilt both parents for each "
        "omitted schedule using all other training events. This run deliberately "
        "skips child generation. It tests the parent decision, using the same "
        "data again. The forecasts are from different fits. "
        f"The strict rule issued {single['original']} of "
        f"{single['cv']['expected']} forecasts in this check.</p>",
        table(
            ["Omitted event", "Parent decision", "NMSE", "Affine", "Mechanism check"],
            [
                [
                    r["event"],
                    r["route"],
                    number(r.get("nmse")),
                    number((r.get("affine") or {}).get("nmse")),
                    r.get("mechanisms", "—"),
                ]
                for r in single["rows"]
            ],
        ),
        _detail("Fitting warnings for the full-data parents", full.get("checked", [])),
        _detail(
            "Full-data fitted equation and parameters",
            None
            if not full["model"]
            else full["model"]["spec"]["formula"]
            | {"parameters": full["model"]["fit"]["parameters"]},
        ),
        _detail("Four-fold results and checks", report),
        "</body></html>",
    ]
    output = root / "REPORT.html"
    output.write_text("".join(page), encoding="utf-8")
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=diagnostics.score.experiment.ROOT)
    print(render(cli.parse_args().root))
