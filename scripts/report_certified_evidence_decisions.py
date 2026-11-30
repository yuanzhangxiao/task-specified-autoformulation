"""Render action costs, early certificates and the calibrated policy audit."""

# ruff: noqa: E501 -- HTML report paragraphs and styles are written as prose.
from __future__ import annotations

import argparse
from html import escape
from os.path import relpath
from pathlib import Path
from statistics import mean

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.calibrate_evidence_decisions import compare
from scripts.report_hidden_form_forecasts import _table

ROOT = Path(__file__).resolve().parents[1] / "output/decision-guarantees-20261129"
FRAMEWORK = (
    Path(__file__).resolve().parents[1] / "docs/PHASE_C_CERTIFIED_COMPUTATION_POLICY.md"
)
NAMES = {
    "screen_then_fit": "Screen both, fit surviving families",
    "pooled_dp": "Pooled dynamic program",
    "conditional_dp": "Dynamic program using observation design",
    "basin/simple": "Basin · linear",
    "basin/extended": "Basin · three-halves",
    "t2/simple": "T2 · insulin action",
    "t2/extended": "T2 · action and tissue glucose",
}


def _costs(costs: dict, screens: dict, basin_times: dict) -> str:
    rows = []
    for name, v in sorted(costs["by_family"].items()):
        rows.append(
            [
                NAMES[name],
                v["unique_fits"],
                f"{1000 * v['median_fresh_check_seconds']:.2f}",
                f"{v['median_archive_fit_seconds']:.3f}",
                f"{v['median_local_fit_seconds']:.3f}",
                f"{1000 * v['median_local_selection_seconds']:.2f}",
                f"{v['median_break_even_probability']:.2%}",
            ]
        )
    timing = _table(
        [
            "Equation family",
            "Distinct fits",
            "Check (ms)",
            "Archived fit (s)",
            "Same-host fit (s)",
            "Selection (ms)",
            "Break-even rejection probability",
        ],
        rows,
    )
    b, t = screens["basin"], screens["t2"]
    return f"""<section><h2>What does an early check cost?</h2>
<p>The earlier pilot charged four units per fit and one per check. This implied a 25% break-even rejection probability. Each row below uses measured time on one CPU host. Its threshold is the median of the per-fit ratios of check time to fitting plus selection time.</p>
{timing}
<p>For a planned fit with the same final qualification either way, checking saves time in expectation when the probability of a certified exclusion exceeds this threshold, assuming fixed costs. The time saved must include only work that the certificate would actually cancel. T2 checks both families together. Basin families can share interval extraction. Timings exclude queueing and I/O. The checks were repeated seven times per panel and the fits once.</p>
<h3>Can the check stop early without changing its decision?</h3>
<p><strong>Basin.</strong> Each dry interval restricts the allowed outlet coefficient. Two disjoint ranges certify a contradiction. Across {b["decisions_verified"]} comparisons, the ordered screen reproduced the exhaustive decisions. It found {b["certified_with_two"]} of {b["rejected"]} rejections within the first two intervals. Scanning alternating high and low initial heads used <strong>{b["intervals_ordered"]:,}</strong> interval evaluations. Chronological short-circuiting used {b["intervals_chronological"]:,}, and exhaustive checking used {b["intervals_exhaustive"]:,}. Ordering also requires identifying and sorting the intervals.</p>
<p><strong>T2.</strong> The algorithm reconstructs disposal when the same provable arguments recur. It used <strong>{t["response_reads"]:,}</strong> disposal calculations across {t["signature_visits"]:,} argument signatures. {t["rejected"]} of the {t["actual_families"]} graph, fold and family combinations were refuted. An instantaneous-insulin positive control was refuted in all {t["controls_rejected"]} replays after {t["control_signature_visits"]} total signature visits.</p>
<p>At a required 1 mm training tolerance, screening both basin powers before fitting would save five of twelve fits. Summed same-host fitting and selection times were {basin_times["fit_all_seconds"]:.3f} s for all families. Screening plus the seven surviving fits took an estimated {basin_times["checked_total_seconds"]:.3f} s, a {basin_times["fraction_saved"]:.1%} saving. These are measured component times summed across folds.</p>
<p>These counts measure operations. The timed checks above used the original exhaustive implementation. Overlapping folds limit the number of independent observations. A contradiction at a specified training tolerance can exclude a family under a hard precision requirement. A forecast-only objective may still admit it.</p></section>"""


def _certificate(gate: dict, plan: dict) -> str:
    rows = []
    for name, cert in gate["challengers"].items():
        for endpoint in cert["endpoints"]:
            rows.append(
                [
                    NAMES[name],
                    f"{endpoint['price']:.2f}",
                    f"{endpoint['mean_difference']:+.5f}",
                    f"{endpoint['upper_bound']:+.5f}",
                ]
            )
    table = _table(
        [
            "Challenger",
            "Price per reserved fit",
            "Mean paired excess loss",
            "Upper bound on expected excess loss",
        ],
        rows,
    )
    selected = gate["selected"]
    if selected == gate["reference"]:
        decision = "The calibration rule retained the reference. Neither challenger cleared both price endpoints."
    else:
        upper = gate["challengers"][selected]["worst_upper_bound"]
        decision = (
            f"The rule selected <strong>{NAMES[selected]}</strong>. Its least favorable upper bound "
            f"on expected excess loss is <strong>{upper:+.5f}</strong>. This certifies an absolute "
            f"improvement of at least <strong>{-upper:.5f} loss units</strong> over the reference "
            "throughout the registered interval."
        )
    low, high = plan["prices"]
    return f"""<section><h2>Which policy earned adoption?</h2>
<p>{decision}</p><p>The comparison uses challenger loss minus reference loss, with identical tasks paired across policies. Negative values favor the challenger. Each upper bound has units of capped forecast loss plus priced computation. The reference screened both families, fitted every survivor and selected by its separate training-event forecast error.</p>
{table}
<p>The simultaneous confidence level is {1 - gate["delta"]:.0%} under independent tasks sampled from this synthetic population, frozen policies and bounded cost and loss. The calibration uses {gate["n_tasks"]:,} tasks. Both endpoint bounds apply throughout [{low:.2f}, {high:.2f}] because each unchanged policy's objective is affine in the price. Each fit reserves {plan["units_check_fit"][1]} units even if qualification fails immediately. A check uses {plan["units_check_fit"][0]} unit. Prices buy a full reserved fit equivalent and revalue the same decisions. This experiment does not measure the seconds those decisions save.</p></section>"""


def _returned_forecast(root: Path, study: dict, plan: dict) -> tuple[int, dict]:
    """Read sealed audit decisions and score the shared set of delivered forecasts."""
    frozen = sealed_read(root / "frozen-policies.json")
    audit = sealed_read(root / "audit/choices.json")
    policy_id = study["frozen_policies"]
    if (frozen["artifact_sha256"], frozen["plan"], audit["policy"]) != (
        policy_id,
        plan["artifact_sha256"],
        policy_id,
    ):
        raise ValueError("Audit choices do not match the frozen study policy")
    n = plan["counts"]["audit"]
    batch_size = plan["batch"]
    tasks = {}
    for start, digest in zip(
        range(0, n, batch_size), audit["batch_seals"], strict=True
    ):
        batch = sealed_read(root / "audit" / f"batch-{start:05}.json")
        if (
            batch["artifact_sha256"],
            batch["plan"],
            batch["split"],
            batch["start"],
            len(batch["tasks"]),
        ) != (
            digest,
            plan["artifact_sha256"],
            "audit",
            start,
            min(n - start, batch_size),
        ):
            raise ValueError("Audit batch does not match the registered choices")
        tasks.update(
            {f"audit-{start + i:05}": task for i, task in enumerate(batch["tasks"])}
        )
    choices = audit["choices"]
    if len(choices) != n or {r["id"] for r in choices} != tasks.keys():
        raise ValueError("Audit choices do not cover the registered tasks")
    if compare(tasks, choices)[1] != study["reports"]["audit"]:
        raise ValueError("Replayed choices differ from the sealed audit summary")
    losses = {name: [] for name in plan["policies"]}
    for row in choices:
        selected = row["decisions"]
        if all(selected[name]["model"] for name in losses):
            for name, values in losses.items():
                model = selected[name]["model"]
                values.append(tasks[row["id"]]["fits"][model]["loss"])
    common_count = len(next(iter(losses.values())))
    return common_count, {name: mean(vals) for name, vals in losses.items() if vals}


def _audit(study: dict, plan: dict, shared: tuple[int, dict]) -> str:
    rows = []
    outcomes = study["reports"]["audit"]
    for name, s in outcomes.items():
        rows.append(
            [
                NAMES[name],
                f"{s['mean_capped_forecast_loss']:.5f}",
                f"{s['mean_reserved_fit_equivalents']:.3f}",
                f"{s['mean_loss_plus_compute']:.5f}",
                f"{s['fits']:,}",
                f"{s['checks']:,}",
                f"{s['abstentions']:,}",
            ]
        )
    policies = _table(
        [
            "Policy",
            "Forecast loss",
            "Fit equivalents per task",
            "Loss + compute",
            "Total fits",
            "Total checks",
            "Abstentions",
        ],
        rows,
    )
    metrics = {
        "simple_screen_reject": "Linear family is refuted",
        "second_fit_gain_exceeds_price": "Second fit improves capped loss by more than its price",
    }
    forecasts = study["probability_predictions"]
    brier = _table(
        ["Predicted outcome", "Pooled Brier score", "Conditional Brier score"],
        [
            [
                label,
                f"{forecasts[name]['pooled']['audit_brier']:.5f}",
                f"{forecasts[name]['conditional']['audit_brier']:.5f}",
            ]
            for name, label in metrics.items()
        ],
    )
    comparison = []
    for variant in ("pooled", "conditional"):
        for cell in forecasts["simple_screen_reject"][variant]["groups"]:
            comparison.append(
                [
                    cell["context"],
                    cell["development_n"],
                    f"{cell['predicted']:.1%}",
                    cell["audit_n"],
                    f"{cell['audit_rate']:.1%}",
                ]
            )
    probabilities = _table(
        [
            "Training design",
            "Development tasks",
            "Predicted rejection",
            "Audit tasks",
            "Observed rejection",
        ],
        comparison,
    )
    ref, conditional, pooled = (
        outcomes[n] for n in ("screen_then_fit", "conditional_dp", "pooled_dp")
    )
    accuracy_leader = min(
        outcomes, key=lambda n: outcomes[n]["mean_capped_forecast_loss"]
    )
    n, raw = shared
    performance = (
        f"On the <strong>{n:,} audit tasks</strong> where all policies returned a model, "
        f"the mean uncapped forecast NMSE was <strong>{raw['screen_then_fit']:.8f}</strong> "
        f"for the reference, <strong>{raw['pooled_dp']:.8f}</strong> for pooled decisions, "
        f"and <strong>{raw['conditional_dp']:.8f}</strong> for conditional decisions."
        if n
        else "No audit task received a model from all three policies."
    )
    return f"""<section><h2>Performance on separate synthetic audit tasks</h2>
<p>The policies were developed on {plan["counts"]["development"]:,} tasks and audited on {plan["counts"]["audit"]:,} fresh tasks. Each task supplies three fitting events, four selection events, and four forecast events. The candidate equations are dx/dt = &minus;kx and dx/dt = &minus;kx<sup>3/2</sup>. The generating population also contains a five-quarters power. A shared nonnegative coefficient must satisfy the observation tolerance across the fitting events.</p>
{policies}
<p>{performance} This paired comparison averages the forecast NMSE across tasks, scored on four separate events per task. <a href="synthetic/audit/choices.json">Frozen choices by audit task</a></p>
<p><strong>The lowest audit forecast loss came from the workflow “{NAMES[accuracy_leader]}”.</strong> The reference mean capped loss was {ref["mean_capped_forecast_loss"]:.5f}, compared with {conditional["mean_capped_forecast_loss"]:.5f} for the conditional policy. The reference requested {ref["fits"]:,} fits, compared with {conditional["fits"]:,} for the conditional policy. The pooled policy requested {pooled["fits"]:,} fits with a mean capped loss of {pooled["mean_capped_forecast_loss"]:.5f}. Conditioning on the training design changed the number of checks from {pooled["checks"]:,} to {conditional["checks"]:,}. The certificate compares each challenger with the reference.</p>
<p>Forecast loss is the mean task-level NMSE capped at one. Abstention costs one. Loss + compute uses {plan["design_price"]:.3f} loss units per reserved fit equivalent. The two dynamic programs use identical actions and budget. Only the conditional program uses the observed spread of starting values to choose its decision tree.</p>
<h3>Did observing the training design improve probability estimates?</h3>
{brier}<p>The Brier score is the mean squared error of the predicted probability against the observed binary outcome. Lower is better. The second question assumes the selection-score bin of the simple fit is already known. Its outcome is defined by how much a second fit improves capped forecast loss.</p>
{probabilities}<p>Wide designs have at least a twofold spread in observed training initial values. In the generator, wide designs also run longer, so these data cannot isolate which feature accounts for the difference. Policy adoption and the confidence bound concern this synthetic generator. The benchmark timing and screening results use training data and establish separate claims.</p></section>"""


def render(root: Path) -> Path:
    """Build a self-contained report from the three sealed summaries."""
    costs = sealed_read(root / "costs/summary.json")
    screens = sealed_read(root / "screens/summary.json")
    basin_times = sealed_read(root / "costs/basin-1mm-accounting.json")
    if basin_times["cost_summary"] != costs["artifact_sha256"]:
        raise ValueError("Basin accounting uses different fit timings")
    study = sealed_read(root / "synthetic/summary.json")
    plan = sealed_read(root / "synthetic/plan.json")
    gate = sealed_read(root / "synthetic/calibration-gate.json")
    if plan["artifact_sha256"] != study["plan"] or gate != study["gate"]:
        raise ValueError("Synthetic study, gate and plan differ")
    if study["official_validation_opened"] or study["official_test_opened"]:
        raise ValueError("Unexpected official evaluation data access")
    report = root / "REPORT.html"
    sections = (
        _costs(costs, screens, basin_times)
        + _certificate(gate, plan)
        + _audit(study, plan, _returned_forecast(root / "synthetic", study, plan))
    )
    source_links = " · ".join(
        f'<a href="{name}/summary.json">{escape(title)}</a>'
        for name, title in (
            ("costs", "Timing receipts"),
            ("screens", "Screening receipts"),
            ("synthetic", "Synthetic policy results"),
        )
    )
    report.write_text(
        f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Choosing when to screen, fit or stop</title>
<style>
:root{{color:#172f34;background:#fdfcf8;font:17px/1.55 system-ui,sans-serif}}
body{{max-width:68rem;margin:auto;padding:2rem 1.3rem 3rem}}h1,h2,h3{{font-family:Georgia,serif;line-height:1.15}}
h1{{font-size:clamp(2rem,4vw,3.2rem);margin-bottom:.5rem}}h2{{font-size:1.7rem}}
section{{margin-top:2rem;padding-top:.7rem;border-top:2px solid #57756b}}p{{max-width:85ch}}
.scroll{{overflow:auto}}table{{border-collapse:collapse;font:0.87rem/1.4 system-ui,sans-serif;width:100%;font-variant-numeric:tabular-nums}}
td,th{{text-align:right;vertical-align:top;padding:.5rem .55rem;border-bottom:1px solid #ccd4cf}}td:first-child,th:first-child{{text-align:left}}
th{{background:#e4ece5}}a{{color:#145d53}}footer{{border-top:1px solid #778a80;margin-top:1.5rem;padding-top:1rem}}
</style></head><body><main><h1>Choosing when to screen, fit or stop</h1>
<p>T2 disposal and coupled-basin experiments measure the cost and logical reach of early checks. An independent synthetic ODE study tests whether a learned decision rule can earn a performance guarantee over a fixed reference.</p>
{sections}</main><footer><a href="{escape(relpath(FRAMEWORK, root))}">Decision rule and assumptions</a> · {source_links}</footer></body></html>""",
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    print(render(cli.parse_args().root))
