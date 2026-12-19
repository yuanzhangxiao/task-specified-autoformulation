"""Show exactly which computational decisions the shared-coefficient bounds protect."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_revision_rehearsal import STYLE, table
from scripts.report_specification_evidence import GREEN, INK, RUST, image
from scripts.run_shared_bounds import STAGES

NAMES = [
    "Previous bounds",
    "Add response spaces",
    "Add derivative signs",
    "Link fit and assessment",
]


def read(root: Path) -> tuple[dict, dict, dict]:
    """Check the training lock and coverage of every fit and error law."""
    plan, fit, result = (
        sealed_read(root / f"{name}.json") for name in ("plan", "fitting", "results")
    )
    training, audit = fit["loss"], result["posterior"]
    if (
        plan["training_only"] is not True
        or fit["plan"] != plan["artifact_sha256"]
        or result["fitting"] != fit["artifact_sha256"]
        or plan["stages"] != list(STAGES)
        or not audit
        or set(audit) != {k for k, v in training.items() if "bounds" in v}
    ):
        raise ValueError("Inconsistent training archive")
    for k, v in audit.items():
        if (
            len(v["calls"]) != len(training[k]["bounds"])
            or [[s["sd"], s["length"], s["prior"]] for s in v["scenarios"]]
            != plan["settings"]
        ):
            raise ValueError("Mismatched candidate or law roster")
    return plan, training, audit


def gains(audit: dict) -> list[list]:
    rows = []
    for key, name in zip(STAGES, NAMES, strict=True):
        scores = [s[key] for v in audit.values() for s in v["scenarios"]]
        rows.append(
            [
                name,
                sum(len(v["common"][key]) for v in audit.values()),
                sum(v["saved"][key] for v in audit.values()),
                f"{max(s['bound'] for s in scores):.4%}",
                f"{max(s['largest_error'] for s in scores):.3g}",
            ]
        )
    return rows


def plot(audit: dict) -> Figure:
    """Separate speed, posterior ambiguity and sensitivity to assumptions."""
    fig = Figure(figsize=(10, 4.6), layout="constrained")
    ax, b = fig.subplots(1, 2, gridspec_kw={"width_ratios": [0.88, 1.3]})
    rows = gains(audit)
    bars = ax.barh(
        range(len(rows)),
        [r[1] for r in rows],
        height=0.6,
        color=[INK, GREEN, GREEN, GREEN],
    )
    ax.bar_label(bars, padding=3)
    ax.set_yticks(
        range(len(rows)),
        ["Previous", "+ Response space", "+ Derivative signs", "+ Training constraint"],
    )
    ax.set_xlim(0, max(r[1] for r in rows) * 1.16 + 1)
    ax.invert_yaxis()
    ax.set_title("Refits the replay could skip", loc="left", color=INK)
    ax.set_xlabel("Common to every setting")
    b.axvline(0.5, color=INK, ls=":", lw=0.9)
    for i, v in enumerate(audit.values()):
        p = [s["linked"]["p_full"][0] for s in v["scenarios"]]
        b.plot([min(p), max(p)], [i, i], color=RUST, lw=2)
        b.scatter(p, [i] * len(p), s=22, color=RUST, alpha=0.5, zorder=3)
    b.set_yticks(range(len(audit)), [k.replace("/fold-", "  ·  ") for k in audit])
    b.set_xticks([0, 0.25, 0.5, 0.75, 1])
    b.set_xlim(-0.03, 1.03)
    b.invert_yaxis()
    b.set_title("Support for all tested claims", loc="left", color=INK)
    b.set_xlabel("Full posterior across assumed settings")
    for a in (ax, b):
        a.spines[["top", "right", "left"]].set_visible(False)
        a.tick_params(axis="y", length=0, labelsize=9)
        a.grid(axis="x", alpha=0.2)
        a.set_axisbelow(True)
    return fig


def _claims(v: dict) -> list[list]:
    """Show all marginal probabilities so a low conjunction remains interpretable."""
    result = []
    for j, c in enumerate([None, *v["claims"]]):
        full = [s["linked"]["p_full"][j] for s in v["scenarios"]]
        if c is None:
            label, span, count = "All tested claims", "—", "—"
        else:
            label = " ".join([c["kind"], c["source"], c["target"]]).strip()
            signal = v["inputs"].get(c["source"])
            span = " to ".join(f"{z:g}" for z in signal) if signal else "—"
            count = str(v["equal_forecasts"][j - 1]["slots"])
        result.append([label, span, f"{min(full):.6f}", f"{max(full):.6f}", count])
    return result


def render(root: Path) -> str:
    plan, train, audit = read(root)
    fig = plot(audit)
    fig.savefig(root / "evidence.png", dpi=155)
    cases = list(audit.values())
    total = sum(len(v["calls"]) for v in cases)
    common = sum(
        len(set(v["common"]["linked"]) & set(train[k]["skipped"]))
        for k, v in audit.items()
    )
    checks = sum(len(v["scenarios"]) for v in cases)
    warnings = sum(v["scale_warnings"] for v in cases)
    report = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fitting and specification evidence</title><style>{STYLE}</style>
<header>PHASE C · TRAINING ONLY</header>
<h1>Which refits could change the conclusion?</h1>
<p>We replayed {total} model variants in {len(audit)} of {len(train)} training folds.
The remaining folds had no candidates. Each fold separates fitting events A from
assessment events B. The candidate equations, starting values and recovery rules
were fixed using A. The replay uses the archived outcomes to verify every shortcut.</p>
<p><b>Scope.</b> The numerical guarantee controls the error relative to summing
the complete finite roster under each assumed prior and noise law. The earlier
observation scale diagnostic raised a warning in {warnings}/{checks} settings
across folds. Treat the probabilities as sensitivity calculations.
They cannot establish scientific truth or calibrate the original language prompt.</p>
<figure>{image(fig, "Common recovery omissions and posterior probabilities by fold")}
<figcaption>Each dot uses one setting. The lines show sensitivity to assumptions,
not confidence intervals. Dots can coincide. Folds share training events.</figcaption>
</figure><h2>How much refitting could be avoided?</h2>
<p>For the probability calculation, each additional rule tightens a likelihood
ceiling on B. Every skipped recovery can still change its mechanism labels.
We stop when every probability can change by at most {plan["tolerance"]:.1%}.
The intersection of omissions across settings is counted once.</p>"""
    report += table(
        [
            "Cumulative method",
            "Skipped refits",
            "Calls avoidable in replay",
            "Largest error bound",
            "Largest observed error",
        ],
        gains(audit),
    )
    report += f"""<p>These are retrospective work counts. All archived solutions were
available to the verification step. Elapsed time savings have not been measured.</p>
<h2>Three different decisions</h2>
<p>One decision preserves the best loss on A. Another preserves a winner in each
initial mechanism group. The third preserves probabilities on B within tolerance.
Only {common} refits pass both the overall loss and probability rules.</p>"""
    by_fold = []
    for k, t in train.items():
        if k not in audit:
            by_fold.append([k, 0, "—", "—", "—", "—", "—"])
            continue
        v = audit[k]
        by_fold.append(
            [
                k,
                len(v["calls"]),
                sum(b["previous"] > t["start"] + 1e-9 for b in t["bounds"]),
                len(t["skipped"]),
                len(t["within_pattern"]),
                len(v["common"]["previous"]),
                len(v["common"]["linked"]),
            ]
        )
    by_fold.append(
        ["Total", *[sum(r[j] for r in by_fold if r[1]) for j in range(1, 7)]]
    )
    report += table(
        ["Fold", "Variants", "A before", "A now", "A per group", "B before", "B now"],
        by_fold,
    )
    profiles = [d for k in audit for d in train[k]["diagnostics"]]
    report += f"""<h2>Solving for some coefficients directly</h2>
<p>Tracing the equations revealed a group of jointly affine coefficients in
{sum(bool(d["linear"]) for d in profiles)} of {total} variants.
With the other parameters fixed at their starting values, least squares reduced
training loss by at least 1% in
{sum(d["loss"] <= 0.99 * d["before"] and d["before"] > 0 for d in profiles)} variants.
We checked the changes by simulating the original equations.
This diagnostic does not enforce all sign and intervention protections.
Its parameters never replace the protected fits or enter the evidence calculation.</p>
<h2>Which requirements remain ambiguous?</h2>
<p>Open a fold to see all tested claims, their probability range across settings,
and any untested requirements. The last column counts individual predictions
with a byte-identical post-initial forecast carrying the opposite claim label.
The two slots per variant represent its start and the protected recovery,
including fallback. An identical prediction gives the same likelihood under the
same noise model. This equivalence is specific to the observed events.</p>"""
    for k, v in audit.items():
        report += "<details><summary>" + escape(k) + "</summary>"
        report += table(
            [
                "Tested claim",
                "Assessment input range",
                "Min probability",
                "Max probability",
                "Slots with opposite match",
            ],
            _claims(v),
        )
        if v["untested"]:
            report += table(["Outside this calculation"], [[s] for s in v["untested"]])
        report += "</details>"
    return report + "</html>"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    (root / "REPORT.html").write_text(render(root))
