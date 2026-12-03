"""Display all frozen CSTR-hard 20B equations and their validation forecasts."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.fit_hard_public_proposals import ROOT


def report(root: Path) -> Path:
    """Report all proposals, transcriptions, forecasts and numerical outcomes."""
    plan = sealed_read(root / "plan.json")["result"]
    frozen = sealed_read(root / "frozen.json")["result"]
    selected = frozen["selected"]
    path = root / "evaluation.json"
    assessment = sealed_read(path) if path.exists() else {}
    results = assessment.get("validation", {})
    models = plan["transcriptions"]["models"] | plan["transcriptions"].get(
        "alternatives", {}
    )
    omitted = plan["transcriptions"]["excluded"]
    parts = [
        "<!doctype html><meta charset='utf-8'>"
        "<title>CSTR-hard from scratch · GPT-OSS-20B</title>",
        "<style>body{max-width:940px;margin:3em auto;font:17px system-ui}"
        "pre{white-space:pre-wrap;background:#f1f5f5;padding:1em}"
        "img{width:100%}li{margin:.5em 0}</style>",
        "<h1>CSTR-hard from scratch with GPT-OSS-20B</h1>",
        f"<p>Training selection chose <strong>{escape(str(selected))}</strong>. "
        "The proposer received the public task and eight training events. Four further "
        "training events ranked candidates, four checked the twelve-event refits, and "
        "the final fits used all sixteen. Validation was scored after freezing.</p>",
    ]
    if assessment:
        curves = assessment["curves"]
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
        for ax, (name, event) in zip(axes.flat, curves.items(), strict=True):
            ax.plot(
                event["time"],
                event["observed"],
                color="#16262c",
                lw=2.5,
                label="Observed",
            )
            for idx, (label, pred) in enumerate(sorted(event["predictions"].items())):
                if "values" in pred:
                    ax.plot(
                        event["time"],
                        pred["values"],
                        label=label,
                        color=f"C{idx}",
                        alpha=0.9,
                        lw=1.8,
                        ls=["--", "-.", ":", (0, (5, 3, 1, 3)), (0, (7, 3))][idx % 5],
                    )
            ax.set(xlabel="Time", ylabel="Reactor temperature (K)", title=name)
            ax.grid(alpha=0.2)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
        fig.savefig(root / "validation-trajectories.png", dpi=155)
        plt.close(fig)
        parts.append(
            "<img src='validation-trajectories.png' alt='Observed and forecast T'>"
        )
    for label in sorted(models.keys() | omitted.keys()):
        parts.append(
            f"<h2>{escape(label)}{' · selected' if label == selected else ''}</h2>"
        )
        if label in omitted:
            parts.append(f"<p>{escape(omitted[label]['reason'])}</p>")
            continue
        spec = models[label]
        if spec.get("ambiguous") or "source_seed" in spec:
            parts.append(
                "<p>Diagnostic interpretation of an ambiguous reply. "
                "Both readings were excluded from primary selection.</p>"
            )
        lines = [
            f"d({state})/dt = {equation['rhs']}    {state}(0) = {equation['initial']}"
            for state, equation in spec["states"].items()
        ]
        lines += [f"{n} = {v}" for n, v in spec["algebraic"].items()]
        lines += [f"Temperature output = {spec['target']}"]
        parts.append(
            f"<pre>{escape(chr(10).join(lines))}</pre>"
            f"<p>{escape(spec.get('notes', ''))}</p>"
        )
        trial = frozen["all_screened"][label]
        refit = frozen["refits"].get(label, {})
        for stage in [trial["fit"], refit.get("refit12", {}), refit.get("refit16", {})]:
            if "failure" in stage:
                parts.append(f"<p>{escape(stage['failure'])}</p>")
        if "parameters" in refit.get("refit16", {}):
            values = [
                f"{k} = {v:.8g}"
                for k, v in zip(
                    sorted(spec["parameters"]),
                    refit["refit16"]["parameters"],
                    strict=True,
                )
            ]
            parts.append(f"<pre>{escape(chr(10).join(values))}</pre>")
        parts.append("<ul>")
        for title, res in (
            ("Training selection", trial.get("selection", {})),
            ("Training confirmation", refit.get("confirmation", {})),
            ("Development validation", results.get(label, {})),
        ):
            value = res.get("mean_nmse")
            if value is not None:
                parts.append(
                    f"<li>{title} mean NMSE <b>{value:.6g}</b>. Features passed on "
                    f"{res['joint_passes']} of {res['count']} events.</li>"
                )
            else:
                parts.append(
                    f"<li>{title} had no numerically qualified aggregate score.</li>"
                )
        parts.append("</ul>")
    out = root / "REPORT.html"
    out.write_text("\n".join(parts))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    print(report(parser.parse_args().root))
