"""Write a standalone local report and two training-only audit tables."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import metrics, report_data

HERE = Path(__file__).parent


def verdicts(task, slot, prefix):
    model = task["models"][slot]
    row = model["cases"]["effects"]
    selection = task["selection"]["effects"]
    findings = Counter(v["status"] for v in row["checks"])
    out = {
        "text_covered": row["covered"],
        "consistent": findings["consistent"],
        "conflicts": findings["conflict"],
        "unresolved": findings["unresolved"],
        "optional": len(row["optional"]),
        "forecast": slot == selection["primary"]["key"],
        "decision": selection["decision"],
        "cf_no_conflict_choice": slot
        == (task["counterfactual"]["choice"] or {}).get("key"),
    }
    policies = metrics.POLICIES if not prefix else ("routes", "effects", "analytic")
    out.update({k: metrics.verdict(model, k) for k in policies})
    return {prefix + k: v for k, v in out.items()}


def tables(panel, data, second, names):
    """One row per realization, plus one per actual question including formal checks."""
    runs, tests = [], []
    for case, (k, label) in zip(panel, names.items(), strict=True):
        if case["name"] != label:
            raise ValueError("System names changed order")
        d = data[k]
        p = d["selection"]["effects"]
        for s, m in sorted(d["models"].items()):
            index = {"system": label, "fit": s}
            seen = case["models"].get(s)
            line = (
                index
                | {
                    "training_nmse": m["loss"],
                    "signature": m["signature"],
                    "in_reselection_pool": s in p["qualified"],
                    "in_near_band": s in p["band"],
                    "numerical_reference": p["reference"]["key"] == s,
                    "earlier_winner": d["original"] == s,
                    "earlier_ai_review": seen["review"]["verdict"] if seen else "",
                }
                | verdicts(d, s, "")
            )
            sources = {"primary": m}
            if second:
                line.update(verdicts(second[k], s, "sentence_"))
                sources["sentence"] = second[k]["models"][s]
            runs.append(line)
            for version, source in sources.items():
                record = source["cases"]["effects"]
                for x in [*record["checks"], *record["optional"]]:
                    v = x.get("positive", {}).get("effect", {})
                    tests.append(
                        index
                        | {
                            "reading": version,
                            "coverage": record["covered"],
                            "citation": x.get("citation", ""),
                            "role": x["role"],
                            "source": x.get("source", ""),
                            "target": x.get("target", ""),
                            "question": x["kind"],
                            "result": x["status"],
                            "basis": x.get("basis", "formal"),
                            "veto": bool(x.get("veto")),
                            "intervention": v.get("quantity", ""),
                            "requested": v.get("request", ""),
                            "analytic": v.get("analytic", ""),
                            "sampled": v.get("grid", ""),
                            "peak_abs": v.get("sample", {}).get("peak", ""),
                            "mesh": v.get("sample", {}).get("mesh", ""),
                        }
                    )
    return runs, tests


def as_csv(rows: list[dict]) -> str:
    """Avoid spreadsheet evaluation of a textual cell."""
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=rows[0].keys())
    writer.writeheader()
    for row in rows:
        if row.keys() != rows[0].keys():
            raise ValueError("Missing spreadsheet field")
        writer.writerow(
            {
                k: "'" + x
                if isinstance(x, str) and x.lstrip().startswith(("=", "-", "+", "@"))
                else x
                for k, x in row.items()
            }
        )
    return out.getvalue()


def html(payload: dict) -> str:
    """Embed the evidence as data. Never insert a model string into JavaScript."""
    template = (HERE / "reader.html").read_text()
    app = (HERE / "reader.js").read_text()
    message = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    if template.count("%%SCRIPT%%") != 1 or template.count("%%DATA%%") != 1:
        raise ValueError("Unexpected report shell")
    data = (
        message.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    )
    return template.replace("%%SCRIPT%%", app).replace("%%DATA%%", data)


def atomic(path: Path, content: str):
    if path.is_symlink():
        raise ValueError("Linked path for report")
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf-8", delete=False, newline=""
    ) as stream:
        stream.write(content)
    os.replace(stream.name, path)


def build(
    folder: Path,
    effects: Path,
    score: str,
    contrasts: str,
    neutral: str,
    extra: str | None = None,
    axes: str | None = None,
):
    payload, data, second, names = report_data.gather(
        folder, effects, score, contrasts, neutral, extra, axes
    )
    models, claims = tables(payload["systems"], data, second, names)
    if len(models) != payload["primary"]["stats"]["all"]["n"]:
        raise ValueError("Incomplete export")
    for name, content in (
        ("equations.csv", as_csv(models)),
        ("requirements.csv", as_csv(claims)),
        ("REPORT.html", html(payload)),
    ):
        dest = folder / name
        atomic(dest, content)
        print(name, ids.sha(dest), len(content), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "effects"):
        cli.add_argument(k, type=Path)
    for k in ("score", "contrasts", "neutral"):
        cli.add_argument(k)
    cli.add_argument("--extra")
    cli.add_argument("--axes")
    build(**vars(cli.parse_args()))
