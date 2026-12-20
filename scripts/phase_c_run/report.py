"""Build an offline training review after verifying the frozen batch and scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.graph_release import release

from . import decision, frontier, paired, sheets, suite

PRIOR = {"protected_gain": "compact", "expanded_feedback": "cycle"}


def _slim(view: dict) -> dict:
    """Keep the repeated endpoint evidence without duplicating all the curves."""
    result = {k: v for k, v in view.items() if k != "features"}
    features = view.get("features", {})
    repeated = features.get("repeated")
    result["repeated"] = repeated
    result["flagged"] = (
        len({w["trajectory_id"] for w in repeated}) if repeated is not None else None
    )
    result["retained"] = features.get("retained")
    result["pairs"] = len(features.get("pairs", []))
    return result


def revisit(initial: str, alternatives: dict, curves: list[dict]) -> list[dict]:
    """Recompute same-location errors in the original fit, irrespective of later flags.

    A repeated error of a single saved fit is a diagnostic. In other experiments
    it can include more points than the original multi-start warning.
    """
    if initial != "warning":
        return []
    features = alternatives.get("original", {}).get("features", {})
    by_id = {r["id"]: r for r in curves}
    checks = []
    for p in features.get("repeated", []):
        r = by_id[p["trajectory_id"]]
        k, i = p["target"], p["index"]
        y = r["obs"][k][i]
        before = r["fit"]["original"][k][i]
        after = r["fit"][r["method"]][k][i]
        if (p["time"], p["observed"], p["predicted"]) != (r["t"][i], y, before):
            raise ValueError("Unmatched original feature")
        old, new = abs(before - y), abs(after - y)
        checks.append(
            {
                "event": r["id"],
                "target": k,
                "feature": p["kind"],
                "time": p["time"],
                "observed": y,
                "original": before,
                "selected": after,
                "method": r["method"],
                "tolerance": p["floor"],
                "change_in_absolute_error": new - old,
                "within": new <= p["floor"],
            }
        )
    return checks


def _case(folder: Path, public: Path, study: dict) -> dict:
    rec, models = decision.load(folder)
    events = suite._rows(public, rec["public"])
    batch = sealed_read(folder / "replay/issued.json")
    curves = [
        {
            "id": row["trajectory_id"],
            "t": row["time"],
            "obs": row["targets"],
            "method": r["method"],
            "fit": {k: obj.get("predicted") for k, obj in r["attempts"].items()},
        }
        for row, r in zip(events, batch["records"], strict=True)
    ]
    main = study["selected"]
    before = PRIOR.get(main, main)
    return {
        "label": public.name,
        "prompt": release.packet(public)[0],
        "digest": rec["artifact_sha256"],
        "chosen": main,
        "prior": before,
        "order": rec["order"],
        "first": rec["choices"]["initial"]["route"],
        "first_reason": rec["choices"]["initial"]["reason"],
        "fallbacks": study["fallbacks"],
        "bounds": frontier.assess(events),
        "schedule_pairs": paired.summarize(events, curves),
        "recheck": revisit(
            rec["choices"]["initial"]["route"], study["alternatives"], curves
        ),
        "steps": {
            "revisions": rec["choices"]["panel"]["repair"],
            "family": rec["choices"]["comparison"]["name"],
            "accepted": rec["choices"]["comparison"]["review"]["accept"],
            "input": rec["choices"]["intervention"],
            "expansion": rec["choices"]["expansion"],
        },
        "summary": _slim(study["reported"]),
        "scores": {k: _slim(v) for k, v in study["alternatives"].items()},
        "reviews": rec["reviews"],
        "models": {
            k: {
                z: m[z]
                for z in (
                    "equations",
                    "parameters",
                    "initials",
                    "dependencies",
                    "limitations",
                    "artifact_sha256",
                )
            }
            for k, m in models.items()
        },
        "curves": curves,
    }


def render(report: dict) -> str:
    """Embed only inert JSON. The viewer writes all public text as text nodes."""
    blob = json.dumps(report, separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("viewer.html").read_text()
    return template.replace("<!--data-->", blob.replace("<", r"\u003c"))


def _tables(root: Path, cases: list[dict]) -> None:
    overview, targets, contrasts, schedules = [], [], [], []
    for m in cases:
        name, selected = m["label"], m["chosen"]
        result = m["summary"]
        review = m["reviews"][selected]
        prior = m["prior"]
        overview.append(
            [
                name,
                selected,
                result["events"],
                result["mean"],
                result["median"],
                result["worst"],
                m["first"],
                m["first_reason"],
                prior,
                m["scores"][prior]["mean"],
                result["flagged"],
                m["fallbacks"],
                review["paths"],
                review["necessary_conditions"],
                review["reading"],
                review["probability"],
                m["digest"],
            ]
        )
        for score, row in zip(result["scores"], m["curves"], strict=True):
            for y, value in score["per_target"].items():
                targets.append(
                    [
                        name,
                        row["method"],
                        score["event"],
                        y,
                        score["rmse"][y],
                        value,
                        score["nmse"],
                    ]
                )
        for p in m["schedule_pairs"]:
            schedules.append(
                [
                    name,
                    selected,
                    p["input"],
                    p["target"],
                    *p["pair"],
                    p["time"],
                    p["observed"],
                    p["predicted"],
                    p["relative_error"],
                    " ".join(p["auxiliaries"]),
                    " ".join(p["all_auxiliaries"]),
                ]
            )
        for item in result.get("contrasts", []):
            contrasts.append(
                [
                    name,
                    selected,
                    item["input"],
                    item["target"],
                    *item["pair"],
                    item["time"],
                    item["observed"],
                    item["predicted"],
                ]
            )
    cols = (
        "event target feature time observed original selected method"
        " tolerance change_in_absolute_error within"
    )
    sheets.write(
        root / "WARNINGS.csv",
        "variant " + cols,
        [
            [m["label"], *(p[k] for k in cols.split())]
            for m in cases
            for p in m["recheck"]
        ],
    )
    sheets.write(
        root / "SCORES.csv",
        "variant primary events mean_nmse median_nmse worst_nmse"
        " first_disposition first_reason"
        " before_last_expansion prior_nmse events_with_repeated_features fallbacks"
        " path_check necessary_conditions interpretation"
        " likelihood recommendation_sha256",
        overview,
    )
    sheets.write(
        root / "EVENTS.csv", "variant method event target rmse nmse event_nmse", targets
    )
    sheets.write(
        root / "MATCHED.csv",
        "variant primary input target event_A event_B time observed_B_minus_A"
        " fitted_B_minus_A waveform_relative_error other_signals_at_peak"
        " other_signals_in_event",
        schedules,
    )
    sheets.write(
        root / "CONTRASTS.csv",
        "variant method input target event_A event_B time"
        " observed_B_minus_A fitted_B_minus_A",
        contrasts,
    )


def report(root: Path, packets: list[Path]) -> Path:
    """Render the verified data only after every case has returned a score."""
    plan, record = suite.check(root, packets)
    by_name = {p.name: p for p in packets}
    tasks = [
        _case(root / "delivery" / p["public"], by_name[k], record["tasks"][k])
        for k, p in sorted(plan["public"].items())
    ]
    data = {
        "summary": record["summary"],
        "cases": tasks,
        "id": record["artifact_sha256"],
    }
    page = render(data)
    _tables(root, tasks)
    output = root / "REPORT.html"
    output.write_text(page)
    return output


def main(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("packets", type=Path, nargs="+")
    a = p.parse_args(args)
    print(report(a.root, a.packets))


if __name__ == "__main__":
    main()
