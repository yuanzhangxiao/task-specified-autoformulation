"""Audit reactor equation structures and forecasts after selection is frozen."""

from __future__ import annotations

import argparse
import hashlib
from html import escape
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.optimize import nnls

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.search.topology_compatibility import CompleteTrajectory
from autoformalism.staged_topology import content_hash
from scripts.report_bounded_rehearsal import STYLE, number
from scripts.report_cstr_shape_revision import _plot_events
from scripts.report_t2_meal_revision_policy import _table

# Physical coefficients of a(Tf-T) + b(Tj-T) + c(Cf-C) - k C'.
_BALANCE = ({"Tf": 1, "T": -1}, {"Tj": 1, "T": -1}, {"Cf": 1, "C": -1}, {"d(C)": -1})
TIE_TOLERANCE = 0.01


def _column(term: dict) -> dict:
    """Expand an independently weighted grammar term in physical coordinates."""
    kind, channels = term["kind"], term["channels"]
    size = {"constant": 0, "level": 1, "contrast": 2, "increment": 1}
    if (
        not isinstance(channels, (list, tuple))
        or kind not in size
        or len(channels) != size[kind]
        or len(set(channels)) != len(channels)
    ):
        raise ValueError(f"Unrecognized term {term}")
    if any(not isinstance(c, str) or not c.isidentifier() for c in channels):
        raise ValueError("Invalid channel symbol")
    if kind == "constant":
        return {"1": 1}
    if kind == "contrast":
        return {channels[0]: 1, channels[1]: -1}
    if kind == "increment":
        return {f"d({channels[0]})": 1}
    return {channels[0]: 1}


def _coordinates(terms: list[dict]) -> tuple:
    columns = [_column(t) for t in terms]
    keys = sorted(set().union(*columns, *_BALANCE))
    model = np.array([[c.get(k, 0.0) for c in columns] for k in keys])
    basis = np.array([[c.get(k, 0.0) for c in _BALANCE] for k in keys])
    return keys, model, basis


def _relative(violation: float, scale: float) -> float:
    return abs(violation) / scale if scale else 0.0


def assess_balance(terms: list[dict]) -> dict:
    """Separate symbolic equality of linear families from a particular fitted vector.

    Each term has its own free coefficient. Positive fitted signs and restrictions
    holding for all coefficients therefore receive separate fields. Tolerance is
    a descriptive relative coefficient discrepancy, independent of forecast score.
    """
    if not terms:
        raise ValueError("An empty equation has no fitted balance to assess")
    keys, model, basis = _coordinates(terms)
    coefs = np.array([t["coefficient"] for t in terms], dtype=float)
    if not np.isfinite(coefs).all():
        raise ValueError("Finite physical coefficients required")
    theta = dict(zip(keys, (model @ coefs).tolist(), strict=True))
    model_rank = int(np.linalg.matrix_rank(model))
    combined_rank = int(np.linalg.matrix_rank(np.column_stack((model, basis))))
    same = combined_rank == model_rank == 4
    contains = combined_rank == model_rank
    a, b, c, k = theta["Tf"], theta["Tj"], theta["Cf"], -theta["d(C)"]
    thermal_error = _relative(theta["T"] + a + b, max(abs(theta["T"]), abs(a) + abs(b)))
    stock_error = _relative(theta["C"] + c, max(abs(theta["C"]), abs(c)))
    outside = {
        key: value
        for key, value in theta.items()
        if key not in {"T", "Tf", "Tj", "Cf", "C", "d(C)"} and value != 0.0
    }
    signs = min(a, b, c, k) > 0 and theta["C"] < 0 and theta["T"] < 0
    return {
        "symbolic_family": "same four-dimensional family"
        if same
        else "larger family containing balance"
        if contains
        else "restricted subfamily of balance"
        if combined_rank == 4
        else "does not span the balance family",
        "symbolic_rank": model_rank,
        "same_linear_family": same,
        "contains_full_linear_family": contains,
        "physical_coefficients": theta,
        "positive_balance_signs": signs,
        "relative_thermal_tie_error": thermal_error,
        "relative_stock_tie_error": stock_error,
        "outside_terms": outside,
        "fitted_within_one_percent": bool(
            signs and not outside and max(thermal_error, stock_error) <= TIE_TOLERANCE
        ),
    }


def _rank_stats(raw: np.ndarray) -> dict:
    """Rank and condition number after scaling columns to unit Euclidean norm."""
    norms = np.linalg.norm(raw, axis=0)
    singular = np.linalg.svd(raw / np.where(norms > 0, norms, 1), compute_uv=False)
    rank = int(
        np.count_nonzero(singular > max(raw.shape) * np.finfo(float).eps * singular[0])
    )
    return {
        "rank": rank,
        "columns": raw.shape[1],
        "condition": float(singular[0] / singular[-1])
        if rank == raw.shape[1]
        else None,
    }


def _min_heat(row, exchange: float, coupling: float) -> float:
    stock = np.array(row.auxiliaries["C"])
    excess = np.array(row.inputs["Cf"]) - stock
    lower = exchange * np.minimum(excess[:-1], excess[1:])
    lower -= coupling * np.diff(stock) / np.diff(row.time)
    return float(np.min(lower))


def training_diagnostics(terms: list[dict], rows: list) -> dict:
    """Compare integrated RHSs on supplied training events after selection is frozen.

    The post-hoc positive projection onto the reference is descriptive. Its
    gains are never returned to a proposer or deployed as a forecast.
    """
    if not rows or any(not row.trajectory_id.startswith("train_") for row in rows):
        raise ValueError(
            "Supply only training events to the post-selection equation audit"
        )
    keys, model, basis = _coordinates(terms)
    blocks = []
    for row in rows:
        signals = row.inputs | row.auxiliaries | row.targets
        dt = np.diff(row.time)
        values = []
        for key in keys:
            if key == "1":
                value = dt
            elif key.startswith("d("):
                value = np.diff(signals[key[2:-1]])
            else:
                x = np.asarray(signals[key])
                value = dt * (x[1:] + x[:-1]) / 2
            values.append(value)
        blocks.append(np.column_stack(values))
    integrals = np.vstack(blocks)
    candidate = integrals @ model
    reference = integrals @ basis
    y = candidate @ np.asarray([t["coefficient"] for t in terms], dtype=float)
    scale = np.maximum(np.linalg.norm(reference, axis=0), 1e-15)
    weights = nnls(reference / scale, y)[0] / scale
    discrepancy = np.linalg.norm(y - reference @ weights)
    total = np.linalg.norm(y)
    audit = assess_balance(terms)
    heat = {}
    if audit["same_linear_family"] and audit["positive_balance_signs"]:
        theta = audit["physical_coefficients"]
        heat = {
            "minimum_reconstructed_heat": min(
                _min_heat(row, theta["Cf"], -theta["d(C)"]) for row in rows
            )
        }
    return {
        **heat,
        "events": len(rows),
        "intervals": len(y),
        "candidate": _rank_stats(candidate),
        "reference": _rank_stats(reference),
        "relative_integral_discrepancy": float(discrepancy / total)
        if total > 0
        else None,
        "reference_projection": dict(
            zip(("a", "b", "c", "k"), weights.tolist(), strict=True)
        ),
    }


def render_report(root: Path, arms: dict, events: dict, selection: str = "") -> Path:
    """Render sealed forecasts supplied by the caller. Never access benchmark splits."""
    root.mkdir(parents=True, exist_ok=True)
    labels = {arm: row.get("label", arm) for arm, row in arms.items()}
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        "<title>CSTR discovery</title>",
        f"<style>{STYLE}</style><h1>CSTR equation discovery from public data</h1>",
        "<p>Discovery starts with the public target, supplied concentration and jacket "
        "temperature, feed schedules, and training events. The earlier study supplied "
        "a reactant balance. Here that equation serves as a reference after model "
        "selection.</p>",
    ]
    if not arms:
        raise ValueError("An experiment report requires arms")
    if selection:
        parts.extend(["<h2>Training decision</h2>", "<p>" + escape(selection) + "</p>"])
    seen = {}
    for arm, row in arms.items():
        parts += [
            f"<h2>{escape(labels[arm])}</h2>",
            f"<p>{escape(row.get('status', ''))}</p>",
        ]
        if row.get("terms"):
            term_id = content_hash(row["terms"])
            if term_id in seen:
                parts.append(f"<p>Same fitted equation as {escape(seen[term_id])}.</p>")
                continue
            seen[term_id] = labels[arm]
        if row.get("equation"):
            parts.append(f"<pre>{escape(row['equation'])}</pre>")
        if row.get("terms"):
            audit = assess_balance(row["terms"])
            parts.append(
                _table(
                    [
                        "Family compared with reference",
                        "Signs of fitted effects",
                        "Thermal tie discrepancy",
                        "Concentration tie discrepancy",
                    ],
                    [
                        [
                            audit["symbolic_family"],
                            "agree" if audit["positive_balance_signs"] else "differ",
                            f"{audit['relative_thermal_tie_error']:.3%}",
                            f"{audit['relative_stock_tie_error']:.3%}",
                        ]
                    ],
                )
            )
        if row.get("diagnostics"):
            d = row["diagnostics"]
            parts.append(
                "<p>On all training events the interval design has rank "
                f"{d['candidate']['rank']}/{d['candidate']['columns']} "
                f"(scaled condition number {number(d['candidate']['condition'])}). "
                "The closest nonnegative reference balance on these intervals leaves "
                "relative RHS integral discrepancy "
                f"{number(d['relative_integral_discrepancy'])}.</p>"
            )
            if "minimum_reconstructed_heat" in d:
                parts.append(
                    "<p>The reconstructed reaction-heat contribution stays above "
                    f"{number(d['minimum_reconstructed_heat'])} K per time unit "
                    "on the piecewise-linear training segments.</p>"
                )
    parts.extend(
        [
            "<h2>Structural reference</h2><pre>"
            "dT/dt = a(Tf - T) + b(Tj - T) + c(Cf - C) - k dC/dt</pre>",
            "<p>Feed and measured concentration have equal and opposite coefficients. "
            "The temperature coefficient equals the negative sum of the feed and "
            "jacket coefficients. The concentration increment has a negative "
            "coefficient. Comparing coefficient spans tests which ties hold for every "
            "fit. Checking the fitted signs tests one realization. A larger family "
            "or a close forecast can leave these ties unidentified.</p>",
        ]
    )
    for split in ("confirmation", "validation"):
        panel = events.get(split, {})
        if not panel:
            continue
        fig = f"figures/{split}.png"
        title = (
            "Training confirmation"
            if split == "confirmation"
            else "Official validation"
        )
        parts.append(f"<h2>{title}</h2>")
        scores = []
        for arm in arms:
            rows = [row.get("scores", {}).get(arm, {}) for row in panel.values()]
            nmse = [r["nmse"] for r in rows if r.get("nmse") is not None]
            scores.append(
                [
                    labels[arm],
                    f"{len(nmse)}/{len(panel)}",
                    number(fmean(nmse) if len(nmse) == len(panel) else None),
                    f"{sum(r.get('joint_pass') is True for r in rows)}/{len(panel)}",
                ]
            )
        parts.append(
            _table(["Arm", "Scored", "Mean event NMSE", "All features passed"], scores)
        )
        curves = {}
        for arm, label in labels.items():
            available = [v["predictions"].get(arm) for v in panel.values()]
            if all(c is None for c in available):
                continue
            equivalent = next(
                (
                    k
                    for k in curves
                    if available == [v["predictions"].get(k) for v in panel.values()]
                ),
                None,
            )
            if equivalent is None:
                curves[arm] = label
            else:
                parts.append(
                    f"<p>{escape(label)} has exactly the same forecasts here as "
                    f"{escape(curves[equivalent])}. The two curves coincide.</p>"
                )
        _plot_events(root / fig, panel, curves)
        parts.append(
            f'<img src="{fig}" alt="Measured and forecast temperature, {split}">'
        )
    path = root / "REPORT.html"
    path.write_text("".join(parts) + "</html>", encoding="utf-8")
    return path


def format_equation(terms: list[dict]) -> str:
    """Print the original selected basis with physical-unit fitted coefficients."""
    pieces = []
    for term in terms:
        weight = term["coefficient"]
        channels = term["channels"]
        if term["kind"] == "contrast":
            label = "(" + " - ".join(channels) + ")"
        elif term["kind"] == "increment":
            label = "d" + channels[0] + "/dt"
        elif term["kind"] == "level":
            label = channels[0]
        else:
            label = ""
        sign = "-" if weight < 0 else "+" if pieces else ""
        pieces.append(f"{sign} {abs(weight):.6g} {label}".strip())
    return "dT/dt = " + " ".join(pieces)


def render_frozen(root: Path, public: Path) -> Path:
    """Verify the frozen study chain before rendering. Read only training covariates."""
    plan = sealed_read(root / "plan.json")
    frozen = sealed_read(root / "frozen.json")
    summary = sealed_read(root / "summary.json")
    evaluated = sealed_read(root / "evaluation.json")
    forecasts = sealed_read(root / "forecasts.json")
    data = frozen["result"]
    if (
        frozen["upstream"] != plan["artifact_sha256"]
        or summary["frozen"] != content_hash(data)
        or evaluated["forecasts"] != content_hash(forecasts["result"])
        or evaluated["panels"]["confirmation"] != data["confirmation"]
    ):
        raise ValueError("Inconsistent study receipt chain")
    val = evaluated["panels"]["validation"]
    if set(val) != set(forecasts["result"]) or any(
        any(row[k] != val[e][k] for k in ("time", "predictions", "errors"))
        for e, row in forecasts["result"].items()
    ):
        raise ValueError("Validation forecast differs from its frozen receipt")
    train_path = public / "train.json"
    if (
        hashlib.sha256(train_path.read_bytes()).hexdigest()
        != (plan["public_files"]["train.json"])
    ):
        raise ValueError("Training packet differs from study plan")
    rows = [
        CompleteTrajectory(
            trajectory_id=r["trajectory_id"],
            time=r["time"],
            targets=r["targets"],
            auxiliaries=r["auxiliaries"],
            inputs=r["external_inputs"],
            covariates=r.get("fixed_covariates", {}),
        )
        for r in read_seal(train_path)["rows"]
    ]
    descriptions = {
        "parent": (
            "Level-only starting equation",
            "Lowest initial fitting loss in the level-only grammar.",
        ),
        "levels": (
            "Revision using levels",
            "Revision controller with levels and same-unit differences.",
        ),
        "levels_and_changes": (
            "Revision using levels and increments",
            "Revision controller with access to supplied-signal increments.",
        ),
        "full_grammar_start": (
            "Direct start with increments",
            "Independent selection by initial training rollout in the full grammar.",
        ),
    }
    arms = {}
    parent = data["models"]["parent"]["id"]
    for name, (label, status) in descriptions.items():
        model = data["models"][name]
        multiple = model.get("equivalent_supports", 1)
        if name in data["decisions"]:
            status += (
                " Training retained the starting equation."
                if parent == model["id"]
                else " Training retained a revised equation."
            )
        if multiple > 1 and (name == "parent" or parent != model["id"]):
            status += f" {multiple} sets of terms span this same equation family."
        arms[name] = {
            "label": label,
            "status": status,
            "terms": model["terms"],
            "equation": format_equation(model["terms"]),
            "diagnostics": training_diagnostics(model["terms"], rows),
        }
    diag = data["diagnosis"]
    if diag["feature"] is None:
        decision = (
            "The starting equation triggered no feature failure repeated on at least "
            "two discovery events. The revision controller therefore kept the parent. "
            "The direct start chooses independently from the expanded grammar."
        )
    else:
        decision = (
            f"On discovery events the revision controller targeted {diag['target']}, "
            f"using the repeated {diag['feature'].replace('_', ' ')} failure. "
            "It requires improvement on at least two confirmation events while "
            "protecting every previous feature pass and mean NMSE. The direct start "
            "selects independently from the expanded grammar."
        )
    direct_audit = assess_balance(data["models"]["full_grammar_start"]["terms"])
    direct = summary["arms"]["full_grammar_start"]["validation"]
    original = summary["arms"]["parent"]["validation"]
    headline = (
        f"The direct start selected a {direct_audit['symbolic_family']} "
        "compared with the reference. Its mean validation NMSE was "
        f"{number(direct['mean_nmse'])}, compared with "
        f"{number(original['mean_nmse'])} for the starting equation. "
    )
    if direct_audit["same_linear_family"] and direct_audit["positive_balance_signs"]:
        headline = (
            "With supplied-signal increments available from the outset, the search "
            "selected the four-term reactant balance with the expected signs. "
            f"Mean validation NMSE was {number(direct['mean_nmse'])}, compared "
            f"with {number(original['mean_nmse'])} for the level-only parent. "
        )
    return render_report(root, arms, evaluated["panels"], selection=headline + decision)


def main() -> None:
    from scripts.run_public_cstr_discovery import OUTPUT, PUBLIC

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--public", type=Path, default=PUBLIC)
    args = parser.parse_args()
    print(render_frozen(args.root, args.public))


if __name__ == "__main__":
    main()
