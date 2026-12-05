"""Report how a direct and a delayed nonlinear input affect whole-event forecasts."""

from __future__ import annotations

import hashlib
from collections import Counter
from fractions import Fraction
from html import escape
from math import fsum
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.audit_memory_path_rates import shared_slots
from scripts.report_bounded_rehearsal import STYLE, number
from scripts.report_t2_meal_revision_policy import _table
from scripts.report_witness_nonlinear import _equation_text, _figure, _panel_text
from scripts.run_turn_constrained_memory import prior


def equation(model: dict) -> str:
    """Print the exact placement of the nonlinear term in the fitted equations."""
    lines = _equation_text(model).splitlines()
    if term := model.get("quadratic_memory"):
        if model.get("kind") != "lag":
            raise ValueError("A delayed product requires a memory equation")
        (a, b), (u, v) = term["inputs"], term["centers"]
        product = f"({a} - ({u:.7g}))"
        product += "²" if a == b and u == v else f" ({b} - ({v:.7g}))"
        gain = term["coefficient"]
        lines[1] += f" {'+' if gain >= 0 else '-'} {abs(gain):.7g} {product}"
    return "\n".join(lines)


def _frames(data: dict, ids: list, target: str, models: dict) -> list[dict]:
    """Roll forward from the recorded initial target and the supplied inputs."""
    from scripts.run_witness_memory_paths import predict

    frames = []
    for key in ids:
        if not key.startswith("train_"):
            raise ValueError("The memory-path report requires training observations")
        row = data[key]
        estimates = {
            label: predict(model, row, target) for label, model in models.items()
        }
        frames.append(
            {
                "id": key,
                "time": row["time"],
                "observed": row["targets"][target],
                "predictions": estimates,
            }
        )
    return frames


def contrast_curves(frames: list[dict], weights: dict) -> tuple:
    """Use the registered event weights on the same grid for every forecast."""
    by_event = {frame["id"]: frame for frame in frames}
    if not weights or not weights.keys() <= by_event.keys():
        raise ValueError("Contrast events absent from the fitting panel")
    w = {key: float(Fraction(v)) for key, v in weights.items()}
    first = by_event[next(iter(w))]
    t = np.asarray(first["time"])
    labels = list(first["predictions"])
    members = [by_event[e] for e in w]
    if any(not np.array_equal(t, x["time"]) for x in members):
        raise ValueError("Contrast requires a common time grid")
    if any(set(x["predictions"]) != set(labels) for x in members):
        raise ValueError("Missing a model's forecast on a contrast event")

    def weighted(arrays):
        return np.array(
            [
                fsum(weight * x for weight, x in zip(w.values(), v, strict=True))
                for v in zip(*arrays, strict=True)
            ]
        )

    obs = weighted([x["observed"] for x in members])
    curves = {
        label: weighted([x["predictions"][label] for x in members]) for label in labels
    }
    return t, obs, curves


def _contrast(
    root: Path, name: str, frames: list, weights: dict, unit: str, outcomes: dict
) -> str:
    """Compare signs at both observed extremes as well as the whole contrast."""
    t, observed, curves = contrast_curves(frames, weights)
    indices = sorted({int(np.argmin(observed)), int(np.argmax(observed))})
    headers = [
        "Equation",
        *(f"Time {number(t[i])} ({unit})" for i in indices),
        "Signs reproduced",
        f"Maximum contrast error ({unit})",
    ]
    rows = [["Observed", *(number(observed[i]) for i in indices), "—", "—"]]
    fig = Figure(figsize=(10.5, 3.4), dpi=140, layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    ax.axhline(0, lw=0.8, color="#aaa")
    for i in indices:
        ax.axvline(t[i], lw=0.8, color="#aaa", ls=":")
    ax.plot(t, observed, lw=2.3, color="#292929", label="Observed")
    colors = ("#126b83", "#a33f51", "#427939", "#7262a4", "#3064a4")
    styles = ("-", "--", "-.", ":")
    for j, (label, curve) in enumerate(curves.items()):
        ax.plot(
            t,
            curve,
            lw=1.6,
            label=label,
            color=colors[j % len(colors)],
            ls=styles[j % len(styles)],
        )
        audit = outcomes[label]
        predicted = [curve[i] for i in indices]
        error = np.max(np.abs(curve - observed))
        if not np.isclose(error, audit["max_contrast_error"], rtol=1e-10, atol=1e-10):
            raise ValueError("Displayed forecast disagrees with saved contrast")
        rows.append(
            [
                label,
                *(
                    number(0.0 if abs(y) <= audit["numerical_sign_tolerance"] else y)
                    for y in predicted
                ),
                "Yes" if audit["reversal_reproduced"] else "No",
                number(error),
            ]
        )
    ax.set_xlabel("Time")
    ax.set_ylabel(f"Weighted difference ({unit})")
    fig.legend(
        loc="outside upper center",
        ncols=min(5, len(curves) + 1),
        frameon=False,
        fontsize=9,
    )
    path = root / f"{name}-contrast.png"
    fig.savefig(path)
    members = ", ".join(f"{k} ({float(Fraction(v)):+.4g})" for k, v in weights.items())
    return (
        "<h3>Do the same fitted equations reproduce the reversal?</h3>"
        f"<p>The measured and predicted curves use the same signed event weights, "
        f"{escape(members)}. The dotted lines mark the observed minimum and maximum. "
        "The table tests direction at both times and reports the largest absolute "
        "contrast error across all sampled times.</p>"
        + _table(headers, rows)
        + f"<figure><img src='{path.name}' alt='Observed and fitted "
        "contrasts across the public fitting interventions'></figure>"
    )


SEARCHES = {
    "scalar": "Scalar",
    "memory": "Affine memory",
    "direct": "Direct product",
    "both": "Direct + delayed",
    "guided": "Direct + delayed, extrema constrained",
}


def _headline(summary: dict) -> str:
    """Count realized reversals and forecast promotions on the triggered groups."""
    active = {key for key, g in summary["groups"].items() if g["witnesses"]}
    folds = [f for f in summary["folds"].values() if f["group"] in active]
    if not folds:
        return (
            "<p>The fitting panels supplied no reversal to trigger this revision.</p>"
        )
    lines = []
    for route in ("direct", "both", "guided"):
        families = [
            r
            for g in active
            for key, r in summary["groups"][g]["families"].items()
            if key.startswith(route + "_")
        ]
        selected = [
            f
            for f in folds
            if (key := f["policies"][route]["selected"])
            and f["rows"][key]["family"].startswith(route + "_")
        ]
        lines.append(
            [
                SEARCHES[route],
                sum(r["verified"] for r in families),
                sum(r["reversed"] for r in families),
                sum(r["advanced"] for r in families),
                f"{len(selected)}/{len(folds)}",
            ]
        )
    return (
        "<p>The first three counts cover distinct fits on groups where the training "
        "evidence triggered revision. The final count gives the rotations where "
        "selection actually returned a product equation.</p>"
        + _table(
            [
                "Use of product",
                "Verified fits",
                "Matched both observed signs",
                "Eligible for selection",
                "Returned on triggered rotations",
            ],
            lines,
        )
    )


def _family_name(group: dict, key: str) -> str:
    if key in ("parent", "scalar"):
        return "Scalar"
    if key == "memory":
        return "Affine memory"
    label, _, _ = key.partition("_")
    term = group["families"][key]["term"]
    left, right = term["inputs"]
    name = left + "²" if left == right else f"{left} · {right}"
    return f"{SEARCHES.get(label, label)} ({name})"


def _decisions(summary: dict) -> str:
    rows = []
    for rotation, fold in summary["folds"].items():
        group = summary["groups"][fold["group"]]
        for name, label in SEARCHES.items():
            decision = fold["policies"][name]
            row = fold["rows"].get(decision["selected"])
            rows.append(
                [
                    rotation.replace("_a", " · original").replace("_b", " · swapped"),
                    label,
                    decision["cells"],
                    decision["advanced"],
                    decision["reason"].replace("_", " "),
                    _family_name(group, row["family"]) if row else "—",
                    _panel_text(decision.get("confirmation")),
                ]
            )
    return _table(
        [
            "Rotation",
            "Search",
            "Rate cells",
            "Eligible after fitting",
            "Selection decision",
            "Returned forecast",
            "Confirmation NMSE · features",
        ],
        rows,
    )


def _capacity(group: dict, unit: str) -> str:
    entries = []
    illustration = None
    for check in group["capacity"]:
        t = check["term"]["inputs"]
        term = t[0] + "²" if t[0] == t[1] else " · ".join(t)
        results = check["result"]
        paths = dict(results["paths"])
        if guided := results.get("guided_joint"):
            paths["joint, extrema constrained"] = guided
            if guided.get("status") == "verified" and illustration is None:
                illustration = (term, results["paths"]["joint"], guided)
        for route, details in paths.items():
            possible = {True: "Yes", False: "No", None: "Unresolved"}
            entries.append(
                [
                    term,
                    route,
                    number(check["result"]["feedback"]),
                    number(check["result"]["decay"]),
                    possible[details.get("reversal_possible")],
                    possible[details.get("minimax_reversal_reproduced")],
                    number(details.get("contrast_error_floor")),
                ]
            )
    if not entries:
        return "<p>This fitting group supplied no reversal to trigger a new fit.</p>"
    result = (
        "<h3>What could each equation reproduce before trajectory fitting?</h3>"
        "<p>At the common reference rates, this calculation fits only the weighted "
        "difference. The final column gives the smallest attainable maximum error "
        "over the sampled contrast curve, calculated numerically. A small error "
        "here can coexist with large errors on individual trajectories.</p>"
        + _table(
            [
                "Centered product",
                "Route",
                "Target feedback",
                "Memory decay",
                "Both signs possible",
                "Best contrast fit matched signs",
                f"Contrast-only error ({unit})",
            ],
            entries,
        )
    )
    if illustration:
        term, free, guided = illustration
        result += (
            f"<p>For {escape(term)} at the inherited rates, the two freely fitted "
            "gains achieve a maximum weighted error of "
            f"{number(free['contrast_error_floor'])} {escape(unit)}. Requiring half "
            "the observed rise and fall raises the lower bound on that error to "
            f"<strong>{number(guided['dual_lower_bound'])} {escape(unit)}</strong>. "
            "That forces at least one individual target error of "
            f"{number(guided['per_observation_error_floor'])} {escape(unit)}.</p>"
        )
        for support in guided["support"]:
            if (
                support["error_row"]
                and support["constraint_index"] == guided["worst_index"]
            ):
                parts = [
                    a * b
                    for a, b in zip(
                        support["signed_response"],
                        guided["attaining_gains"],
                        strict=True,
                    )
                ]
                result += (
                    f"<p>At time {number(guided['worst_time'])}, the immediate "
                    f"contribution is {parts[0]:+.5g} {escape(unit)} and the "
                    f"delayed contribution is {parts[1]:+.5g} {escape(unit)}. "
                    f"Their sum is {number(fsum(parts))} {escape(unit)} against "
                    f"{number(support['rhs'])} {escape(unit)} observed. The two "
                    "gains needed to reach half the later extrema magnify this earlier "
                    "difference. Other feedback and decay rates change these "
                    "numbers.</p>"
                )
                break
    return result


def _rate_audit(root: Path, public: Path, key: str, summary: dict) -> str:
    """Include a fitting-only rate audit if it matches the reported experiment."""
    directory = root / key / "contrast-rate-audit"
    if not (directory / "summary.json").is_file():
        return ""
    audit = sealed_read(directory / "summary.json")
    audit_plan = sealed_read(directory / "plan.json")
    fitting = sealed_read(root / key / "fitting.json")
    group = summary["groups"][key]
    if (
        audit["plan"] != audit_plan["artifact_sha256"]
        or audit_plan["protocol"] != "witness-memory-path-rate-audit-1"
        or audit_plan["post_hoc"] is not True
        or audit_plan["fit_plan"] != summary["plan"]
        or sealed_read(root / "plan.json")["artifact_sha256"] != summary["plan"]
        or audit_plan["group"] != key
        or audit_plan["fitting_events"] != sorted(group["events"])
        or audit_plan["target"] != summary["target"]
        or audit_plan["fitting_receipt"] != fitting["artifact_sha256"]
        or audit_plan["public_train_sha256"]
        != hashlib.sha256((public / "train.json").read_bytes()).hexdigest()
        or fitting["plan"] != summary["plan"]
        or fitting["group"] != group
    ):
        raise ValueError(
            "Rate contrast audit differs from the reported fitting experiment"
        )
    if len(audit["witnesses"]) != len(group["witnesses"]):
        raise ValueError("Rate contrast audit describes different fitting witnesses")
    sections = ["<h3>What changes across the tested rates?</h3>"]
    unit = escape(summary["unit"])
    for j, (result, witness) in enumerate(
        zip(audit["witnesses"], group["witnesses"], strict=True)
    ):
        term = result["term"]
        slots = shared_slots(group, fitting["menus"], term)
        if slots != result["indices"] or result["weights"] != witness["weights"]:
            raise ValueError(
                "Rate contrast audit used different rate cells or event weights"
            )
        anchor = group["anchor"]["index"]
        a, d = group["rates"][anchor]
        receipt = sealed_read(
            directory / f"witness-{j:02}" / "rates" / f"{anchor:03}.json"
        )
        expected = content_hash(
            [audit_plan["artifact_sha256"], witness, term, anchor, a, d]
        )
        if receipt["upstream"] != expected:
            raise ValueError("Inherited-rate contrast receipt has different inputs")
        trial = receipt["result"]["profiles"]["half_amplitude"]
        rows = []
        for mode in ("free", "half_amplitude"):
            info = result["rates"][mode]
            best = info["best_verified"] or {}
            floor = info["lower_bound_across_tested_rates"]
            rows.append(
                [
                    "Free gains" if mode == "free" else "Extrema constrained",
                    number(best.get("feedback")),
                    number(best.get("decay")),
                    number(best.get("contrast_error_floor")),
                    number(floor / result["weight_l1"]),
                    f"{len(info['rate_indices_exceeding_fitting_nmse_0_10'])}/{len(slots)}",
                    ", ".join(
                        f"{n} {s.replace('_', ' ')}"
                        for s, n in info["status_counts"].items()
                    ),
                ]
            )
        sections.append(
            f"<p>The post-hoc audit reused all {len(slots)} rate pairs actually "
            "tried for the first nominated product. With the half-amplitude bounds "
            f"at the inherited rates, the weighted error is at least "
            f"{number(trial.get('dual_lower_bound'))} {unit} and the fitting NMSE "
            f"is at least {number(trial.get('fitting_nmse_floor'))}. The table "
            "shows which pairs this test can eliminate at the 0.10 fitting threshold. "
            "A lower bound below the threshold leaves the full fit open.</p>"
            + _table(
                [
                    "Gain constraints",
                    "Best verified feedback",
                    "Best verified decay",
                    f"Best verified contrast error ({unit})",
                    f"Individual error bound valid for all tested rates ({unit})",
                    "Rates ruled out by NMSE bound",
                    "Numerical status",
                ],
                rows,
            )
        )
    link = f"{escape(key)}/contrast-rate-audit/summary.json"
    sections.append(
        "<p>Forecast selections were sealed before this analysis. "
        f"<a href='{link}'>Sealed rate audit</a></p>"
    )
    return "".join(sections)


def _display(fold: dict, group: dict) -> dict:
    """Choose each family's diagnostic model using the saved fitting-only ordering."""
    labels = {"parent": "Scalar"}
    for family, rid in fold["examples"].items():
        if rid and (family == "memory" or family.endswith("_1")):
            labels.setdefault(rid, _family_name(group, family))
    for p in fold["policies"].values():
        key = p["selected"]
        if key and key not in labels:
            labels[key] = "Selected " + _family_name(group, fold["rows"][key]["family"])
    return {label: fold["rows"][key] for key, label in labels.items()}


def _families(group: dict) -> str:
    reasons = Counter()
    rows = []
    for key, r in group["families"].items():
        if key.startswith("guided_"):
            reasons.update(r.get("fitting_dispositions", {}))
        rows.append(
            [
                _family_name(group, key),
                r.get("grid_cells", "—"),
                r["verified"],
                r["reversed"],
                r["advanced"],
                ", ".join(
                    f"{n} {s.replace('_', ' ')}" for s, n in r["statuses"].items()
                ),
            ]
        )
    result = (
        "<p>Verified fits reproduce the numerical constraints for their rate "
        "pair. Advancement additionally requires the fitting shape and forecast "
        "checks.</p>"
        + _table(
            [
                "Family",
                "Rate cells",
                "Verified fits",
                "Reproduced both signs",
                "Advanced",
                "Fit outcomes",
            ],
            rows,
        )
    )
    if reasons:
        result += (
            "<p>Of the fits constrained to reproduce both extrema, "
            f"{reasons['exceeds_fitting_nmse']} exceeded the fitting NMSE limit of "
            f"0.10, and {reasons['loses_protected_fitting_shape']} met that limit "
            "but lost a feature the scalar parent had matched. An above-limit fit "
            "can also lose previously matched features.</p>"
        )
    return result


def _rotation(
    root: Path, key: str, fold: dict, group: dict, data: dict, target: str, unit: str
) -> str:
    chosen = _display(fold, group)
    rows = []
    losses = []
    for family, key_id in fold["examples"].items():
        if key_id is None:
            continue
        row = fold["rows"][key_id]
        if family.startswith("guided_"):
            baseline = fold["rows"]["parent"]["fitting"]["events"]
            failures = row.get("lost_features")
            if failures is None:
                failures = [
                    (e, k)
                    for e, vals in row["fitting"]["events"].items()
                    for k, v in vals["features"].items()
                    if v is False and baseline[e]["features"][k] is True
                ]
            losses.append(
                [
                    _family_name(group, family),
                    number(row["fitting"]["mean_nmse"]),
                    row["fitting_disposition"].replace("_", " "),
                    len(failures),
                    ", ".join(f"{e} {k.replace('_', ' ')}" for e, k in failures) or "—",
                ]
            )
        outcomes = row["reversal"]
        sign = ", ".join("Yes" if v["reversal_reproduced"] else "No" for v in outcomes)
        rows.append(
            [
                _family_name(group, family),
                *[
                    _panel_text(row.get(p))
                    for p in ("fitting", "selection", "confirmation")
                ],
                sign or "—",
            ]
        )
    parts = [
        f"<p>Selection events {escape(', '.join(fold['events']['selection']))}. "
        f"Confirmation events {escape(', '.join(fold['events']['confirmation']))}.</p>",
        "<p>One fit per family is chosen using fitting events. The scores below "
        "show how those diagnostic fits behave even when the selector returns "
        "a different equation.</p>",
        _table(
            [
                "Diagnostic fit",
                "Fitting NMSE · features",
                "Selection NMSE · features",
                "Confirmation NMSE · features",
                "Observed reversal",
            ],
            rows,
        ),
    ]
    if losses:
        parts.append(
            "<details><summary>Which fitting features did the extrema-constrained "
            "equations lose?</summary><p>Each row describes the fitting-only "
            "representative. Each listed feature had passed for the scalar parent "
            "on the same event.</p>"
            + _table(
                [
                    "Fit",
                    "Fitting NMSE",
                    "Fitting decision",
                    "Lost checks",
                    "Previously matched event features",
                ],
                losses,
            )
            + "</details>"
        )
    for p in ("fitting", "selection", "confirmation"):
        ids = fold["events"][p]
        ready = {
            label: r["model"]
            for label, r in chosen.items()
            if all("nmse" in (r[p] or {}).get("events", {}).get(e, {}) for e in ids)
        }
        if not ready:
            continue
        frames = _frames(data, ids, target, ready)
        if p == "fitting":
            for i, w in enumerate(group["witnesses"]):
                outcomes = {label: chosen[label]["reversal"][i] for label in ready}
                parts.append(
                    _contrast(root, f"{key}-{i}", frames, w["weights"], unit, outcomes)
                )
        parts.extend(
            (
                f"<h3>{p.capitalize()} interventions</h3>",
                _figure(root, key + "-" + p, frames, target, unit),
            )
        )
    parts.append("<h3>Equations in the figures</h3>")
    for label, r in chosen.items():
        parts.append(
            f"<p><strong>{escape(label)}</strong></p><pre>{escape(equation(r['model']))}</pre>"
        )
    return "".join(parts)


def render(root: Path, public: Path, summary: dict) -> None:
    """Render the sealed development comparison, using training trajectories only."""
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>Direct and delayed response</title><style>{STYLE}</style></head><body>"
        "<h1>Can a direct and a delayed input explain the observed reversal?</h1>",
        f"<p>Public task <code>{escape(summary['task'])}</code></p>",
    ]
    if summary["status"] == "complete":
        target, unit = summary["target"], summary["unit"]
        parts.extend(
            (
                "<p>The same centered input product can enter the target equation "
                "directly and reach the target through the existing memory state. "
                "The two coefficients can have opposite signs. The experiment "
                "asks whether this extra freedom improves predictions on other "
                "whole training events.</p>",
                _headline(summary),
                "<p>The constrained fits require the predicted weighted difference "
                "to reach half the observed magnitude with the correct sign at each "
                "measured extreme. This fitting requirement is stronger than "
                "matching signs. All fitted models must also preserve the registered "
                "quiet-event and turn bounds.</p>"
                "<p>Each rotation has separate fitting, selection and confirmation "
                "events. The choice is sealed before confirmation is scored. Groups "
                "share interventions across rotations and use a previously studied "
                "equation structure. Only public training events enter this "
                "experiment. Every search can return the scalar parent. When fitting "
                "provides no reversal, the three product policies use the same memory "
                "candidates as the affine control.</p><h2>Returned forecasts</h2>",
                _decisions(summary),
            )
        )
        for g, v in summary["groups"].items():
            parts.extend(
                (
                    f"<h2>Fitting group {escape(g)}</h2>",
                    f"<p>{escape(', '.join(v['events']))}</p>",
                    _capacity(v, unit),
                    _rate_audit(root, public, g, summary),
                    _families(v),
                )
            )
        data = prior.fixed.pilot.load_rows(public, "train")
        for i, (key, fold) in enumerate(summary["folds"].items()):
            if i:
                parts.append(f"<details><summary>Rotation {escape(key)}</summary>")
            parts.extend(
                (
                    f"<h2>Rotation {escape(key)}</h2>",
                    _rotation(
                        root,
                        key,
                        fold,
                        summary["groups"][fold["group"]],
                        data,
                        target,
                        unit,
                    ),
                )
            )
            if i:
                parts.append("</details>")
    else:
        parts.append(f"<p>{escape(summary.get('reason', summary['status']))}</p>")
    (root / "REPORT.html").write_text(
        "".join(parts) + "</body></html>", encoding="utf-8"
    )
