"""A compact scientific review, independent of the selection and forecast commands."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import explain, forecast, sensors


def transmission(report: dict) -> dict:
    """Keep unmatched or unresolved directions in the denominator."""
    by = defaultdict(Counter)
    for e in report.get("exchanges", []):
        counts = by[e["driver"], e["participant"], e["target"]]
        for k in ("i_to_j", "j_to_i"):
            counts[e[k]["status"]] += 1
    return {
        "status": report["status"],
        "matched_pairs": report.get("matched"),
        "model_only": [
            {"input": a, "via": b, "target": c, "directions": dict(v)}
            for (a, b, c), v in sorted(by.items())
        ],
    }


def statements(item: dict) -> list[dict]:
    out = []
    for x in item["findings"]:
        q = x["claim"]
        info = {k: v for k, v in q.items() if k not in {"evidence", "refinement"}}
        details = q.get("evidence", {})
        if "refinement" in q:
            info["refinement"] = [
                {k: v for k, v in item.items() if k != "points"}
                for item in q["refinement"]
            ]
        if details.get("basis") and details["basis"] != q.get("basis"):
            info["before_refinement"] = {
                "basis": details["basis"],
                "status": details.get("status"),
            }
        for k in ("matched", "reproduced", "substeps", "missing_controls"):
            if k in details:
                info.setdefault(k, details[k])
        info["participants"] = x["participants"]
        info["conditional_interaction"] = x["conditional_process"]["status"]
        out.append(info)
    return out


def sensor_view(obj: dict, model: str) -> dict:
    """Never substitute a post-hoc fit by a different participant for a role."""
    record = obj["models"][model]
    output = {
        "status": record["primary"]["status"],
        "refined": record["refined"]["status"],
        "channels": {},
    }
    for k, row in record["primary"].get("sensors", {}).items():
        ref = obj["references"][k]
        link = row["assignment"]
        observed = row["role"]
        claims = {
            "link": link["status"],
            "coordinates": link["eligible"],
            "status": observed["status"],
            "affine": observed.get("nmse"),
            "orientation": observed.get("orientations"),
            "near_ties": observed.get("sensitivity"),
            "positive_origin": row["role_positive"].get("nmse"),
            "contrast": row["role_contrast"].get("ratio"),
            "contrast_status": row["role_contrast"]["status"],
            "comparison_pairs": len(row["role_contrast"].get("pairs", [])),
            "monotone_nmse_bounds": {
                z: {name: d[name] for name in ("lower", "upper", "status") if name in d}
                for z, d in row["monotone"].items()
                if z in link["eligible"]
            },
            "mesh": (record["sensitivity"] or {}).get(k, {}).get("role"),
        }
        output["channels"][k] = {
            "role": claims,
            "references": {
                label: ref[label].get("nmse")
                for label in ("clock", "supplied", "observed", "constant")
            },
            "exploratory_any_coordinate": {
                "status": row["all"]["status"],
                "affine": row["all"].get("nmse"),
                "contrast": row["contrast"].get("ratio"),
                "counts": row["all"].get("selection_counts"),
            },
        }
    return output


def compact(dossier: dict, choice: dict, tag: str, panel: dict | None = None) -> dict:
    """Interpret one forecast or alternative on its own terms."""
    m = dossier["models"][tag]
    if (
        m["identity"] != "unestablished"
        or bool(choice["endorsed"]) != bool(m["formal_support"])
        or m["fit"] != choice["fit"]
        or choice["assessment"]["grade"] != m["mathematical_grade"]
    ):
        raise ValueError("Inconsistent interpretation")
    out = {
        "equations": m["equations"],
        "training_nmse": m["training_nmse"],
        "status": m["mathematical_grade"],
        "supported_reading": m["formal_support"],
        "checks": statements(m),
        "physical_identity": m["identity"],
        "scale_status": m["scale"]["status"],
        "rescalings": [
            {
                "states": v["members"],
                "factor": v["factor"],
                "same_fitting_bounds": v["in_box"],
                "max_output_shift_sd": v["max_output_change_sd"],
            }
            for v in m["scale"].get("groups", [])
        ],
        "transmission": transmission(m["transmission"]),
        "interpretations_from_unchanged_sketches": m["interpretation_proposals"],
    }
    if panel is not None:
        out["sensors"] = sensor_view(panel, tag)
    return out


def review(result: dict, dossier: dict, panel: dict | None = None) -> dict:
    """Three separate verdicts. Measurement results never replace a formal status."""
    if (
        dossier["selection"] != result[ids.DIGEST]
        or dossier["open_clauses"] != result["residuals"]
        or dossier["primary"] != result["primary"]
        or dossier["method"] != explain.source()
    ):
        raise ValueError("Different interpretation or model")
    if panel is not None and (
        panel["interpretation"] != dossier[ids.DIGEST]
        or panel["selection"] != result[ids.DIGEST]
        or panel["mapping"] != dossier["mapping"]
        or panel["method"] != sensors.sources()
    ):
        raise ValueError("Different measurement panel")
    choices = explain.chosen(result)
    mapping = {
        k: {r: ids.content_hash(v) for r, v in d.items()} for k, d in choices.items()
    }
    if mapping != dossier["mapping"]:
        raise ValueError("Changed model roster")
    steps = {}
    for name, role in choices.items():
        policy = result["strategies"][name]
        steps[name] = {
            "action": policy["action"],
            "changed_equations": policy["changed"],
            "decision": policy["decision"],
            "changed_contrasts": policy["contrast_changes"],
            "additional_starts": policy["charged"],
            **{
                k: compact(dossier, v, mapping[name][k], panel) for k, v in role.items()
            },
        }
    return {
        "packet": result["packet"],
        "training": result[ids.DIGEST],
        "interpretation": dossier[ids.DIGEST],
        "measurement": panel[ids.DIGEST] if panel else None,
        "initial_starts": result["charged"],
        "primary": result["primary"],
        "status": result["status"],
        "coverage_complete": result["covered"],
        "open_clauses": result["residuals"],
        "aliases": dossier["aliases"],
        "time_divisor": dossier["time_divisor"],
        "physical_identity": "unestablished",
        "strategies": steps,
    }


def command(args) -> dict:
    """Read a saved decision without reopening validation curves or fitting again."""
    _, r = forecast.model(args.packet, args.root, args.pin)
    doc = ids.read(args.root / "interpretation.json", args.interpretation)
    panel = (
        ids.read(Path(args.audit[0]) / "sensors.json", args.audit[1])
        if args.audit
        else None
    )
    return review(r, doc, panel)
