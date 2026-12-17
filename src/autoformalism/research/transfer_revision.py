"""Training-only comparison of local revisions to an isolated delayed pathway."""

from __future__ import annotations

import math

import numpy as np

from autoformalism.research import (
    candidate_fitting,
    common_construction,
    fit_protection,
    indirect_search,
    transfer_shapes,
)
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research import (
    transfer_design as design,
)
from autoformalism.research.feature_refit import _square
from autoformalism.research.input_contrast_revision import POLICY
from autoformalism.staged_topology import content_hash

PROTOCOL = "delayed-transfer-review-1"


class TransferSearch(indirect_search.RouteSearch):
    """Target every paired extremum subject to waveform and event limits."""

    contrast_reserve = 1e-6

    def configure(self, path: dict, option: dict, p: dict) -> None:
        """Use the same search box on every shared coordinate."""
        rate = path["rate_parameter"]
        for i, name in enumerate(self.names):
            base = self.origin[self.active[i]]
            if name in {rate, option.get("cascade_rate_parameter")}:
                low, high = p[rate] - math.log(4), p[rate] + math.log(4)
            elif name == option.get("shape_parameter"):
                low, high = -10.0, 6.0
            elif name == path["gain"]:
                low, high = sorted((0.1 * base, 4 * base))
            else:
                continue
            self.lo[i], self.hi[i] = (
                (low - base) / self.units[i],
                (high - base) / self.units[i],
            )
        # Only targeted amplitudes are soft, and only during optimization.
        # Unchanged channels are checked by comparing all samples on replay.
        targets = [p[:4] for p in self.pairs]
        self.contrasts = tuple(
            w
            for w in self.contrasts
            if self.e.names[w[0]] == path["downstream"] and w not in targets
        )

    def residual(self, errors: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                (errors[ch, on.start + peak] - errors[ch, off.start + peak]) / amp
                for ch, on, off, peak, _, amp in self.pairs
            ]
        )

    def additional_guards(self, errors: np.ndarray) -> tuple[np.ndarray, ...]:
        slacks = []
        for ch, on, off, _, rms, _ in self.pairs:
            v = (
                -_square(errors[ch, on] - errors[ch, off])
                / (rms * POLICY["max_relative_rmse"]) ** 2
            )
            v[0] += 1 - self.contrast_reserve
            slacks.append(v)
        return tuple(slacks)


def _options(e, path, p):
    """Include a matched search with no equation change."""
    rate = path["rate_parameter"]
    yield {
        "family": "unchanged",
        "spec": e.spec | {"formula": e.formula | {"parameters": p}},
        "new_parameters": [],
        "starts": [p | {rate: p[rate] + x * math.log(2)} for x in (1, -1)],
    }
    yield from transfer_shapes.propose(
        e.contract,
        e.spec,
        upstream=path["upstream"],
        memory=path["memory"],
        input_scale=path["input_scale"],
        parameters=p,
    )


def _cut(e, path, p, pairs, option):
    """A zero transfer gain must remove the predicted matched response."""
    dst = path["downstream"]
    names = [dst] + ([path["readout"]] if path["readout"] else [])
    ids = {r.trajectory_id: i for i, r in enumerate(e.rows)}
    steps = []
    for n in solver.replay_grid(e.substeps):
        model = solver._Rollout(e.graph, e.formula, names, n)
        records = [model.record(row) for row in e.rows]

        values = model.run(records, [p[k] for k in model.parameters])
        cut = p | {path["gain"]: 0.0}
        blocked = model.run(records, [cut[k] for k in model.parameters])

        def effect(data, pair):
            a, b = [data[ids[pair[k]]][0][0] for k in ("on", "off")]
            return float(np.max(abs(a - b)))

        minimum = min(effect(values, pair) for pair in pairs)
        residual = max(effect(blocked, pair) for pair in pairs)
        valid = (
            minimum > POLICY["signal_floor_sd"] * e.scales[dst]
            and residual <= 1e-9 * e.scales[dst]
        )
        # Apply any declared removal domain to both memories and the readout.
        removal = e.contract.get("removal")
        low = None
        if removal and path["readout"] == removal["name"]:
            states = [path["memory"], *option.get("cascade_memories", [])]
            low = min(
                min(
                    float(y[1].min()),
                    *(float(x[model.states.index(s)].min()) for s in states),
                )
                for y, x in values
            )
            valid = valid and low >= -1e-10
        steps.append(
            {
                "steps": n,
                "minimum_effect": minimum,
                "maximum_after_cut": residual,
                "minimum_removal_component": low,
                "passed": bool(valid),
            }
        )
    return {"checks": steps, "passed": all(s["passed"] for s in steps)}


def _responses(report, pairs):
    requested = {(design.key(p), p["target"]) for p in pairs}
    result = []
    for p in report["contrasts"]["pairs"]:
        if (design.key(p), p["target"]) in requested:
            result.append(
                p
                | {
                    "waveform": p["rmse"] / p["rms"],
                    "peak": abs(p["predicted"] / p["observed"] - 1),
                }
            )
    if len(result) != len(pairs):
        raise ValueError("Mismatched transfer replay")
    return result


def _evaluate(e, path, option, pairs, anchors, parent, curves, shot):
    row = {"search": shot, "status": "unresolved"}
    p = shot["parameters"]
    if not p:
        return row
    point = {"parameters": p}
    value = e.replay(point)
    if value is None:
        return row | {"reasons": point["replay_reasons"]}
    fit, data = value
    report = candidate_fitting._describe(e, fit, data)
    # Protect the prior history, including adequate contrasts, all measured
    # reversals and the original matched response sign.
    lost = [fit_protection.violations(a, report) for a in anchors]
    regressed = fit_protection.lost_responses(parent, report)
    fixed = all(
        old["predicted"][k] == new["predicted"][k]
        for old, new in zip(curves, data["curves"], strict=True)
        for k in e.names
        if k != path["downstream"]
    )
    responses = _responses(report, pairs)
    check = _cut(e, path, p, pairs, option)
    passed = (
        fixed
        and check["passed"]
        and not any(lost)
        and not regressed
        and not report["reasons"]
        and all(x["adequate"] for x in responses)
    )
    return row | {
        "fit": fit,
        "nmse": report["nmse"],
        "per_target": report["per_target"],
        "events": report["events"],
        "reasons": report["reasons"],
        "lost": lost,
        "response_regressions": regressed,
        "grid_gap": report["grid_gap"],
        "other_channels_unchanged": fixed,
        "cut": check,
        "responses": responses,
        "curves_sha256": content_hash(data["curves"]),
        "status": "review_child" if passed else "declined",
    }


def _search_references(anchors: list[dict]) -> list[dict]:
    """RouteSearch reads signs from its last report. Combine obligations there."""
    final = anchors[-1]
    merged = []
    for group in zip(*(a["contrasts"]["pairs"] for a in anchors), strict=True):
        if len({(design.key(p), p["target"]) for p in group}) != 1:
            raise ValueError("Inconsistent protected transfer pairs")
        flags = {
            k: any(p[k] for p in group) for k in ("sign_ok", "adequate", "mandatory")
        }
        merged.append(group[-1] | flags)
    search = final | {"contrasts": final["contrasts"] | {"pairs": merged}}
    return [*anchors[:-1], search]


def _fit(e, path, option, pairs, anchors, parent, curves, *, pooled=False):
    spec = option["spec"]
    child = {"family": option["family"], "spec": spec, "trials": []}
    pre = common_construction.preflight(e.contract, spec, e.train)
    support = candidate_fitting.analyze_support(e.contract, spec, e.train)
    if pre["reasons"] or support["missing"] or support["missing_inputs"]:
        return child | {"reason": "ineligible equations", "preflight": pre["reasons"]}
    active = [
        path["gain"],
        path["rate_parameter"],
        *path["nuisance"],
        *option["new_parameters"],
    ]
    if set(active) & set(support["fixed"]):
        return child | {"reason": "frozen coordinate"}
    child["active"] = active
    engine = candidate_fitting._Engine(e.contract, spec, e.train, support, 100)
    engine.set_resolution(e.substeps)
    refs = _search_references(anchors) if pooled else anchors
    search = TransferSearch(engine, active, refs, pairs)
    search.configure(path, option, parent["fit"]["parameters"])
    for start in option["starts"]:
        shot = search.run(start) | {"starting_parameters": start}
        try:
            row = _evaluate(engine, path, option, pairs, anchors, parent, curves, shot)
        except (ArithmeticError, RuntimeError, np.linalg.LinAlgError) as error:
            row = {"status": "unresolved", "search": shot, "reason": str(error)[:160]}
        child["trials"].append(row)
    return child


def _extend(entry: dict) -> bool:
    """Try one narrower delay only after reproducible evidence for a cascade."""
    children = {c["family"]: c["trials"] for c in entry["children"]}
    if any(
        t["status"] == "review_child" for trials in children.values() for t in trials
    ):
        return False
    series = children.get("cascade", [])
    control = children.get("unchanged", [])
    if (
        len(series) != 2
        or len(control) != 2
        or any("responses" not in t for t in control)
    ):
        return False
    path = entry["path"]
    cascade = next(c for c in entry["children"] if c["family"] == "cascade")
    extra = cascade["active"][-1]
    for t in series:
        if (
            not t["search"]["terminal_matches"]
            or not t.get("other_channels_unchanged")
            or t["reasons"]
            or t["response_regressions"]
            or not t["cut"]["passed"]
        ):
            return False
        p = t["fit"]["parameters"]
        if abs(p[extra] - p[path["rate_parameter"]]) > math.log(1.05):
            return False
        allowed = {
            "/".join(r[k] for k in ("driver", "target", "on", "off"))
            for r in t["responses"]
        }
        if any(set(lost) - allowed for lost in t["lost"]):
            return False
        for i, r in enumerate(t["responses"]):
            if (
                not r["sign_ok"]
                or r["waveform"] > POLICY["max_relative_rmse"]
                or r["peak"] >= min(c["responses"][i]["peak"] for c in control)
            ):
                return False
    return all(
        abs(a["predicted"] - b["predicted"]) <= 1e-4 * abs(a["observed"])
        for a, b in zip(series[0]["responses"], series[1]["responses"], strict=True)
    )


def run(
    contract: dict,
    spec: dict,
    train: list,
    parameters: dict,
    anchors: list[dict],
    *,
    only_path: dict | None = None,
) -> dict:
    """Test every eligible transfer against already replayed training safeguards."""
    solver._rows(train, "train")
    if not anchors or set(parameters) != set(spec["formula"]["parameters"]):
        raise ValueError("Expected protected references and a complete fit")
    result = {
        "protocol": PROTOCOL,
        "training_only": True,
        "promoted": False,
        "inputs_sha256": content_hash([contract, spec, train, parameters, anchors]),
        "status": "unsupported",
        "paths": [],
    }
    support = candidate_fitting.analyze_support(contract, spec, train)
    paths = design.inventory(contract, spec, set(parameters) - set(support["fixed"]))
    if only_path is not None:
        if only_path not in paths:
            raise ValueError("Unknown transfer path")
        paths = [only_path]
        result["inputs_sha256"] = content_hash([result["inputs_sha256"], only_path])
    if not paths:
        return result
    e = candidate_fitting._Engine(contract, spec, train, support, 100)
    e.set_resolution(anchors[-1]["fit"]["rk4_substeps"])
    if any(parameters[k] != v for k, v in support["fixed"].items()):
        raise ValueError("Changed fixed transfer parameter")
    replay = e.replay({"parameters": parameters})
    if replay is None:
        return result | {"status": "unresolved", "reason": "failed parent replay"}
    parent = candidate_fitting._describe(e, *replay)

    def layout(report):
        return [(r["trajectory_id"], r["target"]) for r in report["landmarks"]]

    for anchor in anchors:
        if parent["contrasts"]["scope"] != anchor["contrasts"]["scope"] or layout(
            parent
        ) != layout(anchor):
            raise ValueError("Different training fold in transfer reference")
    if parent["reasons"]:
        return result | {"status": "unresolved", "reasons": parent["reasons"]}
    result.update(
        status="screened",
        fit=parent["fit"],
        nmse=parent["nmse"],
        curves_sha256=content_hash(replay[1]["curves"]),
    )
    for path in paths:
        pairs = design.contrasts(path, parent)
        entry = {"path": path, "responses": _responses(parent, pairs), "children": []}
        result["paths"].append(entry)
        if not pairs:
            entry["reason"] = "no_isolated_amplitude_mismatch"
            continue
        check = entry["analysis"] = design.assess(e, path, parameters, anchors, pairs)
        if not check["excluded"]:
            entry["reason"] = "change_of_equation_not_established"
            continue

        def compare(option, entry=entry, path=path, pairs=pairs):
            child = _fit(
                e,
                path,
                option,
                pairs,
                anchors,
                parent,
                replay[1]["curves"],
                pooled=only_path is not None,
            )
            entry["children"].append(child)
            if any(t["status"] == "review_child" for t in child["trials"]):
                result["status"] = "review_child"

        for option in _options(e, path, parameters):
            compare(option)
        if _extend(entry):
            entry["extension"] = (
                "two_lags_agree_and_improve_every_pair_at_similar_rates"
            )
            extra = transfer_shapes.propose_three(
                contract,
                spec,
                upstream=path["upstream"],
                memory=path["memory"],
                input_scale=path["input_scale"],
                parameters=parameters,
            )
            if extra:
                compare(extra)
    return result


def summary(review: dict) -> dict:
    """Separate feasible witnesses, numerical stops and evidence for revision."""
    if (
        review["protocol"] != PROTOCOL
        or review["promoted"] is not False
        or review["training_only"] is not True
    ):
        raise ValueError("Invalid transfer review")
    result = {
        k: review[k]
        for k in (
            "status",
            "promoted",
            "training_only",
            "protocol",
            "reason",
            "reasons",
            "nmse",
        )
        if k in review
    }
    result.update(result_sha256=content_hash(review), paths=[])
    for entry in review["paths"]:
        check = entry.get("analysis", {})
        arms = {}
        for child in entry["children"]:
            trials = child["trials"]
            arms[child["family"]] = {
                "reason": child.get("reason"),
                "passing_starts": sum(t["status"] == "review_child" for t in trials),
                "terminal_matches": sum(
                    t["search"]["terminal_matches"] for t in trials
                ),
                "attempts": [
                    {
                        "status": t["status"],
                        "nmse": t.get("nmse"),
                        "stop": t["search"]["stop"],
                        "calls": t["search"]["calls"],
                        "peak": [r["peak"] for r in t.get("responses", [])],
                        "waveform": [r["waveform"] for r in t.get("responses", [])],
                    }
                    for t in trials
                ],
            }
        passing = [n for n, v in arms.items() if v["passing_starts"]]
        if "unchanged" in passing:
            action = "review_refit_without_edit"
        elif passing:
            action = "review_revised_equations"
        elif check.get("excluded"):
            action = "no_passing_witness"
        else:
            action = "no_transfer_revision"
        result["paths"].append(
            {
                "path": entry["path"],
                "action": action,
                "analysis": {k: v for k, v in check.items() if k != "grids"},
                "responses": entry["responses"],
                "families": arms,
                "passing": passing,
                "reason": entry.get("reason"),
                "extension": entry.get("extension"),
            }
        )
    return result
