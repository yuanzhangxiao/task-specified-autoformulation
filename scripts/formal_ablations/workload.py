"""Trace construction savings, solver effort and operation provenance separately."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as api
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json

from . import archives, design, evaluate, prefit, source

KEY = ids.DIGEST
COST = ("states", "edges", "terms", "operations")


def ledgers(training: dict) -> dict:
    """The extra pass stores only marginal effort. Report both marginal and total."""
    records = {}
    for arm, info in training["arms"].items():
        ledger = ids.read(evaluate.archive(arm) / "effort.json", info["effort"])
        if ledger["incremental_to"] != ("joint" if arm == "extra" else "parent"):
            raise ValueError("Inconsistent cost reference")
        records[arm] = ledger["tasks"]
    return records


def _add(items: list[dict], keys: tuple) -> dict:
    return {k: sum(x[k] for x in items) for k in keys}


def effort(ledgers: dict) -> tuple[dict, dict]:
    totals = {}
    rows = {}
    for arm, ledger in ledgers.items():
        cases = {}
        for name, task in ledger.items():
            pieces = [task]
            if arm == "extra":
                pieces.append(ledgers["frozen"][name])
            cases[name] = {
                **_add(pieces, archives.COUNT),
                **dict(zip(COST, task["cost"], strict=True)),
                "incremental_calls": task["calls"],
                "changed_vs_parent": int(task["changed_vs_parent"]),
                "changed_vs_primary": int(task["changed_vs_primary"]),
                "opportunities": int(task["eligible"]),
            }
        rows[arm] = cases
        totals[arm] = {
            **_add(list(cases.values()), tuple(next(iter(cases.values())))),
            "max_terms": max(r["terms"] for r in cases.values()),
            "max_states": max(r["states"] for r in cases.values()),
        }
    return totals, rows


def _origin(node, origins: dict) -> set[str]:
    """Check for exact nested specifications without inferring causal attribution."""
    found = set()
    if isinstance(node, dict):
        if "spec" in node:
            key = content_hash(node["spec"])
            if key in origins:
                found.add(origins[key])
        for k, value in node.items():
            if k not in {"spec", "contract", "evidence", "audit"} and isinstance(
                value, (list, dict)
            ):
                found.update(_origin(value, origins))
    if isinstance(node, list):
        for item in node:
            found.update(_origin(item, origins))
    return found


def _read_trials(folder: Path, plan: str, row: dict, menu: dict) -> dict:
    both = {key: {} for key in prefit.ORDERS}
    for spec, proof in row["proofs"].items():
        if content_hash(menu["specs"][spec]) != spec:
            raise ValueError("Changed original equation")
        for order in prefit.ORDERS:
            obj = sealed_read(folder / (order + "-" + spec + ".json"))
            if (
                obj["plan"] != content_hash([plan, folder.name, spec, order])
                or obj["value"]["proof"] != proof
            ):
                raise ValueError("Different pre-fit control")
            both[order][spec] = obj["value"]
    prefit.agree(both["early"], both["late"])
    if content_hash(both) != row["evidence"] or any(
        prefit._answer(v) != row[k] for k, v in both.items()
    ):
        raise ValueError("Changed early or late results")
    return both["early"]


def _reason(p: dict) -> str:
    if p["excluded"] != "graph":
        return "error_bound" if p["excluded"] else "eligible"
    graph = p["graph"]
    spec = bool(graph["forbidden"] or graph["public_missing"])
    evidence = bool(graph["training_missing"])
    if not spec and not evidence:
        raise ValueError("Unexplained graph exclusion")
    return "both" if spec and evidence else ("public" if spec else "training")


def savings(verified: str, manifest: dict) -> dict:
    """Tie each early exclusion to both orders and to the primary shortlist."""
    root = design.OUTPUT / "prefit"
    proof = ids.read(root / "verified.json", verified)
    table = {}
    for name, row in proof["tasks"].items():
        spec = manifest["tasks"][name]
        tag = spec["public"]
        start = spec["order"][0]
        record = {"engine": row["engine"], "parent_solver": start}
        if "reason" in row:
            table[name] = record | {"applicable": False, "reason": row["reason"]}
            continue
        folder = root / tag
        menu = sealed_read(folder / "menu.json")
        if (
            menu["plan"] != content_hash([proof["plan"], tag])
            or menu["value"]["roster"] != row["roster"]
        ):
            raise ValueError("Unmatched initial menu")
        checks = _read_trials(folder, proof["plan"], row, menu["value"])
        origins = {q["spec_sha256"]: q["origin"] for q in menu["value"]["shortlist"]}
        path = evaluate.archive("frozen") / tag / "base"
        base = ids.read(path / "recommendation.json", spec["original"])
        model = ids.read(path / "models" / (start + ".json"), base["models"][start])
        reasons = Counter(_reason(x) for x in row["proofs"].values())
        if list(origins) != row["shortlist"]:
            raise ValueError("Different shortlist or duplicate finalist")
        info = {
            "applicable": True,
            "shortlist": len(origins),
            "repairs_offered": row["edit_attempts"],
            "repairs_shortlisted": row["repaired"],
            "shortlist_origins": sorted(origins.values()),
            "exact_matches_in_parent": sorted(_origin(model["model"], origins)),
            "reasons": dict(reasons),
            "accepted": len(row["early"]["accepted"]),
            "best": row["early"]["best"],
            "ties": len(row["early"]["tied"]),
            "declined_after_fit": dict(
                Counter(
                    ", ".join(x["reason"])
                    for x in checks.values()
                    if x["fit"] and not x["accepted"]
                )
            ),
        }
        for order in prefit.ORDERS:
            stats = row[order]
            times = stats["timing"]
            info[order] = {
                "fits": stats["fits"],
                "calls": stats["calls"],
                "cpu": times["cpu"] + row["compilation"]["cpu"],
                "wall": times["wall"] + row["compilation"]["wall"],
                "verify_cpu": times.get("verify_cpu", 0),
                "fit_cpu": times.get("fit_cpu", 0),
                "screen_cpu": times["certificate_cpu"] + row["compilation"]["cpu"],
            }
        table[name] = record | info
    active = [r for r in table.values() if r["applicable"]]
    fields = ("fits", "calls", "cpu", "wall", "verify_cpu", "fit_cpu", "screen_cpu")
    return {
        "tasks": table,
        "applicable": len(active),
        **{k: _add([r[k] for r in active], fields) for k in prefit.ORDERS},
        "accepted": sum(r["accepted"] for r in active),
        "with_exclusions": sum(r["early"]["fits"] < r["late"]["fits"] for r in active),
        "reasons": dict(sum((Counter(r["reasons"]) for r in active), Counter())),
        "shortlist": sum(r["shortlist"] for r in active),
        "repairs_offered": sum(r["repairs_offered"] for r in active),
        "repairs_shortlisted": sum(r["repairs_shortlisted"] for r in active),
        "parents_containing_repair": sum(
            "graph_completion" in r["exact_matches_in_parent"] for r in active
        ),
    }


def _usage(root: Path, meta: dict) -> dict:
    physical = root / "dispatch/20b"
    charges = ids.read(root / "dispatch/receipts.json", meta["receipt"])
    _, status = api._collect(physical)
    if charges["physical"] != status:
        raise ValueError("Updated physical record")
    out = {}
    for key, item in status.items():
        receipt = read_json(physical / "generate-responses" / (key + ".json"))
        reason = None
        if receipt["status"] == "responded":
            answers = receipt["response"]["choices"]
            if len(answers) == 1:
                reason = answers[0].get("finish_reason")
                if reason not in ("length", "stop"):
                    reason = "other"
        usage = item.get("usage", {})
        out[key] = {
            "status": item["status"],
            "finish": reason,
            "tokens": usage.get("total_tokens"),
            "generated": usage.get("completion_tokens"),
            "prompt": usage.get("prompt_tokens"),
            "seconds": receipt.get("seconds"),
        }
    return out


def operations(verified: str, ledgers: dict, manifest: dict) -> dict:
    """Count availability at each logical location and generation costs just once."""
    folder = design.OUTPUT / "controls/menus"
    receipt = ids.read(folder / "verified.json", verified)
    prompt = design.OUTPUT / "prompts"
    meta = receipt["calls"]
    costs = _usage(prompt, meta)
    index = ids.read(prompt / "index.json", meta["index"])
    row_map = {}
    for label, r in index["tasks"].items():
        step = r["round"]
        name = r["name"]
        tag = manifest["tasks"][name]["public"]
        record = sealed_read(folder / tag / f"expand{step}-ranking.json")["value"]
        peer = record["physical"]
        if (
            record["label"] != label
            or costs[peer]["status"] != record["status"]
            or record["ask"] != r["ask"]
        ):
            raise ValueError("Different sites")
        cards = {}
        for key in ("bank", "20b", "combined"):
            terms = [c["term"] if c else None for c in record[key]]
            if key == "bank":
                decision = ids.read(
                    design.ROOT / "run/connected/runs" / tag / "decision.json",
                    ledgers["frozen"][name]["primary_decision"],
                )
                data = source.details(record, key, step, decision)
            else:
                arm = ("last_" if step else "first_") + key
                data = ledgers[arm][name]["details"]
            if data["menu"] != content_hash(record) or terms != [
                q["term"] for q in data["fits"]
            ]:
                raise ValueError("Unmatched supplier or solver")
            slots = {q["tag"]: q for q in data["fits"]}
            cards[key] = {"terms": terms, "fits": slots}
        row_map[label] = {
            "name": name,
            "round": step + 1,
            "physical": peer,
            "requested": r["ask"],
            "status": record["status"],
            "reason": costs[peer]["finish"],
            "diagnostics": record["diagnostics"],
            "novel": record["novel"],
            "active": record["active"],
            "choices": cards,
        }
    if set(costs) != {r["physical"] for r in row_map.values()}:
        raise ValueError("Unmatched physical charge")
    return {"sites": row_map, "physical": costs}
