"""Rank forecast disagreements before any omitted losses are known."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import fsum, isclose
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release

from . import batch, score


def compare(item: dict, scales: dict) -> dict:
    """Return the squared gap in event NMSE units and the two-model lower bound."""
    method = item["method"]
    ref = item["attempts"]["response_reference"]
    pair = {"source": method, "gap": None}
    if method in {"response_reference", "persistence"}:
        return pair | {"status": "no_graph"}
    if ref["status"] != "forecast":
        return pair | {"status": "no_reference"}
    trial = item["attempts"][method]
    if trial["status"] != "forecast":
        raise ValueError("Issued method failed")
    gap = score.error({"targets": ref["predicted"]}, trial, scales)["nmse"]
    if gap is None:
        return pair | {"status": "undefined_scale_or_error"}
    return pair | {"status": "comparable", "gap": gap, "floor": gap / 4}


def weights(gaps: list[float]) -> list[float]:
    """Inspect the top tenth in expectation, with equal priority for tied gaps."""
    mass = len(gaps)  # in tenths of one review
    weight = {}
    for gap, count in sorted(Counter(gaps).items(), reverse=True):
        take = min(10 * count, mass)
        weight[gap] = take / (10 * count)
        mass -= take
    return [weight[x] for x in gaps]


def prioritize(records: list[dict]) -> None:
    """Allocate the same review fraction overall and within each task variant."""
    groups = defaultdict(list)
    for r in records:
        if r["gap"] is not None:
            groups[r["packet"]].append(r)
            groups[None].append(r)
    for group, rows in groups.items():
        shares = weights([r["gap"] for r in rows])
        for r, w in zip(rows, shares, strict=True):
            r["pooled" if group is None else "within"] = w


def lock(out: Path, root: Path, base: Path, numerical: Path, paths: list[Path]) -> dict:
    """Use only training-complement scales and the sealed output pairs."""
    with _lock(out):
        panel = batch.verify(root, base, numerical, paths)
        pin = locks.pin(
            out,
            {"forecasts": panel["artifact_sha256"]},
            {
                k.name: content_hash(k.read_text())
                for k in (Path(__file__), Path(score.__file__))
            },
        )
        pairs = []
        for key in sorted(panel["records"]):
            packet, fold = key.split("/")
            ids = sealed_read(root / key / "receipt.json")["events"]
            if not ids:
                continue
            _, rows = release.packet(base / key / "public")
            if set(ids) & {r["trajectory_id"] for r in rows}:
                raise ValueError("Leaked target into inspection scale")
            scale = score._scales(rows)
            pred = sealed_read(root / key / "predictions.json")["value"]
            for eid, item in zip(ids, pred["forecasts"], strict=True):
                pairs.append(
                    {
                        "packet": packet,
                        "fold": fold,
                        "event": eid,
                        **compare(item, scale),
                    }
                )
        if len(pairs) != panel["requested"]:
            raise ValueError("Missing records")
        prioritize(pairs)
        return sealed_write(out / "ranking.json", {"plan": pin, "records": pairs})


def _loss(a: dict, b: dict, scale: dict) -> float:
    return fmean(
        fmean(
            ((float(v) - float(u)) / scale[y]) ** 2
            for v, u in zip(a[y][1:], b[y][1:], strict=True)
        )
        for y in scale
    )


def evaluate(r: dict, item: dict, target: dict, scale: dict, old: dict) -> dict:
    """Compute the actual midpoint error separately and check the exact identity."""
    if r["source"] != old["source"] or r["source"] != item["method"]:
        raise ValueError("Changed prediction source")
    g, ref = (
        item["attempts"][k]["predicted"] for k in (r["source"], "response_reference")
    )
    centre = {y: [x / 2 + z / 2 for x, z in zip(g[y], ref[y], strict=True)] for y in g}
    a, b, m = (_loss(target, x, scale) for x in (g, ref, centre))
    checks = (
        (a, old["nmse"]["primary"]),
        (b, old["nmse"]["reference"]),
        (r["gap"], _loss(g, ref, scale)),
        (r["floor"] + m, a / 2 + b / 2),
    )
    if not all(isclose(x, y, rel_tol=1e-10, abs_tol=1e-13) for x, y in checks):
        raise ValueError("Failed forecast distance or midpoint identity")
    return r | {"graph": a, "reference": b, "midpoint": m}


def describe(rows: list[dict]) -> dict:
    """Assess the locked inspection priorities. No choice is made from these scores."""
    if not rows:
        return {"comparable": 0}

    def share(group: str, *, counts: bool) -> float | None:
        values = [float(x["graph"] > 0.10) if counts else x["graph"] for x in rows]
        total = fsum(values)
        return (
            fsum(r[group] * v for r, v in zip(rows, values, strict=True)) / total
            if total
            else None
        )

    return {
        "comparable": len(rows),
        "graphs_above_threshold": sum(r["graph"] > 0.1 for r in rows),
        "at_least_one_above_threshold": sum(
            max(r["graph"], r["reference"]) > 0.1 for r in rows
        ),
        "certified_by_gap": sum(r["floor"] > 0.1 for r in rows),
        "graph_also_above_in_certified": sum(
            r["graph"] > 0.1 and r["floor"] > 0.1 for r in rows
        ),
        "means": {
            k: fmean(r[k] for r in rows)
            for k in ("graph", "reference", "midpoint", "floor")
        },
        "review": {
            k: {
                "budget": fsum(r[k] for r in rows),
                "loss_share": share(k, counts=False),
                "large_error_share": share(k, counts=True),
            }
            for k in ("pooled", "within")
        },
    }


def audit(out: Path, root: Path, results: Path, paths: list[Path]) -> dict:
    """Restrict outcome access to this separate second phase."""
    with _lock(out):
        plan = sealed_read(out / "plan.json")
        ranking = sealed_read(out / "ranking.json")
        ledger = sealed_read(results / "ledger.json")
        report = sealed_read(results / "plan.json")
        if (
            plan["artifact_sha256"] != ranking["plan"]
            or report["artifact_sha256"] != ledger["plan"]
            or plan["config"]["forecasts"] != report["config"]["forecasts"]
        ):
            raise ValueError("Different predictions or score report")
        rows = {(r["packet"], r["event"]): r for r in ledger["events"]}
        index = {(x["packet"], x["event"]): x for x in ranking["records"]}
        if (
            rows.keys() != index.keys()
            or len(rows) != len(ranking["records"])
            or len(rows) != len(ledger["events"])
        ):
            raise ValueError("Unmatched inspection roster")
        checks = []
        for p in sorted(paths):
            _, data = release.packet(p)
            truth = {r["trajectory_id"]: r["targets"] for r in data}
            for h in sorted(
                {x["fold"] for x in index.values() if x["packet"] == p.name}
            ):
                folder = root / p.name / h
                events = sealed_read(folder / "receipt.json")["events"]
                items = sealed_read(folder / "predictions.json")["value"]["forecasts"]
                scales = sealed_read(results / p.name / (h + ".json"))["value"][
                    "scales"
                ]
                for name, item in zip(events, items, strict=True):
                    k = p.name, name
                    if index[k]["gap"] is not None:
                        checks.append(
                            evaluate(index[k], item, truth[name], scales, rows[k])
                        )
        if len(checks) != sum(x["gap"] is not None for x in index.values()):
            raise ValueError("Missing inspection outcomes")
        return sealed_write(
            out / "audit.json",
            {
                "ranking": ranking["artifact_sha256"],
                "scores": ledger["artifact_sha256"],
                "status": dict(Counter(x["status"] for x in index.values())),
                "summary": describe(checks),
                "checks": checks,
            },
        )


if __name__ == "__main__":
    parser = batch.arguments()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    if args.results and not (args.out / "ranking.json").is_file():
        raise ValueError("Lock rankings before scoring")
    ranking = lock(args.out, args.root, args.base, args.numerical, args.public)
    print(ranking["artifact_sha256"], len(ranking["records"]))
    if args.results:
        print(audit(args.out, args.root, args.results, args.public)["summary"])
