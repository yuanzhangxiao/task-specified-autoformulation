"""Two-phase issuance for the independent exchangeability controls only."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import bank, exchange, storage, transfer


def roster(folder, protocol, manifest):
    reg = storage.read(folder / "protocol.json", protocol)
    members = storage.read(folder / "manifest.json", manifest)
    if (
        reg["manifest"] != manifest
        or not reg["version"].startswith("orion-exchange-")
        or reg["count"] != len(members)
        or not isinstance(members, dict)
        or not members
    ):
        raise ValueError("Different exchange study")
    base = folder / "public"
    if (
        base.is_symlink()
        or not base.is_dir()
        or set(base.glob("*.json")) != {base / (i + ".json") for i in members}
    ):
        raise ValueError("Incomplete public exchange release")
    for key, digest in members.items():
        if (
            not re.fullmatch("[a-f0-9]{24}", key)
            or ids.sha(base / (key + ".json")) != digest
        ):
            raise ValueError("Packet change")
    return members


def evaluate(packet, cfg, commit):
    m, a, start, design = transfer.prep(packet, storage.settings())
    record = transfer.issue(m, a, start, design)
    test = exchange.OrderTest.prepare(m.bank, cfg)
    orders = test.groups.orders(cfg, storage.stream(cfg, "permutations", design))
    record.update(
        groups=locks.plain(test.groups.groups),
        table=storage.array_digest(orders),
        assignments=len(orders),
        group_order=test.groups.size,
    )
    if commit is None:
        return record
    if record != commit:
        raise ValueError("Changed A forecast or assignment design")
    raw = transfer.numeric(packet["b"]["y"])
    b = m.bank.design.response(raw, fitting=False)
    if raw[0, 0] != start:
        raise ValueError("Different preparation")
    return exchange.decide(
        m, test, a, b, orders, storage.stream(cfg, "diagonal", design)
    )


def _work(args):
    path, digest, cfg, commit, root, anchor = args

    def run():
        return evaluate(storage.read(path, digest), cfg, commit)

    return path.stem, locks.stage(root, path.stem, anchor, run)


def answers(rows: dict, cfg: dict):
    methods = {}
    for method in [cfg["primary"], *cfg["comparisons"]]:
        col = {}
        for key, v in rows.items():
            d = v[method]
            if type(d) is not int or d not in (0, 1, 2):
                raise ValueError("Unknown depth")
            col[key] = {
                "keep": list(bank.CLASSES[d:]),
                "prob": None,
                "reason": f"depth={d}, no distributional posterior",
            }
        methods[method] = col
    return {"methods": methods}


def run(
    stage: str,
    folder: Path,
    protocol: str,
    manifest: str,
    root: Path,
    workers: int,
    issued: str | None = None,
):
    if stage not in ("issue", "assess") or (stage == "issue") != (issued is None):
        raise ValueError("Require --issued exactly for assessment")
    cfg = exchange.settings()
    index = roster(folder, protocol, manifest)
    with _lock(root):
        plan = storage.bind(
            root,
            {"protocol": protocol, "manifest": manifest, "settings": cfg},
            "transfer",
            "exchange",
            "challenge",
        )
        previous = {}
        if issued:
            frozen = ids.read(root / "issued.json", issued)
            previous = frozen["rows"]
            if (
                frozen["plan"] != plan
                or set(previous) != set(index)
                or not all(previous.values())
            ):
                raise ValueError("Incomplete predictions")
        jobs = [
            (
                folder / "public" / (key + ".json"),
                index[key],
                cfg,
                previous.get(key),
                root / stage,
                issued or plan,
            )
            for key in sorted(index)
        ]
        rows = dict(storage.parallel(_work, jobs, workers))
        if rows.keys() != index.keys():
            raise ValueError("Incomplete evaluation")
        if not issued:
            tag = ids.write(root / "issued.json", {"plan": plan, "rows": rows})
            return {"issued": tag[ids.DIGEST], "count": len(rows)}
        raw = storage.export(root / "submission.json", answers(rows, cfg))
        tag = ids.write(
            root / "assessed.json",
            {
                "issued": issued,
                "submission": raw,
                "content": content_hash(rows),
                "rows": rows,
            },
        )
        return {"submission": raw, "assessed": tag[ids.DIGEST], "count": len(rows)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["issue", "assess"])
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--protocol", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--issued")
    p.add_argument("--workers", type=int, default=1)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
