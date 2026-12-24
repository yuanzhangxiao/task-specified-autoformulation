"""Prepare the dependent job on a compute node using standard-library types only.

The main audit independently rebuilds every request with the full schema.
Only four enum values per state can flow from one job to the other.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

TRANSFER = ("driver", "mode", "sign", "doubling")


def unique(values):
    d = dict(values)
    if len(d) != len(values):
        raise ValueError("Duplicate JSON field")
    return d


def extract(rec, schema):
    """Recognize exactly the state-list schema used by this pinned release."""
    if rec.get("finish") != "stop":
        return []
    raw = rec.get("content")
    if not isinstance(raw, str) or len(raw) > 16000:
        return []
    try:
        obj = json.loads(raw, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return []
    if (
        not isinstance(obj, dict)
        or obj.keys() != {"states"}
        or not isinstance(obj["states"], list)
        or not 1 <= len(obj["states"]) <= 3
    ):
        return []
    types = schema["properties"]["states"]["items"]["properties"]
    found = set()
    keep = []
    for s in obj["states"]:
        if (
            not isinstance(s, dict)
            or s.keys() != types.keys()
            or not all(isinstance(t, str) for t in s.values())
            or not all(s[k] in types[k]["enum"] for k in TRANSFER)
        ):
            return []
        identity = s["driver"], s["mode"]
        if identity in found or any(
            not s[k].strip() or not s[k].isprintable() or len(s[k]) > limit
            for k, limit in (("name", 160), ("hypothesis", 480))
        ):
            continue
        keep.append({k: s[k] for k in TRANSFER})
        found.add(identity)
    return keep


def build(worker, provider, first, journal, book):
    """Fill only enumerated fields in the precommitted family request."""
    if worker.digest(first) != book["prior"]:
        raise ValueError("Unexpected state plan")
    old = worker.requests
    try:
        worker.requests = lambda p: provider.batch(worker, p)
        records = worker.receipts(journal, first)
    finally:
        worker.requests = old
    if len(records) != len(first["rows"]):
        raise ValueError("Unfinished predecessor")
    output = []
    for key, req in first["rows"]:
        rec = records[key]
        if rec["status"] != "responded":
            raise ValueError("Unavailable state receipt")
        rows = extract(rec, req["response_format"]["json_schema"]["schema"])
        if not rows:
            continue
        public = json.loads(req["messages"][1]["content"], object_pairs_hook=unique)
        public["nominations"] = {f"h{i}": s for i, s in enumerate(rows, 1)}
        msg = copy.deepcopy(book["templates"][str(len(rows))])
        msg["messages"][1]["content"] = json.dumps(public, allow_nan=False)
        output.append([worker.digest(msg), msg])
    p = first | {"rows": output}
    if output:
        list(provider.batch(worker, p))
    return p


if __name__ == "__main__":
    import provider
    import worker

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job", type=Path)
    root = cli.parse_args().job
    spec = json.loads((root / "bridge.json").read_bytes())
    source = root.parent.parent / "states" / spec["job"]
    registered = json.loads((source / "plan.json").read_bytes())
    follow = build(worker, provider, registered, source / "calls.jsonl", spec)
    dest = root / "plan.json"
    raw = json.dumps(follow, sort_keys=True, allow_nan=False).encode()
    if dest.is_symlink() or (dest.exists() and dest.read_bytes() not in (b"", raw)):
        raise ValueError("Conflicting second stage")
    if not dest.exists() or dest.stat().st_size == 0:
        dest.write_bytes(raw)
    print("Derived requests", len(follow["rows"]), worker.digest(follow))
    if not follow["rows"]:
        raise SystemExit(42)
