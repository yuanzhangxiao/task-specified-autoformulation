"""Run the immutable, paired public prompt batch against one local model."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

MODELS = {
    "oss": ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee"),
    "qwen": ("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"),
}
SEEDS = range(100, 105)
MODES = ("guided", "plain")
BUDGET = 4096


def digest(data: object) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def requests(plan: dict):
    """Pair the two decoding conditions on the same messages and seed."""
    model, revision = MODELS[plan["model"]]
    if plan["revision"] != revision or not 1 <= len(plan["packets"]) <= 8:
        raise ValueError("Unknown model revision or out-of-budget request")
    for seed in SEEDS:
        for key, info in sorted(plan["packets"].items()):
            if not re.fullmatch(r"[0-9a-f]{64}", key):
                raise ValueError("Invalid public document label")
            for mode in MODES:
                body = {
                    "model": model,
                    "messages": info["messages"],
                    "n": 1,
                    "seed": seed,
                    "max_tokens": BUDGET,
                    "temperature": 0.7,
                    "reasoning_effort": "low",
                }
                if mode == "guided":
                    body["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "state_list",
                            "strict": True,
                            "schema": info["schema"],
                        },
                    }
                yield f"{key}-{seed}-{mode}", body


def post(endpoint: str, body: dict) -> dict:
    req = Request(
        endpoint + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=300) as response:
        return json.load(response)


def append(stream, key: str, record: dict) -> None:
    """Durably reserve each request before posting it on the allocation."""
    stream.write(
        json.dumps(
            [key, record, digest([key, record])], allow_nan=False, sort_keys=True
        )
        + "\n"
    )
    stream.flush()
    os.fsync(stream.fileno())


def receipts(path: Path, plan: dict) -> dict:
    """A single journal keeps the inode count independent of the call count."""
    if path.is_symlink() or path.stat().st_size > 24_000_000:
        raise ValueError("Unexpected journal")
    before = {key: identity(plan, body) for key, body in requests(plan)}
    saved = {}
    with path.open() as stream:
        for line in stream:
            key, rec, seal = json.loads(line)
            if key not in before or seal != digest([key, rec]):
                raise ValueError("Damaged response")
            if any(rec.get(k) != v for k, v in before[key].items()):
                raise ValueError("Request identity changed")
            first = key not in saved
            if first != (rec["status"] == "reserved") or (
                not first and saved[key]["status"] != "reserved"
            ):
                raise ValueError("Duplicate or unreserved call")
            saved[key] = rec
    return saved


def identity(plan: dict, body: dict) -> dict:
    return {
        "manifest": digest(plan),
        "request": digest(body),
        "revision": plan["revision"],
    }


def run(root: Path, endpoint: str, send=post) -> None:
    if not re.fullmatch(r"http://127\.0\.0\.1:\d{1,5}", endpoint):
        raise ValueError("Use the job's local endpoint")
    plan = json.loads((root / "plan.json").read_text())
    if plan["worker"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("Worker identity changed")
    log = root / "calls.jsonl"
    with log.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        existing = receipts(log, plan)
        for label, body in requests(plan):
            base = identity(plan, body)
            if label in existing:
                continue
            append(lock, label, base | {"status": "reserved"})
            start = time.monotonic()
            try:
                result = send(endpoint, body)
                (choice,) = result["choices"]
                if result["model"] != body["model"]:
                    raise ValueError("Wrong model")
                # Keep only the final public answer, never private reasoning text.
                rec = {
                    "status": "responded",
                    "finish": choice["finish_reason"],
                    "content": choice["message"].get("content"),
                    "usage": result["usage"],
                }
            except HTTPError as ex:
                rec = {"status": "http_error", "code": ex.code}
            except (KeyError, ValueError, TypeError, OSError) as ex:
                rec = {"status": "provider_error", "class": type(ex).__name__}
            out = base | rec | {"seconds": time.monotonic() - start}
            append(lock, label, out)
            print(label[:8], label[65:], rec["status"], rec.get("finish"), flush=True)
            if rec["status"] != "responded":
                raise RuntimeError(
                    "Incomplete provider request, inspect server before continuing"
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("endpoint")
    a = p.parse_args()
    run(a.root, a.endpoint)
