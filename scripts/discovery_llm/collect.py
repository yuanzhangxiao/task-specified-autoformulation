"""Run a pinned set of requests on Jetstream2. No solver or dataset dependency."""

from __future__ import annotations

import argparse
import fcntl
import http.client
import json
import re
import time
from collections.abc import Callable
from pathlib import Path

from . import protocol as p

HOST = "llm.jetstream-cloud.org"
ATTEMPTS = 5
COUNTS = ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens")


def post(body: dict) -> tuple[int, int, dict]:
    """Use a fixed TLS origin, no credentials, no redirects and no free-form URL."""
    model = body["model"]
    if not re.fullmatch(r"[a-z0-9-]+", model) or (
        p.MODELS[model]["base_url"] != f"https://{HOST}/{model}/v1"
        or p.SPEC["api"] != "chat/completions"
    ):
        raise ValueError("Invalid inference endpoint")
    conn = http.client.HTTPSConnection(HOST, timeout=300)
    try:
        conn.request(
            "POST",
            f"/{model}/v1/chat/completions",
            p.encode(body),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        wait = response.getheader("Retry-After", "0")
        if response.status != 200:
            return response.status, int(wait) if wait.isdecimal() else 0, {}
        if response.getheader("X-Litellm-Cache-Key") is not None:
            raise ValueError("Gateway replayed a cached draw")
        return 200, 0, p.decode(response.read(p.MAX_BYTES + 1))
    finally:
        conn.close()


def compact(data: dict) -> dict:
    """Whitelist the public answer and accounting. Never persist private reasoning."""
    (choice,) = data["choices"]
    message = choice["message"]
    usage = data.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    tokens = {k: usage.get(k) for k in COUNTS}
    tokens["reasoning_tokens"] = details.get(
        "reasoning_tokens", tokens["reasoning_tokens"]
    )
    return {
        "model": data["model"],
        "id": data.get("id"),
        "fingerprint": data.get("system_fingerprint"),
        "finish": choice["finish_reason"],
        "content": message.get("content"),
        "usage": tokens,
        "reasoning_reported": bool(
            message.get("reasoning_content")
            or message.get("reasoning")
            or tokens["reasoning_tokens"]
        ),
    }


def check_reply(reply: dict, profile: dict) -> None:
    """Reject mismatched producers and observable violations of the off setting."""
    if (
        reply.keys()
        != {
            "model",
            "id",
            "fingerprint",
            "finish",
            "content",
            "usage",
            "reasoning_reported",
        }
        or reply["model"] != profile["model"]
    ):
        raise ValueError("Unexpected provider response or model")
    for key, limit in (("id", 512), ("fingerprint", 512), ("content", 60_000)):
        value = reply[key]
        if value is not None and (not isinstance(value, str) or len(value) > limit):
            raise ValueError("Invalid response field")
    if not isinstance(reply["finish"], str) or not 1 <= len(reply["finish"]) <= 64:
        raise ValueError("Missing finish status")
    usage = reply["usage"]
    if usage.keys() != set(COUNTS) or any(
        v is not None and (type(v) is not int or v < 0) for v in usage.values()
    ):
        raise ValueError("Invalid usage")
    if type(reply["reasoning_reported"]) is not bool or (
        profile["thinking"] == "off"
        and (reply["reasoning_reported"] or usage["reasoning_tokens"])
    ):
        raise ValueError("Contradictory thinking setting")


def check_batch(plan: dict, replies: dict) -> None:
    """Check ordered provenance and bounded retry histories again at consumption."""
    p.validate(plan)
    if replies.keys() != {"plan", "draws"} or replies["plan"] != p.digest(plan):
        raise ValueError("Replies for another plan")
    seen = set()
    for job, draw in zip(plan["jobs"], replies["draws"], strict=True):
        if (
            draw.keys() != {"slot", "request", "attempts"}
            or type(draw["slot"]) is not int
            or draw["slot"] != job["slot"]
            or draw["request"] != p.digest(job["body"])
            or not 1 <= len(draw["attempts"]) <= ATTEMPTS
        ):
            raise ValueError("Changed or missing draw")
        for i, item in enumerate(draw["attempts"]):
            done = i + 1 == len(draw["attempts"])
            if (
                item.keys()
                != {"started_ns", "elapsed_ns", "status", "retry_after", "reply"}
                or any(
                    type(item[k]) is not int or item[k] < 0
                    for k in ("started_ns", "elapsed_ns", "status", "retry_after")
                )
                or item["status"] != (200 if done else 429)
                or (not done and item["reply"] is not None)
            ):
                raise ValueError("Invalid delivery history")
        reply = draw["attempts"][-1]["reply"]
        check_reply(reply, plan["profile"])
        if reply["id"] and reply["id"] in seen:
            raise ValueError("Repeated response ID")
        seen.add(reply["id"])


def _attempt(root: Path, key: dict, body: dict, send: Callable | None) -> dict:
    """Reserve before sending. A missing acknowledgement can never trigger a redraw."""
    prefix = root / f"{key['slot']}-{key['attempt']}"
    start_file = prefix.with_suffix(".start.json")
    end_file = prefix.with_suffix(".end.json")
    if start_file.exists() or end_file.exists():
        reserved = p.load(start_file)
        if not end_file.exists():
            raise RuntimeError("Delivery unknown. Inspect the reserved request")
        saved = p.load(end_file)
        if reserved != key | {"started_ns": saved["item"]["started_ns"]} or saved[
            "reservation"
        ] != p.digest(reserved):
            raise ValueError("Changed reservation")
        return saved["item"]
    if send is None:
        raise ValueError("No completed attempt")
    now = time.time_ns()
    pin = p.save(start_file, key | {"started_ns": now})
    clock = time.monotonic_ns()
    try:
        status, delay, data = send(body)
        reply = compact(data) if status == 200 else None
    except (
        http.client.HTTPException,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        RecursionError,
        OverflowError,
    ) as exc:
        # Status zero is a terminal, ambiguous transport/protocol error.
        status, delay, reply = 0, 0, {"error": type(exc).__name__}
    item = {
        "started_ns": now,
        "elapsed_ns": time.monotonic_ns() - clock,
        "status": status,
        "retry_after": delay,
        "reply": reply,
    }
    p.save(end_file, {"reservation": pin, "item": item})
    return item


def collect(
    plan_file: Path,
    pin: str,
    root: Path,
    *,
    send: Callable | None = None,
    sleep: Callable = time.sleep,
) -> dict:
    """One serial worker per plan. Only explicit HTTP 429 responses are retried."""
    plan = p.load(plan_file, pin)
    p.validate(plan)
    if root.is_symlink() or (
        root.exists() and any(x.is_symlink() for x in root.iterdir())
    ):
        raise ValueError("Use a dedicated directory without links")
    result = root / "responses.json"
    verify = send is None or result.exists()
    if verify and not result.is_file():
        raise ValueError("Missing completed responses")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        p.save(root / "identity.json", {"plan": pin}, verify=verify)
        draws = []
        ids = set()
        for job in plan["jobs"]:
            body = job["body"]
            key = {"slot": job["slot"], "request": p.digest(body)}
            attempts = []
            for i in range(ATTEMPTS):
                k = key | {"plan": pin, "attempt": i}
                item = _attempt(root, k, body, None if verify else send)
                attempts.append(item)
                if item["status"] == 200:
                    check_reply(item["reply"], plan["profile"])
                    identifier = item["reply"]["id"]
                    if identifier and identifier in ids:
                        raise ValueError("Repeated response ID")
                    ids.add(identifier)
                    break
                if item["status"] != 429 or i + 1 == ATTEMPTS:
                    raise RuntimeError(
                        f"Delivery stopped at HTTP status {item['status']}"
                    )
                if (
                    not verify
                    and not (root / f"{key['slot']}-{i + 1}.start.json").exists()
                ):
                    sleep(
                        max(item["retry_after"], 2 ** (i + 1))
                        + int(pin[:4], 16) / 65536
                    )
            draws.append(key | {"attempts": attempts})
        batch = {"plan": pin, "draws": draws}
        check_batch(plan, batch)
        tag = p.save(result, batch, verify=verify)
    return {"path": str(result), p.SEAL: tag, "draws": len(draws)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("plan", type=Path)
    parser.add_argument("pin")
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--live", action="store_true", help="Permit new hosted requests"
    )
    a = parser.parse_args()
    print(json.dumps(collect(a.plan, a.pin, a.dest, send=post if a.live else None)))


if __name__ == "__main__":
    main()
