"""Shared provider settings and immutable JSON envelopes. Standard library only."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parents[1] / "configs/discovery_language_models_v1.json"
SEAL = "artifact_sha256"
MAX_BYTES = 2_000_000


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(data: object) -> bytes:
    """Same canonical form as the frozen discovery request digest."""
    return json.dumps(data, sort_keys=True, allow_nan=False).encode()


def digest(data: object) -> str:
    return hashlib.sha256(encode(data)).hexdigest()


def decode(data: bytes) -> dict:
    def unique(pairs):
        if len(pairs) != len(dict(pairs)):
            raise ValueError("Duplicate key")
        return dict(pairs)

    if len(data) > MAX_BYTES:
        raise ValueError("Oversized JSON record")
    obj = json.loads(data.decode("utf-8"), object_pairs_hook=unique)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    encode(obj)  # Includes numeric overflow and nonstandard JSON constants.
    return obj


def read(path: Path) -> dict:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError(f"Expected a regular bounded file at {path}")
    return decode(path.read_bytes())


def load(path: Path, pin: str | None = None) -> dict:
    """Return the verified payload. External pins additionally bind file transfers."""
    obj = read(path)
    actual = obj.pop(SEAL, None)
    if actual != digest(obj) or (pin is not None and pin != actual):
        raise ValueError(f"Wrong digest at {path}")
    return obj


def save(path: Path, obj: dict, *, verify: bool = False) -> str:
    """Publish a complete file once. Concurrent writers cannot replace a winner."""
    if SEAL in obj or path.is_symlink():
        raise ValueError("Invalid destination or a duplicate seal")
    pin = digest(obj)
    if not verify and not path.exists():
        data = encode({**obj, SEAL: pin}) + b"\n"
        if len(data) > MAX_BYTES:
            raise ValueError("Oversized JSON record")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent) as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            with contextlib.suppress(FileExistsError):
                os.link(stream.name, path)
    load(path, pin)
    return pin


SETTINGS = read(CONFIG)
SETTINGS_SHA = sha(CONFIG)
MODELS = SETTINGS["models"]
SPEC = SETTINGS["discovery"]


def profile(model: str, repetition: int) -> dict:
    """Only registered hosted identities are available, never a caller-supplied URL."""
    if sha(CONFIG) != SETTINGS_SHA:
        raise ValueError("Changed model settings")
    if (
        model not in MODELS
        or type(repetition) is not int
        or repetition not in SPEC["repetitions"]
    ):
        raise ValueError("Unknown language model or repetition")
    return {
        "protocol": SETTINGS["protocol"],
        "settings_sha256": SETTINGS_SHA,
        "model": model,
        "provider": SETTINGS["provider"],
        "repetition": repetition,
        **MODELS[model],
    }


def transport_code() -> dict[str, str]:
    return {f: sha(HERE / f) for f in ("protocol.py", "collect.py")}


def slots(turn: int) -> list[int]:
    if type(turn) is not int or not 0 <= turn <= len(SPEC["revision_seeds"]):
        raise ValueError("Unexpected turn")
    return SPEC["slots"] if turn == 0 else [SPEC["revision_seeds"][turn - 1]]


def body(p: dict, slot: int, messages: list, schema: dict) -> dict:
    """Create exactly one draw. Keep graph slot and sampling seed separate."""
    return {
        "model": p["model"],
        "messages": messages,
        "seed": SPEC["seed_stride"] * p["repetition"] + slot,
        "n": SPEC["n"],
        "temperature": SPEC["temperature"],
        "max_tokens": SPEC["max_tokens"],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "proposal",
                "strict": SPEC["strict_json_schema"],
                "schema": schema,
            },
        },
        **SETTINGS["fresh_draw"],
        **p["extra_body"],
    }


def validate(plan: dict) -> None:
    """Never use a host, model, decoding option or invitation count from a reply."""
    if plan.keys() != {"profile", "turn", "public", "previous", "worker", "jobs"}:
        raise ValueError("Unexpected job plan")
    spec = plan["profile"]
    p = profile(spec["model"], spec["repetition"])
    if digest(p) != digest(spec) or plan["worker"] != transport_code():
        raise ValueError("Wrong model profile or worker")
    expected = slots(plan["turn"])
    if (
        (plan["previous"] is None) != (plan["turn"] == 0)
        or not isinstance(plan["jobs"], list)
        or len(plan["jobs"]) != len(expected)
    ):
        raise ValueError("Missing invitations or antecedent")
    for slot, job in zip(expected, plan["jobs"], strict=True):
        payload = job["body"]
        messages = payload["messages"]
        schema = payload["response_format"]["json_schema"]["schema"]
        if (
            [m["role"] for m in messages] != ["system", "user"]
            or any(
                m.keys() != {"role", "content"} or not isinstance(m["content"], str)
                for m in messages
            )
            or not isinstance(schema, dict)
            or digest(job)
            != digest({"slot": slot, "body": body(p, slot, messages, schema)})
        ):
            raise ValueError("Different invitation or generation settings")
