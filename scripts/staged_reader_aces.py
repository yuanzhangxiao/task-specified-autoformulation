"""Run a paired public-only reading on ACES or replay its verified receipts locally.

This module doubles as the standalone worker. The uploaded job contains only
the public cases, the two Python sources and the pinned serving launcher.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from urllib.request import Request, urlopen

MODEL = "openai/gpt-oss-20b"
REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
PROTOCOL = "staged-public-20b-1"
GROUP = "/scratch/group/p.nairr260351.000/u.yx126462"
MAX_CALLS = 2800
ARMS = ("whole", "serial")
WORKER = "revision_round_provider.py"
READER = "staged_reader.py"
LAUNCHER = "launch.sh"
MANIFEST = "generate.json"
SOURCE = Path(__file__).resolve()
LOCAL_READER = SOURCE.parents[1] / "src/autoformalism/research" / READER
TEMPLATE = SOURCE.parent / "hpc/run_revision_round_20b.sh"


def _encode(value: object) -> bytes:
    """Hash exactly the bytes sent, preserving field order."""
    return json.dumps(value, allow_nan=False).encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _unique(pairs: list[tuple]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON property")
    return obj


def _parse(text: str | bytes) -> dict:
    value = json.loads(text, object_pairs_hook=_unique)
    if not isinstance(value, dict):
        raise ValueError("Expected JSON object")
    _encode(value)  # Reject nonfinite constants, including overflowing floats.
    return value


def _write(path: Path, data: bytes, *, replace: bool = False) -> None:
    """Publish atomically. Only a reserved receipt may be replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not replace and path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Changed sealed file: {path.name}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    Path(f.name).replace(path)


def _validate(tasks: dict) -> None:
    """Only public sentence text, channel names and optional location hints."""
    if not tasks or len({k.casefold() for k in tasks}) != len(tasks):
        raise ValueError("Empty batch or case-insensitive duplicate IDs")
    groups = {"external_inputs", "targets", "auxiliaries", "fixed_covariates"}
    for key, item in tasks.items():
        if not re.fullmatch("[A-Za-z0-9_-]{1,120}", key) or set(item) != {
            "data",
            "spans",
        }:
            raise ValueError("Expected coded public cases")
        data, spans = item["data"], item["spans"]
        if set(data) != {"channels", "lines"} or set(data["channels"]) != groups:
            raise ValueError("Unexpected public fields")
        lines = data["lines"]
        if not lines or any(
            not re.fullmatch("L[1-9][0-9]*", k) or not isinstance(v, str)
            for k, v in lines.items()
        ):
            raise ValueError("Expected numbered public statements")
        for values in data["channels"].values():
            if not isinstance(values, list) or any(
                not isinstance(v, str) or not v.strip() or len(v) > 120 for v in values
            ):
                raise ValueError("Only channel names may be uploaded")
        if spans is not None and (
            not isinstance(spans, dict)
            or any(
                not re.fullmatch("m[1-9][0-9]*", k)
                or not isinstance(v, list)
                or not v
                or not set(v) <= lines.keys()
                for k, v in spans.items()
            )
        ):
            raise ValueError("Invalid public highlights")


def prepare(root: Path) -> str:
    """Build and pin one immutable public bundle. Return its identity."""
    tasks = _parse((root / "public.json").read_bytes())
    _validate(tasks)
    script = TEMPLATE.read_text()
    for old, new in (
        ("--max-num-seqs 1 ", "--max-num-seqs 12 "),
        ("--time=00:40:00", "--time=00:45:00"),
    ):
        if script.count(old) != 1:
            raise ValueError("Changed launcher template")
        script = script.replace(old, new)
    files = {
        LAUNCHER: script.encode(),
        WORKER: SOURCE.read_bytes(),
        READER: LOCAL_READER.read_bytes(),
    }
    manifest = _encode(
        {
            "protocol": PROTOCOL,
            "revision": REVISION,
            "limit": MAX_CALLS,
            "files": {k: _sha(v) for k, v in files.items()},
            "tasks": tasks,
        }
    )
    for name, data in {**files, MANIFEST: manifest}.items():
        _write(root / "job" / name, data)
    return _sha(manifest)


def load_manifest(folder: Path, identity: str) -> dict:
    data = (folder / MANIFEST).read_bytes()
    plan = _parse(data)
    if (
        _sha(data) != identity
        or plan["protocol"] != PROTOCOL
        or plan["revision"] != REVISION
        or plan["limit"] != MAX_CALLS
        or set(plan["files"]) != {WORKER, READER, LAUNCHER}
        or any(
            _sha((folder / name).read_bytes()) != sha
            for name, sha in plan["files"].items()
        )
    ):
        raise ValueError("Staged study differs from manifest")
    _validate(plan["tasks"])
    return plan["tasks"]


def _request(packet: dict) -> dict:
    messages = packet["messages"]
    schema = packet["schema"]
    if (
        set(packet) != {"messages", "schema"}
        or schema.get("type") != "object"
        or not messages
        or messages[-1]["role"] != "user"
        or any(
            set(m) != {"role", "content"}
            or m["role"] not in ("user", "system")
            or not isinstance(m["content"], str)
            for m in messages
        )
    ):
        raise ValueError("Malformed request")
    return {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 3584,
        "seed": 100,
        "n": 1,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "proposal", "strict": True, "schema": schema},
        },
    }


def _post(endpoint: str, body: dict) -> dict:
    request = Request(
        endpoint + "/v1/chat/completions",
        data=_encode(body),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=240) as response:
        return _parse(response.read())


def _answer(reply: dict, schema: dict, validate) -> dict | None:
    """Validate cached and fresh completions identically, including truncation."""
    try:
        (choice,) = reply["choices"]
        if reply["model"] != MODEL or choice["finish_reason"] != "stop":
            return None
        result = _parse(choice["message"]["content"])
        validate(schema, result)
        return result
    except (ValueError, KeyError, TypeError, RecursionError, AttributeError):
        return None


class Ledger:
    """Reserve and authenticate each ordered call within an arm and document."""

    def __init__(self, folder: Path, identity: str, reader, send=None):
        self.folder = folder / "receipts"
        self.identity = identity
        self.reader = reader
        self.send = send
        self.lock = threading.Lock()
        self.count = len(list(self.folder.glob("*/*.json")))

    def call(self, arm: str, key: str, number: int, stage: str, body: dict) -> dict:
        path = self.folder / arm / f"{key}.{number:04}.json"
        request = {
            "study": self.identity,
            "arm": arm,
            "case": key,
            "index": number,
            "stage": stage,
            "request": body,
        }
        if path.exists():
            saved = _parse(path.read_bytes())
            checksum = saved.pop("sha256")
            if _sha(_encode(saved)) != checksum or _encode(request) != _encode(
                saved["input"]
            ):
                raise ValueError(f"Unexpected call receipt {path.name}")
            return saved
        if self.send is None:
            raise ValueError(f"Missing receipt {path.name}")
        with self.lock:
            if self.count >= MAX_CALLS:
                raise ValueError("Call budget exceeded")
            self.count += 1
        record = {"input": request, "status": "reserved"}
        _write(path, _encode(record | {"sha256": _sha(_encode(record))}))
        start = time.monotonic()
        try:
            result = self.send(body)
            record.update(status="responded", response=result)
        except (OSError, ValueError, RecursionError) as exc:
            record.update(status="provider_error", error=type(exc).__name__)
        record["seconds"] = time.monotonic() - start
        _write(path, _encode(record | {"sha256": _sha(_encode(record))}), replace=True)
        return record

    def document(self, arm: str, key: str, item: dict) -> tuple[dict, dict]:
        """Execute independent per-document bookkeeping in strict call order."""
        usage = dict.fromkeys(
            (
                "calls",
                "valid",
                "invalid",
                "tokens",
                "seconds",
                "provider_error",
                "reserved",
                "unknown_usage",
            ),
            0,
        )

        def ask(stage: str, packet: dict) -> dict | None:
            record = self.call(arm, key, usage["calls"], stage, _request(packet))
            usage["calls"] += 1
            if record["status"] != "responded":
                usage[record["status"]] += 1
            response = record.get("response", {})
            token_info = response.get("usage")
            tokens = (
                token_info.get("total_tokens") if isinstance(token_info, dict) else None
            )
            if type(tokens) is int and tokens >= 0:
                usage["tokens"] += tokens
            else:
                usage["unknown_usage"] += 1
            usage["seconds"] += record.get("seconds", 0)
            answer = _answer(response, packet["schema"], self.reader.validate)
            usage["valid" if answer is not None else "invalid"] += 1
            return answer

        parsed = self.reader.interpret(deepcopy(item), arm, ask)
        print(arm, key, usage["calls"], usage["invalid"], flush=True)
        return parsed, usage


def execute(folder: Path, identity: str, reader, send=None) -> tuple[dict, dict]:
    """Resume completed queries. A replay never contacts the model."""
    tasks = load_manifest(folder, identity)
    with (folder / ".worker.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = Ledger(folder, identity, reader, send)
        parsed, usage = ({a: {} for a in ARMS} for _ in range(2))
        with ThreadPoolExecutor(max_workers=12) as pool:
            jobs = {
                (a, k): pool.submit(ledger.document, a, k, item)
                for k, item in tasks.items()
                for a in ARMS
            }
            for (a, k), future in jobs.items():
                parsed[a][k], usage[a][k] = future.result()
        if ledger.count != sum(
            x["calls"] for group in usage.values() for x in group.values()
        ):
            raise ValueError("Unmatched receipts")
        seal = _encode(
            {
                "study": identity,
                "parsed": _sha(_encode(parsed)),
                "usage": _sha(_encode(usage)),
            }
        )
        path = ledger.folder / "complete.json"
        if send is None and not path.is_file():
            raise ValueError("No completion receipt")
        _write(path, seal)
    return parsed, usage


def replay(root: Path, identity: str) -> None:
    from autoformalism.research import staged_reader

    parsed, usage = execute(root / "job", identity, staged_reader)
    for arm, records in parsed.items():
        _write(root / arm / "parsed.json", _encode(records))
    _write(root / "usage.json", _encode(usage))


def remote(root: Path, identity: str, action: str) -> None:
    """Use an atomic remote intent and never resubmit an unacknowledged job."""
    dest = f"{GROUP}/af-staged-{identity[:24]}"
    name = f"af-s20-{identity[:8]}"
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "aces"]
    folder = root / "job"
    if action == "fetch":
        subprocess.run(
            [
                "rsync",
                "-rt",
                "-e",
                "ssh -o BatchMode=yes",
                f"aces:{dest}/receipts/",
                str(folder / "receipts") + "/",
            ],
            check=True,
        )
        replay(root, identity)
        return
    if action == "status":
        command = (
            f"cd {dest} && cat submission/reply submission/stderr; "
            f'squeue -h -u "$USER" -n {name} -o "%i %T %R"; '
            f"sacct -X -n -P -S now-7days --name={name} --format=JobID,State,Elapsed; "
            "tail -n 10 worker-*.out 2>/dev/null || true"
        )
    elif action == "submit":
        files = (MANIFEST, WORKER, READER, LAUNCHER)
        subprocess.run([*ssh, f"mkdir -p {dest}"], check=True)
        subprocess.run(
            [
                "rsync",
                "--ignore-existing",
                "-e",
                "ssh -o BatchMode=yes",
                *(str(folder / f) for f in files),
                f"aces:{dest}/",
            ],
            check=True,
        )
        checks = "\n".join(f"{_sha((folder / f).read_bytes())}  {f}" for f in files)
        command = (
            f"cd {dest} && printf '%s\\n' '{checks}' | sha256sum -c - && "
            "if mkdir submission 2>/dev/null; then "
            f"sbatch --parsable --job-name={name} "
            f"--export=ALL,AF_WAIT_FOR_RANK=0,AF_STAGED_ID={identity} "
            f"--output={dest}/worker-%j.out {LAUNCHER} {dest} generate "
            ">submission/reply 2>submission/stderr; "
            "rc=$?; cat submission/reply submission/stderr; "
            'if [ "$rc" -ne 0 ]; then exit "$rc"; fi; '
            "if ! grep -Eq '^[0-9]+(;[^ ]+)?$' submission/reply; then "
            "echo 'Use status to reconcile the job.'; exit 75; fi; "
            "else cat submission/reply submission/stderr 2>/dev/null; fi"
        )
    else:
        raise ValueError("Unknown remote action")
    subprocess.run([*ssh, command], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    if SOURCE.name == WORKER:
        parser.add_argument("folder", type=Path)
        parser.add_argument("stage", choices=["generate"])
        parser.add_argument("endpoint")
        args = parser.parse_args()
        if not re.fullmatch("http://127[.]0[.]0[.]1:[0-9]{1,5}", args.endpoint):
            raise ValueError("Expected loopback server")
        identify = os.environ["AF_STAGED_ID"]
        load_manifest(args.folder, identify)
        import staged_reader

        execute(
            args.folder,
            identify,
            staged_reader,
            lambda body: _post(args.endpoint, body),
        )
        return
    parser.add_argument(
        "action", choices=["prepare", "submit", "status", "fetch", "replay"]
    )
    parser.add_argument(
        "--root", type=Path, default=Path("output/staged-reader-20261216")
    )
    args = parser.parse_args()
    identity = prepare(args.root)
    print(identity, flush=True)
    if args.action == "replay":
        replay(args.root, identity)
    elif args.action != "prepare":
        remote(args.root, identity, args.action)


if __name__ == "__main__":
    main()
