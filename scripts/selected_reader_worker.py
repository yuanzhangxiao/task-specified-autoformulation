"""Run or exactly replay a pinned model on the same public reading packets."""

from __future__ import annotations

import fcntl
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from autoformalism.research import selected_reader as reader
    from scripts import staged_reader_aces as api
else:
    import selected_reader as reader
    import staged_reader_aces as api

REVISIONS = {"20b": api.REVISION, "120b": "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"}
LIMIT = 600


class Journal:
    """One shared file per GPU job. Record attempts before sending any bytes."""

    def __init__(self, stream, identity: str, model: str, send):
        self.stream = stream
        self.model = model
        self.identity = identity
        self.lock = threading.Lock()
        self.send = send
        self.saved = {}
        self.used = set()
        stream.seek(0)
        for line in stream:
            record = api._parse(line)
            if record.pop("checksum") != api._sha(api._encode(record)):
                raise ValueError("Damaged journal")
            key = record["key"]
            if record["study"] != identity:
                raise ValueError("Wrong experiment")
            previous = self.saved.get(key)
            if record["status"] == "reserved":
                if previous is not None:
                    raise ValueError("Repeated request")
            elif (
                previous is None
                or previous["status"] != "reserved"
                or previous["request"] != record["request"]
                or record["status"] not in {"responded", "failed"}
            ):
                raise ValueError("Response without matching reservation")
            self.saved[key] = record

    def _append(self, row):
        import os

        row = row | {"checksum": api._sha(api._encode(row))}
        self.stream.write(api._encode(row) + b"\n")
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def call(self, key, stage, packet):
        body = api._request(packet) | {"model": self.model}
        request = {"stage": stage, "body": body}
        with self.lock:
            if key in self.used or len(self.used) >= LIMIT:
                raise ValueError("Repeated or excess call")
            self.used.add(key)
            if key in self.saved:
                row = self.saved[key]
                if api._encode(request) != api._encode(row["request"]):
                    raise ValueError("Different cached request")
                return row
            if self.send is None:
                raise ValueError("Missing cached request")
            row = {"study": self.identity, "key": key, "request": request}
            self._append(row | {"status": "reserved"})
        now = time.monotonic()
        try:
            reply = self.send(body)
            if reply["model"] != self.model:
                raise ValueError("Wrong model")
            (choice,) = reply["choices"]
            # Keep only the final answer and its usage, excluding generation traces.
            row.update(
                status="responded",
                content=choice["message"]["content"],
                finish=choice["finish_reason"],
                usage=reply.get("usage") or {},
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            row.update(status="failed", error=type(exc).__name__)
        row["seconds"] = time.monotonic() - now
        with self.lock:
            self._append(row)
            self.saved[key] = row
        return row

    def document(self, key, task):
        stats = Counter()

        def ask(stage, packet):
            row = self.call(f"{key}/{stats['calls']}", stage, packet)
            stats["calls"] += 1
            stats[row["status"]] += 1
            if row["status"] != "responded":
                return None
            tokens = row["usage"].get("total_tokens")
            if type(tokens) is int:
                stats["tokens"] += tokens
            else:
                stats["unknown"] += 1
            try:
                if row["finish"] != "stop":
                    raise ValueError("Truncated")
                answer = api._parse(row["content"])
                reader.stages.validate(packet["schema"], answer)
                return answer
            except (ValueError, TypeError, RecursionError):
                stats["invalid"] += 1
                return None

        parsed = reader.interpret(task["data"], task["selector"], ask)
        if self.send is not None:
            print(key, dict(stats), flush=True)
        return parsed, dict(stats)


def run(folder: Path, identity: str, send=None) -> dict:
    """Verify request identity and deterministically recompute every decision."""
    data = (folder / "generate.json").read_bytes()
    plan = api._parse(data)
    if (
        api._sha(data) != identity
        or plan["revision"] != REVISIONS[plan["size"]]
        or any(
            api._sha((folder / f).read_bytes()) != sig
            for f, sig in plan["files"].items()
        )
    ):
        raise ValueError("Study inputs changed")
    model = "openai/gpt-oss-" + plan["size"]
    tasks = plan["tasks"]
    with (folder / "journal.jsonl").open("ab+" if send else "rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        book = Journal(stream, identity, model, send)
        with ThreadPoolExecutor(max_workers=12) as pool:
            jobs = {k: pool.submit(book.document, k, v) for k, v in tasks.items()}
            records = {k: f.result() for k, f in jobs.items()}
        if book.used != book.saved.keys():
            raise ValueError("Unused entries")
        summary = {
            "study": identity,
            "answers": api._sha(api._encode(records)),
            "calls": len(book.used),
        }
        marker = folder / "completed.json"
        if send is None and not marker.exists():
            raise ValueError("Missing completion record")
        api._write(marker, api._encode(summary))
        return records


if __name__ == "__main__":
    import os

    base = Path(sys.argv[1])
    endpoint = sys.argv[2]
    run(base, os.environ["AF_SELECTION_ID"], lambda b: api._post(endpoint, b))
