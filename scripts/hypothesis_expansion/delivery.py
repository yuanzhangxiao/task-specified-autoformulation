"""Pin model weights, payloads and protocol. Copy only public requests to ACES."""

from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.latent_hybrid import continue_batch, worker
from scripts.latent_predictions import first

from . import provider


def prior(prev: Path, response_pin: str):
    """Recover the public inputs and their original hypotheses from the journal."""
    book = ids.read(prev / "first_responses.json", response_pin)
    path = prev / "first_plan.json"
    old = ids.read(path, book["plan"])
    spec, keys = first.study(prev, old["design"])
    if (
        first.audit(prev, book["plan"]) != response_pin
        or old["mapping"] != keys
        or old["batch"] != worker.digest(spec)
    ):
        raise ValueError("Incorrect prior answers or cohort")
    return spec, keys, book["records"]


def request(packet: dict, seed: int, mode: str, name: str, cap: int = worker.BUDGET):
    """Use the same provider settings as the original comparison."""
    if mode not in ("direct", "primary"):
        raise ValueError("Unrecognized mode")
    return {
        "model": worker.MODELS["qwen"][0],
        "messages": packet["messages"],
        "n": 1,
        "seed": seed,
        "temperature": 0.7,
        "max_tokens": cap,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": name, "strict": True, "schema": packet["schema"]},
        },
        **(
            {"chat_template_kwargs": {"enable_thinking": False}}
            if mode == "direct"
            else {"reasoning_effort": "low"}
        ),
    }


def plan(rows: list, protocol: Path) -> dict:
    """Build a public-only batch with no answer or internal-role references."""
    p = {
        "model": "qwen",
        "revision": worker.MODELS["qwen"][1],
        "worker": ids.sha(Path(worker.__file__)),
        "adapter": ids.sha(Path(provider.__file__)),
        "protocol": ids.sha(protocol),
        "rows": [[worker.digest(b), b] for b in rows],
    }
    list(provider.batch(worker, p))
    return p


def files(p: dict) -> dict[str, bytes]:
    """Executable adapters are supplied by the project. Only inert JSON varies."""
    base = Path(worker.__file__)
    adapter = Path(provider.__file__)
    launch = base.with_name("run.sh").read_bytes()
    if (
        launch.count(b"python3 worker.py ") != 1
        or ids.sha(base) != p["worker"]
        or ids.sha(adapter) != p["adapter"]
    ):
        raise ValueError("Changed execution environment")
    data = {
        "plan.json": json.dumps(p, sort_keys=True, allow_nan=False).encode(),
        "worker.py": base.read_bytes(),
        "provider.py": adapter.read_bytes(),
        "run.sh": launch.replace(b"python3 worker.py ", b"python3 provider.py "),
    }
    manifest = "".join(
        hashlib.sha256(t).hexdigest() + "  " + f + "\n" for f, t in data.items()
    )
    return data | {"SHA256SUMS": manifest.encode()}


def stage(loc: Path, p: dict) -> None:
    if loc.is_symlink():
        raise ValueError("Refuse linked job")
    loc.mkdir(parents=True, exist_ok=True)
    for name, raw in files(p).items():
        dest = loc / name
        if dest.is_symlink() or (dest.exists() and dest.read_bytes() != raw):
            raise ValueError("Different public job already staged")
        if not dest.exists():
            with dest.open("xb") as writer:
                writer.write(raw)


@contextmanager
def use_adapter():
    saved = worker.requests
    try:
        worker.requests = lambda p: provider.batch(worker, p)
        yield
    finally:
        worker.requests = saved


def continuation(p: dict, src: Path, new: Path, job: str, status: str) -> dict:
    if read_json(src / "plan.json") != p:
        raise ValueError("Unregistered interrupted job")
    for key, raw in files(p).items():
        if (src / key).is_symlink() or (src / key).read_bytes() != raw:
            raise ValueError("Different interrupted attempt")
    with use_adapter():
        return continue_batch.copy(src, new, job, status, stage=stage)


def manifest(folder: Path, name: str, batches: dict, meta: dict) -> str:
    """Stop before payment if one request could be duplicated across jobs."""
    seen = set()
    tags = {}
    for key, p in sorted(batches.items()):
        rows = dict(provider.batch(worker, p))
        if seen.intersection(rows):
            raise ValueError("Request repeated in another batch")
        seen.update(rows)
        tags[key] = worker.digest(p)
        stage(folder / "jobs" / key, p)
        print(key, len(rows), tags[key][:12])
    return ids.write(
        folder / f"{name}_plan.json",
        meta | {"adapter": ids.sha(Path(__file__)), "jobs": tags},
    )[ids.DIGEST]


def responses(folder: Path, batches: dict) -> dict:
    """Read all final public texts only after verification against every request."""
    saved = {}
    with use_adapter():
        for key, p in sorted(batches.items()):
            src = folder / "jobs" / key
            stage(src, p)
            records = worker.receipts(src / "calls.jsonl", p)
            if (
                list(records) != [row[0] for row in p["rows"]]
                or set(records) & saved.keys()
            ):
                raise ValueError("Altered, duplicate or missing responses")
            for val in records.values():
                if (
                    val["status"] != "responded"
                    or not 0 <= val["seconds"] < math.inf
                    or not isinstance(val["usage"]["total_tokens"], int)
                    or val["usage"]["total_tokens"] < 1
                ):
                    raise ValueError("Incomplete provider request")
            saved.update(records)
    return saved


def cost(rec: dict) -> dict:
    return {
        "receipt": worker.digest(rec),
        "seconds": rec["seconds"],
        "tokens": rec["usage"]["total_tokens"],
    }
