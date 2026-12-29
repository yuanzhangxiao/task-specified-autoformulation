"""A round that came out long ago, and invented lists of models, for the final test."""

import csv
import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256

from scripts.benchmark_expansion import decision, lock_schedules, provenance

ROUND = 14_000_000
VALUE = {  # as two relays gave it on 29 December 2026
    "round": ROUND,
    "randomness": "ca9f08da726097882e6dc6df234d084e0d61eab7ba6c6d8616eb0467d6456b11",
    "signature": "a76a3e707bcb1f4938641c22fca65cf9f11687ae191585e6f45facdd18d08c3d"
    "9e88f214732b2bc557ef74f9c20043d5",
}
FORGED = {  # the same signature plus a point outside the group; a pairing accepts it
    "round": ROUND,
    "randomness": "8f3907f7b7679cb3d64063a02f49c28fabec5aaa00fd24b4f31beb761cc470b5",
    "signature": "876d87fe025850b7fcf85df4521dca7e8253fc83648f2390e3e8342d7ff6fa56"
    "b2cb98e4df585856c70548ed536fe7b7",
}
KEY = "000e6c0db26acb571ceba6cd571296d61659b2617475164ec9cdaaf103b12ef2"
MOMENT = datetime(2024, 12, 21, 17, 49, 24, tzinfo=UTC)  # when that round came out
EARLIER = MOMENT - timedelta(days=2)
COMMIT = "1" * 40


def method(name, packets):
    """One model for each packet, and the program that forecasts with them."""
    digests = {p: sha256(f"{name}{p}".encode()).hexdigest() for p in packets}
    return {"models": digests, "program": f"commit {COMMIT}: forecast {name}"}


def table(path, models, name="entry"):
    """A list of models as a developer writes it."""
    with path.open("w", newline="") as stream:
        rows = csv.writer(stream)
        rows.writerow(["system", name, "packet", "sha256", "program"])
        for entry, known in models.items():
            rows.writerows(
                ["A1", entry, p, d, known["program"]]
                for p, d in known["models"].items()
            )
    return path


def run(name, number=0):
    """One repetition of a method that is named with its budget."""
    method, budget = name.rsplit(".", 1)
    return f"{method}.s{number}.{budget}"


def few_methods(monkeypatch):
    """Announce a handful of methods without all those that the rule compares."""
    monkeypatch.setattr(decision, "missing", lambda names: [])


def clean(monkeypatch):
    """An invented commit holds the present code, whatever is being edited."""
    state = provenance.record() | {"commit": "a" * 40, "clean": True}

    def ask(commit, question, *words):
        assert commit == "a" * 40
        return lock_schedules.schedule_digests(*words) if words else state["files"]

    monkeypatch.setattr(provenance, "record", lambda: json.loads(json.dumps(state)))
    monkeypatch.setattr(provenance, "trees", lambda *_: dict(state["trees"]))
    monkeypatch.setattr(provenance, "changed_files", lambda *_: [])
    monkeypatch.setattr(provenance, "ask", ask)
