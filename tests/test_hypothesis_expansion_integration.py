"""Offline, resumable two-stage smoke experiment with a synthetic provider."""

import json

from scripts.hypothesis_expansion import (
    catalog,
    competition,
    delivery,
    families,
    matched,
)
from scripts.latent_hybrid import worker
from scripts.latent_predictions import signatures
from tests.test_hypothesis_expansion_delivery import sample


def test_request_to_pair_and_equation_without_external_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(competition, "SEEDS", range(102, 104))
    spec, records = sample()
    role = next(iter(spec["packets"]))
    counter = []

    def send(url, body):
        counter.append(worker.digest(body))
        schema = body["response_format"]["json_schema"]["schema"]
        if "stages" in schema["properties"]:
            result = {
                "drive": "v**3",
                "readout": "v",
                "speed": "1",
                "direct": "0",
                "stages": "one",
                "explanation": "Optical dynamics",
            }
        else:
            assertion = signatures.signature("single") | {
                "name": "Sensor",
                "assumption": "gain",
            }
            result = {"A": assertion}
            if "B" in schema["properties"]:
                result["B"] = assertion | {"doubling": "more_than_twice"}
        return {
            "model": body["model"],
            "usage": {
                "total_tokens": 850,
                "completion_tokens": 150,
                "prompt_tokens": 700,
            },
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(result)}}
            ],
        }

    def receive(plan):
        with delivery.use_adapter():
            for name, j in plan.items():
                where = tmp_path / "jobs" / name
                delivery.stage(where, j)
                for _ in range(2):
                    worker.run(where, "http://127.0.0.1:12233", send)
        return delivery.responses(tmp_path, plan)

    plan, blocks = competition.generate(spec, records)
    rows = competition.audit(spec, records, blocks, receive(plan))
    ledger = matched.cost_ledger([tmp_path / "jobs" / n for n in plan])
    samples = matched.collect(rows, ledger)
    report = matched.summarize(samples, {}, {"optical": role})
    totals = report["new_both"]
    assert totals["arms"]["competing"]["explicit"] == 4
    assert totals["arms"]["competing"]["distinct"] == 0
    assert totals["arms"]["independent"]["overlap"] == 4
    assert totals["arms"]["independent"]["input"] == 8 * 700
    proposals = {
        role: [
            row["competing"] | {"seed": row["seed"], "mode": row["mode"]}
            for row in rows
        ]
    }
    queue, slots = families.generate(spec, proposals)
    answers = {k: families.parse(r) for k, r in receive(queue).items()}
    db = catalog.analyze({"mapping": {"optical": role}, "slots": slots}, answers)
    # Repeated hypotheses have identical follow-up inputs across four replies.
    assert len(answers) == 2 and len(db["slots"]) == 8
    assert len(counter) == len(set(counter)) == 18
    assert len(catalog.choices(db, "qwen")) == 5
    assert len(catalog.choices(db, "combined")) == 6
