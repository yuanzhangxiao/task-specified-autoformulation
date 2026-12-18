"""Isolated Codex proposal slates. Keep separate from independent ACES draws."""

import argparse
import hashlib
import json
from pathlib import Path

from jsonschema import Draft202012Validator

from scripts.deg_proposals import ROOT, api, packet

BATCH = (
    "Propose a ranked slate of four distinct candidate models. Apply the request "
    "for one model separately to each entry. Put your preferred candidate first. "
    "Return a JSON array of four objects, each obeying the schema. Do not inspect "
    "code or data. Do not use previous results."
)


def request(arm: str) -> dict:
    a = packet(arm)
    return {
        "provider": "Codex fresh context",
        "instruction": BATCH,
        "messages": a["messages"],
        "response_schema": {
            "type": "array",
            "minItems": 4,
            "maxItems": 4,
            "items": a["schema"],
        },
    }


def stage(directory: Path) -> None:
    """Reserve four standalone agent responses, one per prompt."""
    directory.mkdir(parents=True, exist_ok=True)
    for arm in "ABCD":
        prompt = request(arm)
        file = directory / f"{arm}.json"
        if file.exists():
            if json.loads(file.read_text()) != prompt:
                raise ValueError("Proposal prompt changed")
        else:
            api.save(file, prompt)


def slates(directory: Path) -> dict:
    """Validate and hash each reserved response. Prose never enters fitted code."""
    out = {"models": {}, "audit": {}}
    for arm in "ABCD":
        prompt = request(arm)
        if json.loads((directory / f"{arm}.json").read_text()) != prompt:
            raise ValueError("Wrong slate prompt")
        reply = (directory / f"{arm}-response.json").read_bytes()
        if len(reply) > 16384:
            raise ValueError("Oversized response")
        data = json.loads(reply, object_pairs_hook=api._unique)
        Draft202012Validator(prompt["response_schema"]).validate(data)
        receipt = {
            "request": api.digest(prompt),
            "response": hashlib.sha256(reply).hexdigest(),
        }
        path = directory / f"{arm}-receipt.json"
        if not path.exists():
            api.save(path, receipt)
        if receipt != json.loads(path.read_text()):
            raise ValueError("Changed slate")
        out["audit"][arm] = receipt
        out["models"][arm] = models = {}
        for i, model in enumerate(data):
            if arm == "C" and model["selection"] == "fixed" and model["loss"] != "none":
                raise ValueError("Incompatible selection and loss")
            clean = {k: v for k, v in model.items() if k != "prediction"}
            if clean in models.values():
                raise ValueError("Repeated proposal")
            models[f"{arm}{i + 1}"] = clean
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["stage", "verify"])
    cli.add_argument("--dir", type=Path, default=ROOT / "slates")
    args = cli.parse_args()
    if args.action == "stage":
        stage(args.dir)
    else:
        print(json.dumps(slates(args.dir)["audit"], indent=2))
