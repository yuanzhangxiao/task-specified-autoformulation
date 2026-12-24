"""Bounded language-model responsibilities with a shared public interface."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from jsonschema import Draft202012Validator, ValidationError

from scripts.prompt_20b_transport import _unique

from .records import Training
from .signals import MODES, drivers, summarize

CONTEXT = """Use only the supplied public task and descriptive estimation statistics.
The deployment system knows the input histories but receives no future target.
There is one measured output. Inputs are divided by training RMS (no shift).
A sum or difference is divided by sqrt(2). A product multiplies scaled inputs.
Profile pairs are correlations of the input and its square at t with the
standardized output at t+lag, for the listed lags. Bins give mean scaled
driver and mean standardized response in seven input groups at the reported lag.
These are associations. Other inputs, memory and sampling can confound them.
"""
STATE = (
    CONTEXT
    + """Propose up to three genuinely different hidden responses.
Use scientific meanings when justified and operational descriptions otherwise.
Select a permitted driver and predict a response type. lag rises smoothly,
cascade starts with a flat tangent, adapt returns toward zero under a maintained
step, ring is an oscillatory displacement, velocity its oscillatory rate,
integral accumulates. Another module determines equations and coefficients.
Predict how the isolated contribution acts when the scaled driver takes a
positive unit step from zero. Give its sign at the largest absolute excursion
and whether the magnitude of that peak approximately doubles, grows by less
or by more for a step of two. Record 'open' if uncertain. Compare over the
duration of one record. Include a concise physical hypothesis, not equations.
Use all useful slots. Return only the specified JSON."""
)
MATH = (
    CONTEXT
    + """Suggest mathematical families for the nominated hidden responses.
For each give at most two different nonconstant analytic expressions in X,
as strings. The algorithm chooses whether X is the proposed scaled driver or
the hidden response, places the map before or after the dynamics, subtracts
its value at zero, and fits an outer multiplier, rate and optional A>0.
You may use numeric constants, arithmetic, ^ for powers, abs and standard
one-argument mathematical functions. Use explicit * and no assignments.
Return a real finite function on signed inputs, including zero. Avoid
duplicates up to scale and offset of X, X^2, X^3, tanh(X), sin(X),
X/(1+abs(X)), which are already available. Favor simple laws motivated by
the data or the hypothesis. Empty lists are allowed. Do not output code."""
)


@dataclass(frozen=True)
class Call:
    messages: list
    schema: dict

    def packet(self):
        return {"messages": self.messages, "schema": self.schema}


def obj(fields):
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def enum(options):
    return {"type": "string", "enum": list(options)}


def messages(task: Training):
    sample, _ = task.split()
    return {
        "task": task.description,
        "sample_interval": task.dt,
        "allowed": list(drivers(sample.x)),
        "summaries": summarize(sample),
    }


def make(public: dict, states: list[dict] | None = None) -> Call:
    """Free text from a prior call never becomes part of a second instruction."""
    text = {"type": "string"}
    if states is None:
        instruction = STATE
        item = obj(
            {
                "driver": enum(public["allowed"]),
                "mode": enum(MODES),
                "sign": enum(("positive", "negative", "open")),
                "doubling": enum(("less", "twice", "more", "open")),
                "name": text,
                "hypothesis": text,
            }
        )
        schema = obj(
            {"states": {"type": "array", "items": item, "minItems": 1, "maxItems": 3}}
        )
    else:
        instruction = MATH
        if not 1 <= len(states) <= 3:
            raise ValueError("No eligible states")
        facts = {
            f"h{i}": {k: s[k] for k in ("driver", "mode", "sign", "doubling")}
            for i, s in enumerate(states, 1)
        }
        public = public | {"nominations": facts}
        schema = obj(
            {k: {"type": "array", "items": text, "maxItems": 2} for k in facts}
        )
    Draft202012Validator.check_schema(schema)
    return Call(
        [
            {"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps(public, allow_nan=False)},
        ],
        schema,
    )


def _reject(_):
    raise ValueError("Nonfinite token")


def verify(rec: dict, schema: dict):
    if rec["status"] != "responded":
        return rec["status"], {}
    if rec["finish"] != "stop":
        return "truncated", {}
    raw = rec.get("content")
    if not isinstance(raw, str) or len(raw) > 16000:
        return "invalid", {}
    try:
        payload = json.loads(raw, object_pairs_hook=_unique, parse_constant=_reject)
        Draft202012Validator(schema).validate(payload)
    except (ValidationError, TypeError, ValueError, RecursionError):
        return "invalid", {}
    return "complete", payload


def read_states(rec: dict, call: Call) -> dict:
    status, payload = verify(rec, call.schema)
    seen = set()
    rows = []
    for s in payload.get("states", []):
        pair = s["driver"], s["mode"]
        if pair in seen or any(
            not s[k].strip() or not s[k].isprintable() or len(s[k]) > n
            for k, n in (("name", 160), ("hypothesis", 480))
        ):
            continue
        seen.add(pair)
        rows.append(s)
    return {
        "status": status,
        "states": rows,
        "discarded": len(payload.get("states", [])) - len(rows),
    }


def read_forms(rec: dict, call: Call) -> dict:
    status, payload = verify(rec, call.schema)
    groups = {}
    for k, v in payload.items():
        if not re.fullmatch("h[123]", k):
            raise ValueError("Unknown response group")
        groups[k] = [
            item.strip()
            for item in v
            if item.isprintable() and 0 < len(item.strip()) <= 512
        ]
    return {"status": status, "groups": groups}
