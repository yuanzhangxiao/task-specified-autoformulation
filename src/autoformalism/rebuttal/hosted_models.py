"""The models of Jetstream2's free service, and how every method asks them.

All methods of a comparison have to get the same model with the same setting, though
they use different interfaces. On 28 December 2026 an invented problem was sent to each
model through both interfaces:

* gemma-4-31b-it answers at once, without a setting;
* qwen4-35b-a3b thinks first. With 4,096 tokens per answer, 30 of 32 answers to
  LLM-SR's request were cut off. An effort of ``none`` turns that off for chat
  completions and for the responses interface that LLM-ODE uses. The template switch
  ``enable_thinking=false``, which the pipeline sends, does the same for chat
  completions: with either one the server counts the same number of prompt tokens, one
  more than without. The other interface ignores the switch without a message, and both
  refuse an effort of ``off``;
* the service answered 11 of 28 simultaneous requests to qwen4-35b-a3b and refused the
  others with status 429, so a run keeps to a limit of its own;
* the server of gemma-4-31b-it refuses an answer format in which one string has both a
  pattern and a limit on its length. The limit then goes into the pattern
  (``hosted_schema``), which allows exactly the same strings.

The service can replace a model at any time, and its revision cannot be verified.
"""

from __future__ import annotations

import fcntl
import os
import random
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

HOST = "https://llm.jetstream-cloud.org"

#: What a plan can declare; None sends nothing, so the served default applies.
ReasoningEffort = Literal["none", "low", "medium", "high"]


@dataclass(frozen=True)
class HostedModel:
    """One model with the setting that every method asks it with."""

    name: str
    reasoning_effort: ReasoningEffort | None = None
    at_once: int | None = None  # requests in flight over all searches of a run
    joins_lengths: bool = False  # its server wants lengths inside patterns

    @property
    def base_url(self) -> str:
        """The service has one route per model."""
        return f"{HOST}/{self.name}"


HOSTED_MODELS = {
    model.name: model
    for model in (
        HostedModel("gpt-oss-120b"),
        HostedModel("gemma-4-31b-it", joins_lengths=True),
        HostedModel("qwen4-35b-a3b", reasoning_effort="none", at_once=8),
    )
}


def check_hosted_plan(model: str, reasoning_effort: str | None) -> None:
    """A plan names a model of the service with the setting that all methods share."""
    known = HOSTED_MODELS.get(model)
    if known is None:
        raise ValueError(
            f"the Jetstream2 hosted endpoint serves {', '.join(HOSTED_MODELS)}, "
            f"not {model}"
        )
    if reasoning_effort != known.reasoning_effort:
        raise ValueError(
            f"every method asks {model} with a reasoning effort of "
            f"{known.reasoning_effort}, not {reasoning_effort}"
        )


def check_route(base_url: str, model: str) -> None:
    """The route of one hosted model must not be used for another one."""
    if base_url.startswith(HOST) and base_url != HOSTED_MODELS[model].base_url:
        raise ValueError(f"{model} is not served at {base_url}")


# -------------------------------------------------------------------- answer formats
#: The pattern of all names in our formats: a letter, then letters, digits and "_".
NAME = "^[A-Za-z][A-Za-z0-9_]*$"


def hosted_schema(schema: object, model: str) -> object:
    """A JSON schema as the server of a model accepts it, with the same meaning."""
    known = HOSTED_MODELS.get(model)
    if known is None or not known.joins_lengths:
        return schema
    if isinstance(schema, list):
        return [hosted_schema(item, model) for item in schema]
    if not isinstance(schema, dict):
        return schema
    found = {key: hosted_schema(item, model) for key, item in schema.items()}
    limited = "minLength" in found or "maxLength" in found
    if limited and isinstance(found.get("pattern"), str):
        if found["pattern"] != NAME:
            raise ValueError(f"no length can be put into {found['pattern']!r}")
        least = max(int(found.pop("minLength", 1)) - 1, 0)
        most = found.pop("maxLength", None)
        limit = "" if most is None else int(most) - 1
        found["pattern"] = NAME.replace("*", f"{{{least},{limit}}}")
    return found


# ------------------------------------------------------------- requests in flight
#: Names the folder with one file per place; without it there is no limit.
PLACES = "AF_REQUEST_PLACES"


def make_places(folder: Path, count: int) -> None:
    """Create the places that the searches of a run share."""
    folder.mkdir(parents=True, exist_ok=True)
    for number in range(count):
        (folder / f"place-{number:02d}").touch()


@contextmanager
def request_place(pause: float = 0.5) -> Iterator[None]:
    """Hold one of the run's places while a request is in flight.

    A place is a lock on a file. The system frees it when its process ends, however
    that happens, so a search that was stopped never keeps one.
    """
    folder = os.environ.get(PLACES)
    if not folder:
        yield
        return
    files = sorted(Path(folder).glob("place-*"))
    if not files:
        raise FileNotFoundError(f"{folder} holds no places for requests")
    while True:
        for path in random.sample(files, len(files)):
            with path.open("a") as held:
                try:
                    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield
                return
        time.sleep(random.uniform(0.5, 1.5) * pause)
