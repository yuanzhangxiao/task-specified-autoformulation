"""The models of Jetstream2's free service: one setting per model, for every method."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from autoformalism.rebuttal import (
    hosted_models,
    llm_ode_driver,
    llm_sr_shim,
    phase_c_d3,
)
from autoformalism.rebuttal.hosted_models import (
    HOSTED_MODELS,
    PLACES,
    check_hosted_plan,
    check_route,
    hosted_schema,
    make_places,
    request_place,
)
from autoformalism.rebuttal.llm_call_log import CallLog
from autoformalism.rebuttal.phase_b_nine_case_d3 import HybridModelReply
from autoformalism.rebuttal.phase_b_nine_case_spec_sindy import ProposerCandidateV2
from autoformalism.rebuttal.phase_c_vendored_campaign import (
    resolve_endpoint,
    wait_for_served_model,
)

HOST = "https://llm.jetstream-cloud.org"
ROOT = Path(__file__).resolve().parents[1]


def test_a_plan_needs_a_model_of_the_service_with_its_one_setting():
    check_hosted_plan("gpt-oss-120b", None)
    check_hosted_plan("gemma-4-31b-it", None)
    check_hosted_plan("qwen4-35b-a3b", "none")
    with pytest.raises(ValueError, match="not qwen"):
        check_hosted_plan("qwen-3.8-27b", None)
    with pytest.raises(ValueError, match="reasoning effort of none, not low"):
        check_hosted_plan("qwen4-35b-a3b", "low")
    with pytest.raises(ValueError, match="reasoning effort of None, not none"):
        check_hosted_plan("gpt-oss-120b", "none")


def test_the_pipeline_and_the_baselines_ask_the_same_models_the_same_way():
    """The settings file is a copy of the pipeline's, with the announced digest."""
    text = (ROOT / "configs/discovery_language_models_v1.json").read_bytes()
    assert hashlib.sha256(text).hexdigest() == (
        "9e0e02a6070ab5cd86ddb47f9a0848aa4452131be9c602a30b8a2115a462b46f"
    )
    pipeline = json.loads(text)["models"]
    assert pipeline.keys() == HOSTED_MODELS.keys()
    efforts = {"service_default": None, "off": "none"}
    for name, model in HOSTED_MODELS.items():
        assert pipeline[name]["base_url"] == f"{model.base_url}/v1"
        assert efforts[pipeline[name]["thinking"]] == model.reasoning_effort


def test_every_model_has_its_own_route():
    hosted = "jetstream2_hosted"
    assert resolve_endpoint(hosted, None) == (hosted, f"{HOST}/gpt-oss-120b")
    for name, model in HOSTED_MODELS.items():
        assert model.base_url == f"{HOST}/{name}"
        route = model.base_url
        assert resolve_endpoint(hosted, route + "/") == (hosted, route)
        check_route(model.base_url, name)
    with pytest.raises(ValueError, match="org/other"):
        resolve_endpoint(hosted, f"{HOST}/other")
    asked = []
    with pytest.raises(ValueError, match="gemma-4-31b-it is not served at"):
        wait_for_served_model(
            f"{HOST}/gpt-oss-120b",
            "gemma-4-31b-it",
            patience_seconds=0,
            list_models=asked.append,
        )
    assert asked == []
    local = "http://127.0.0.1:8000"
    served = lambda _: ("gpt-oss-120b",)  # noqa: E731
    wait_for_served_model(local, "gpt-oss-120b", patience_seconds=0, list_models=served)


def test_a_length_moves_into_the_pattern_where_the_server_wants_that():
    limits = {"minLength": 1, "maxLength": 80}
    name = {"type": "string", "pattern": hosted_models.NAME, **limits}
    schema = {"$defs": {"A": {"properties": {"name": name, "pattern": {"x": 1}}}}}
    assert hosted_schema(schema, "qwen4-35b-a3b") is schema
    found = hosted_schema(schema, "gemma-4-31b-it")["$defs"]["A"]["properties"]
    assert found["pattern"] == {"x": 1}  # a field of that name, not a keyword
    pattern = "^[A-Za-z][A-Za-z0-9_]{0,79}$"
    assert found["name"] == {"type": "string", "pattern": pattern}
    for text in ("a", "a" * 80, "a" * 81, "", "1a", "a-b", "x_1"):
        old = re.search(name["pattern"], text) and 1 <= len(text) <= 80
        assert bool(re.search(found["name"]["pattern"], text)) == bool(old)
    assert name["maxLength"] == 80  # the original is untouched
    plain = {"type": "string", **limits}
    assert hosted_schema(plain, "gemma-4-31b-it") == plain
    with pytest.raises(ValueError, match="no length"):
        hosted_schema({"pattern": "^x+$", "maxLength": 3}, "gemma-4-31b-it")


@pytest.mark.parametrize(
    "reply", [phase_c_d3.D3ModelReply, HybridModelReply, ProposerCandidateV2]
)
def test_no_format_of_ours_has_a_pattern_beside_a_length(reply):
    schema = phase_c_d3._ollama_compatible_schema(reply.model_json_schema())
    text = json.dumps(hosted_schema(schema, "gemma-4-31b-it"))
    assert hosted_models.NAME not in text and "{0," in text


HOLD = """
import sys, time
from autoformalism.rebuttal.hosted_models import request_place
with request_place(pause=0.01):
    print("in", flush=True)
    time.sleep(float(sys.argv[1]))
"""


def test_a_run_never_has_more_requests_in_flight_than_places(tmp_path, monkeypatch):
    with request_place():  # without a folder there is no limit
        pass
    make_places(tmp_path / "places", 2)
    monkeypatch.setenv(PLACES, str(tmp_path / "places"))
    others = [
        subprocess.Popen(
            [sys.executable, "-c", HOLD, seconds], stdout=subprocess.PIPE, text=True
        )
        for seconds in ("60", "60")
    ]
    assert [other.stdout.readline() for other in others] == ["in\n", "in\n"]
    waits = []

    def pause(seconds):  # both places are taken until one of the processes is killed
        waits.append(seconds)
        if len(waits) == 3:
            others[0].kill()
            others[0].wait()
        time.sleep(0.01)

    def full(seconds):
        raise RuntimeError("all places are taken")

    monkeypatch.setattr(hosted_models, "time", SimpleNamespace(sleep=pause))
    with request_place():
        assert len(waits) >= 3
        monkeypatch.setattr(hosted_models, "time", SimpleNamespace(sleep=full))
        with pytest.raises(RuntimeError, match="all places"), request_place():
            pass
    with request_place():  # it was given back
        pass
    others[1].kill()
    others[1].wait()
    monkeypatch.setenv(PLACES, str(tmp_path / "none"))
    with pytest.raises(FileNotFoundError), request_place():
        pass


class _Counted:
    """Stands in for a place and counts how often it is held."""

    def __init__(self):
        self.held = 0

    def __call__(self):
        self.held += 1
        return nullcontext()


def test_llm_sr_sends_the_effort_and_holds_a_place(monkeypatch):
    payload = {"prompt": "p", "repeat_prompt": 4, "params": {"temperature": 0.8}}
    assert "reasoning_effort" not in llm_sr_shim.translate_request(payload, "m")
    sent, places = [], _Counted()

    def send(http, timeout):
        sent.append(http.data.decode())
        raise OSError("no network in tests")

    monkeypatch.setattr(llm_sr_shim.urllib.request, "urlopen", send)
    monkeypatch.setattr(llm_sr_shim, "request_place", places)
    with pytest.raises(OSError):
        llm_sr_shim.complete(
            payload, base_url="http://x", model="m", reasoning_effort="none"
        )
    assert '"reasoning_effort": "none"' in sent[0] and '"n": 4' in sent[0]
    assert places.held == 1


@pytest.mark.parametrize("effort", [None, "none"])
def test_llm_ode_sends_the_effort_in_its_own_form(tmp_path, monkeypatch, effort):
    """Its interface ignores the template switch without saying so."""
    sent, places = [], _Counted()
    reply = SimpleNamespace(output_text="rhs", status="completed", usage=None)

    def create(**request):
        sent.append(request)
        return SimpleNamespace(parse=lambda: reply, headers={})

    raw = SimpleNamespace(create=create)
    llm = SimpleNamespace(
        make_request=None,
        model_name="m",
        request_kwargs={"max_output_tokens": 1024},
        client=SimpleNamespace(responses=SimpleNamespace(with_raw_response=raw)),
    )
    monkeypatch.setattr(llm_ode_driver, "request_place", places)
    log = CallLog(tmp_path / "calls.jsonl")
    with llm_ode_driver._counted_requests(llm, log, reasoning_effort=effort):
        assert llm.make_request("p") == "rhs"
    assert sent[0]["max_output_tokens"] == 1024 and places.held == 1
    assert sent[0].get("reasoning") == ({"effort": effort} if effort else None)


def test_the_transport_of_d3_and_spec_sindy_holds_a_place(tmp_path, monkeypatch):
    places = _Counted()
    monkeypatch.setattr(phase_c_d3, "request_place", places)
    monkeypatch.setattr(phase_c_d3, "_post", lambda *_: ({"choices": []}, False))
    log = CallLog(tmp_path / "calls.jsonl")
    send = phase_c_d3.patient_transport(log, patience_seconds=0, bypass_cache=True)
    assert send("http://x", {"model": "m"}, 1.0)["choices"] == []
    assert places.held == 1
