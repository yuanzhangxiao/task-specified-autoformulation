"""Mock the offline worker. Neither real services nor benchmark packets are used."""

from pathlib import Path

import pytest

from scripts.discovery_llm import protocol as p
from scripts.information_revision import single
from tests.test_function_revision_loop import answer, packet_at, response, step


def test_sealed_offline_exchange(tmp_path):
    packet, request = map(Path, packet_at(tmp_path, fifth=True))
    dest = tmp_path / "decision"

    def fit(**opts):
        return single.fit(
            packet,
            request,
            dest,
            model="gpt-oss-120b",
            early="regenerate",
            refine=True,
            **opts,
        )

    def collect(step_info, responder):
        _, path, pin = step(step_info, tmp_path, responder)
        return Path(path), pin

    first = fit()
    assert first["stage"] == "initial" and first == fit()
    receipt = collect(first, response)
    with pytest.raises(ValueError, match="digest"):
        fit(initial_reply=(receipt[0], "f" * 64))
    done = fit(initial_reply=receipt)
    assert done["stage"] == "function" and fit() == done
    assert p.load(Path(done["plan"]), done["plan_sha256"])["turn"] == 1
    functions = collect(
        done, lambda x: answer(x, {"first": "T**5", "second": "bad", "third": "bad"})
    )
    done = fit(function_reply=functions)
    assert done["status"] == "complete" and done["equations"]
    assert done["physical_identity"] == "unestablished"
    assert fit(verify=True) == done
    with pytest.raises(ValueError, match="sealed"):
        fit(initial_reply=receipt)
    (dest / "initial-language/0/responses.json").unlink()
    with pytest.raises(ValueError, match="Missing"):
        fit(verify=True)


def test_forbidden_combination(tmp_path):
    packet, request = map(Path, packet_at(tmp_path))
    for extra in (
        {"early": "unknown"},
        {"initial_reply": ("x", "pin")},
        {"repetition": 2},
    ):
        with pytest.raises(ValueError, match="Unregistered"):
            single.fit(packet, request, tmp_path / "decision", **extra)
    with pytest.raises(ValueError):
        single.fit(packet, request, packet / "demo")
