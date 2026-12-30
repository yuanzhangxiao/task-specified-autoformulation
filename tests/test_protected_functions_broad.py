"""The wider turn has the same request grammar, consumption and ambiguity checks."""

import pytest

from scripts.discovery_llm import collect
from scripts.discovery_llm import protocol as p
from scripts.function_comparison import batch
from scripts.function_revision import exchange
from scripts.protected_functions import enrollment
from scripts.scratch_transfer import registry, study
from tests.test_feedback_paths_campaign import brief
from tests.test_function_revision_exchange import answer


def test_sealed_training_question_later_replayed_offline(tmp_path, monkeypatch):
    screen = p.digest({"condition": "declined", "full_library": 1})
    prompt = exchange.invitation(
        brief(),
        p.profile(registry.MODEL, 0),
        screen,
        {"original_stop": "no_shared_rate_evidence"},
    )
    where = tmp_path / "transfers/extra"
    tag = batch.put(where, prompt)
    manifest = registry.bundle(where, screen, {"task": tag})
    seen = []

    def respond(body):
        seen.append(body)
        return answer(body)

    monkeypatch.setattr(collect, "post", respond)
    profile = batch.run(where, manifest, True)
    assert study.receipts(where, screen, {"task": tag}, profile)["received"] == profile
    dest = tmp_path / "fits"
    trial = enrollment.Setup(None, {}, {}, None, None, screen, prompt)
    original = enrollment.language(tmp_path, dest, trial, False)
    assert original["plan"] == tag and len(seen) == 1
    assert enrollment.language(tmp_path, dest, trial, True) == original
    assert len(seen) == 1
    with pytest.raises(ValueError, match="batch"):
        study.receipts(where, "x", {"task": tag}, profile)
    (dest / "language/1/responses.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        enrollment.language(tmp_path, dest, trial, True)
