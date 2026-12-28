"""A positive witness on its own must not crowd out promising untested families."""

from scripts.verification_feedback import choices, decisions, guard
from tests.test_verification_feedback_choices import packet, trial


def proposal(loss, status="consistent", protected=True):
    return trial(loss, status, protected) | {"option": {"family": "edit"}}


def test_gate_checks_loss_and_bindings_together_for_any_cost_scale():
    p = packet()["rows"]["first"]
    for loss in (0, 1e-5, 0.2, 40.0):
        p["loss"] = loss
        cut = decisions.ceiling(loss)
        assert guard.history_gate(p, {"one": proposal(cut)})[0]
        assert not guard.history_gate(p, {"one": proposal(cut + 1e-10)})[0]
        assert not guard.history_gate(p, {"one": proposal(0, protected=False)})[0]
        assert not guard.history_gate(p, {"one": proposal(loss, "unresolved")})[0]
        assert not guard.history_gate(
            p, {"one": proposal(cut + 1), "two": proposal(0, protected=False)}
        )[0]


def test_no_progress_continues_original_evidence_ranking(monkeypatch):
    p = packet()["rows"]["first"]

    def choose(menu, used, number, *, evidence):
        assert menu == {} and not used and number == 10 and evidence == p
        return list(range(number))

    def slots(t, picks, offset, controls):
        assert offset == 5 and controls == [] and t is None
        return [i for _, i in picks]

    monkeypatch.setattr(guard.priority, "choose", choose)
    monkeypatch.setattr(guard.invitations, "slots", slots)
    hit = guard.update(None, None, p, {}, [], {"old": proposal(0.2)})
    assert hit["slots"] == [5, 6, 7, 8, 9] and not hit["adapt"]
    monkeypatch.setattr(guard.invitations, "plan_wave", lambda *_: {"slots": [44]})
    assert guard.update(None, None, p, {}, [], {"old": proposal(0.1)}) == {
        "slots": [44],
        "adapt": True,
    }


def test_registered_choices_stay_identical_when_followup_added():
    p = packet()
    jobs = {k: {"roles": v, "action": "construct"} for k, v in p["jobs"].items()}

    def fetch(name, arm):
        return {"new": trial(0.0001 if arm == guard.NAME else 0.5)}

    original = choices.run(p, jobs, fetch)
    extended = choices.run(p, jobs, fetch, extended=True)
    assert extended.pop("guard")[0]["complete"]["primary"]["loss"] == 0.0001
    assert extended == original
