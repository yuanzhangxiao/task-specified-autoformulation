import pytest

from scripts.feedback_paths.integrate import inputs
from scripts.information_revision import serve
from scripts.joint_admission import policy, retrospective
from tests.test_guarded_completion_policy import control


def test_only_previously_delivered_curves_are_accepted():
    problem, service = control()
    t = problem.data
    roles = [0, 1, 0, 1]
    questions = {str(i): inputs(t.rows[k]) for i, k in enumerate(roles)}
    truth = {"position": [t.rows[k]["targets"]["position"] for k in roles]}
    baseline = [serve.answer(t, service, q)[0]["curve"] for q in questions.values()]
    old = {
        "questions": questions,
        "reference": truth,
        "series": {"joint_fine": baseline, "crossfit": baseline},
    }
    services = dict.fromkeys(policy.ARMS, service)
    first = retrospective._batch(t, services, old, {}, True)
    assert first == retrospective._batch(t, services, old, {}, False)
    assert len(first[0]) == 5 and len(first[1]) == 40
    baseline[0]["targets"]["position"][-1] += 0.25
    with pytest.raises(ValueError, match="archived"):
        retrospective._batch(t, services, old, {}, False)
