import signal

import pytest

from scripts.matched_budget import Budget, Exhausted, _Rollout


def test_attempts_and_replays_share_one_limit_and_restore_hooks():
    original = _Rollout.run
    timer = signal.getsignal(signal.SIGPROF)
    budget = Budget(2, 10)
    with pytest.raises(Exhausted, match="rollout_batch_limit"), budget.measure():
        assert _Rollout.run(None, [], 0) == []
        with pytest.raises(ValueError):
            _Rollout.run(None, [("malformed",)], 0)
        _Rollout.run(None, [], 0)
    assert budget.snapshot() == {"batches": 2, "trajectories": 1}
    assert signal.getsignal(signal.SIGPROF) == timer and _Rollout.run is original
    assert signal.getitimer(signal.ITIMER_PROF) == (0, 0)


def test_bad_or_expired_deadline_is_never_a_win(monkeypatch):
    with pytest.raises(ValueError), Budget(1, 0).measure():
        pytest.fail()
    clock = Budget(5, 2)
    monkeypatch.setattr(clock, "elapsed", lambda: 3)
    with pytest.raises(Exhausted, match="process_cpu_limit"), clock.measure():
        pass
