"""No live cloud credentials, SSH or GPU requests are needed for these tests."""

import json
import signal
import subprocess

import pytest

from scripts.jetstream import shelving

VM = shelving.Machine("a54e6c75-d9bf-4465-869b-ec3fb014eae2", "research-only")


@pytest.fixture
def cloud(monkeypatch):
    now = [0]
    monkeypatch.setattr(shelving.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(
        shelving.time, "sleep", lambda t: now.__setitem__(0, now[0] + t)
    )
    data = {
        "id": VM.uuid,
        "name": VM.name,
        "flavor": {"original_name": "g5.xl"},
        "status": "SHELVED_OFFLOADED",
    }
    calls, ambiguous = [], set()

    def run(cmd, **kwargs):
        assert cmd[:2] == ["openstack", "server"] and cmd[3] == VM.uuid
        assert kwargs["timeout"] == 25 and kwargs["capture_output"]
        action = cmd[2]
        calls.append(action)
        if action == "unshelve":
            data["status"] = "ACTIVE"
        elif action == "shelve":
            data["status"] = "SHELVED"
        else:
            assert action == "show"
        if action in ambiguous:
            raise subprocess.TimeoutExpired(cmd, 25)
        return subprocess.CompletedProcess(cmd, 0, json.dumps(data))

    monkeypatch.setattr(shelving.subprocess, "run", run)
    return data, calls, ambiguous


@pytest.mark.parametrize(
    "change",
    [
        {"status": "ACTIVE"},
        {"status": "SHUTOFF"},
        {"status": "SUSPENDED"},
        {"status": "ERROR"},
        {"locked": True},
        {"OS-EXT-STS:task_state": "unshelving"},
        {"id": "wrong"},
        {"name": "different"},
        {"flavor": "g5.2xl"},
        {"flavor": "g5.xlarge"},
    ],
)
def test_never_take_over_an_existing_session_or_different_machine(cloud, change):
    data, calls, _ = cloud
    data.update(change)
    with pytest.raises(ValueError), shelving.session(VM, 1):
        pytest.fail("unexpected run")
    assert calls == ["show"]


def test_skip_invalid_budget_before_access(cloud):
    for minutes in (0, -1, 31, True):
        with pytest.raises(ValueError), shelving.session(VM, minutes):
            pytest.fail("unexpected run")
    assert not cloud[1]


def test_restore_after_success_or_lost_shelve_ack(cloud):
    data, calls, ambiguous = cloud
    data["flavor"] = "g5.xl (flavor-id)"
    ambiguous.add("shelve")
    log = []
    with shelving.session(VM, 2, log.append):
        assert data["status"] == "ACTIVE"
    assert log[-1] == "verified SHELVED"
    assert calls[-3:] == ["shelve", "show", "show"]
    assert calls.count("shelve") == calls.count("unshelve") == 1


def test_lost_unshelve_ack_still_releases_the_gpu(cloud):
    data, calls, ambiguous = cloud
    ambiguous.add("unshelve")
    with pytest.raises(RuntimeError, match="unshelve"), shelving.session(VM, 1):
        pytest.fail("unexpected run")
    assert data["status"] == "SHELVED"
    assert calls.count("unshelve") == 1


@pytest.mark.parametrize(
    "reason", [signal.SIGALRM, signal.SIGINT, signal.SIGHUP, signal.SIGTERM]
)
def test_interrupts_and_deadline_restore_state_and_handlers(cloud, reason):
    data, calls, _ = cloud
    original = signal.getsignal(reason)
    with pytest.raises(shelving.EndSession), shelving.session(VM, 1):
        assert 0 < signal.getitimer(signal.ITIMER_REAL)[0] <= 60
        signal.raise_signal(reason)
    assert signal.getsignal(reason) == original
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)
    assert data["status"] == "SHELVED" and calls[-2:] == ["show", "show"]


def test_failed_work_and_refusal_to_report_a_failed_cloud_release(cloud):
    data, _, ambiguous = cloud
    with pytest.raises(TimeoutError), shelving.session(VM, 1):
        raise TimeoutError("GPU server unavailable")
    assert data["status"] == "SHELVED"
    with (
        pytest.raises(RuntimeError, match="SHELVING UNCONFIRMED"),
        shelving.session(VM, 1),
    ):
        ambiguous.add("show")


def test_error_while_releasing_an_active_vm_is_never_success(cloud):
    data, _, _ = cloud
    notes = []
    with (
        pytest.raises(RuntimeError, match="SHELVING UNCONFIRMED"),
        shelving.session(VM, 1, notes.append),
    ):
        data["status"] = "ERROR"
    assert "ERROR" in notes[-1] and not any("verified" in s for s in notes)


def test_manual_shelving_never_calls_the_cloud_and_always_alerts(cloud, capsys):
    with pytest.raises(shelving.EndSession), shelving.manual(1):
        signal.raise_signal(signal.SIGTERM)
    assert "SHELVE THE VM NOW" in capsys.readouterr().out
    assert cloud[1] == []
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)
