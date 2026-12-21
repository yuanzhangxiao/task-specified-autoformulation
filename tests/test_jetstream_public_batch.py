"""Exercise public request handover without access to any external provider."""

import io
import json
import subprocess
import sys
from contextlib import contextmanager

import pytest

from scripts.jetstream import public_batch as batch
from tests.test_prompt_20b_transport import packet, reply, run

URL = "http://127.0.0.1:17321"


@pytest.fixture
def roots(tmp_path):
    items = [tmp_path / str(i) for i in range(2)]
    for i, root in enumerate(items):
        batch.api.prepare(
            root, {"e00": packet(f"Input {i}"), "e01": packet(f"Alt {i}")}
        )
    return items


def test_dry_run_is_local_and_detects_duplicate_work(monkeypatch, roots, capsys):
    monkeypatch.setattr(sys, "argv", ["batch", "--root", str(roots[0])])
    monkeypatch.setattr(batch.subprocess, "run", lambda *_a, **_k: pytest.fail())
    batch.main()
    assert json.loads(capsys.readouterr().out)["pending"] == 2
    assert batch.inventory(roots)["total"] == 4
    with pytest.raises(ValueError, match="Repeated"):
        batch.inventory(roots * 2)
    for root in roots:
        assert not (root / "jetstream.json").exists()


def test_no_duplicate_after_disconnected_generation(monkeypatch, roots):
    sent = []

    def send(url, path, body):
        assert url == URL and path == "/v1/chat/completions"
        sent.append(body["messages"][0]["content"])
        if len(sent) == 1:
            raise OSError("lost connection")
        return reply(body)

    monkeypatch.setattr(batch, "_direct", send)
    with pytest.raises(RuntimeError, match="reserved"):
        batch.generate(roots[0], URL)
    assert batch.inventory(roots)["pending"] == 3
    for root in roots * 2:
        batch.generate(root, URL)
    assert batch.inventory(roots)["pending"] == 0
    assert sent == ["Input 0", "Alt 0", "Input 1", "Alt 1"]
    assert batch.api.responses(roots[0]) == {"e01": {"answer": 1}}
    assert batch.api.audit(roots[0])["e00"]["status"] == "reserved"
    (roots[0] / "jetstream.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed"):
        batch.generate(roots[0], URL)


def test_never_mix_providers_or_call_a_redirect(roots, monkeypatch):
    run(roots[0], lambda _url, body: reply(body))
    with pytest.raises(ValueError, match="mix providers"):
        batch.configuration(roots[0])
    with pytest.raises(ValueError, match="loopback"):
        batch._direct("https://example.invalid", "/v1/models")

    class Dummy:
        def __init__(self, host, port, *, timeout):
            assert (host, port, timeout) == ("127.0.0.1", 17321, 240)

        def request(self, method, path, data, headers):
            assert method == "POST" and json.loads(data) == packet()
            assert headers == {"Content-Type": "application/json"}

        def getresponse(self):
            res = io.BytesIO(b"{}")
            res.status = 302
            return res

        def close(self):
            pass

    monkeypatch.setattr(batch, "HTTPConnection", Dummy)
    with pytest.raises(RuntimeError, match="302"):
        batch._direct(URL, "/v1/chat/completions", packet())


def test_wrong_version_model_and_context_fail_closed(monkeypatch):
    model = {"id": "openai/gpt-oss-20b", "max_model_len": 16384}
    version = {"version": "0.27.1"}
    info = {"/v1/models": {"data": [model]}, "/version": version}
    monkeypatch.setattr(batch, "_direct", lambda _url, path: info[path])
    batch.verify(URL)
    for obj, key, fail in [
        (version, "version", "other"),
        (model, "id", "other"),
        (model, "max_model_len", 32768),
    ]:
        ok = obj[key]
        obj[key] = fail
        with pytest.raises(ValueError, match="Wrong"):
            batch.verify(URL)
        obj[key] = ok


def test_slurm_requires_exclusive_user_hold_and_no_receipts(roots, monkeypatch):
    real = subprocess.run
    batch_id = next(iter(batch.inventory(roots)["batches"]))
    job = "1234"
    name = "af-p20-" + batch_id[:8]
    group = roots[1]
    monkeypatch.setattr(batch.api, "GROUP", str(group))
    dest = group / ("af-public-20b-" + batch_id)
    dest.mkdir()
    (dest / "generate.json").write_text("{}")
    monkeypatch.setenv("OS_TEST", "placeholder")

    def fake_ssh(cmd, **kwargs):
        assert cmd[-2] == "aces" and "OS_TEST" not in kwargs["env"]
        assert "StrictHostKeyChecking=yes" in cmd
        return real(
            ["bash", "-c", 'squeue(){ echo "$TEST_STATE"; }\n' + cmd[-1]], **kwargs
        )

    monkeypatch.setattr(batch.subprocess, "run", fake_ssh)
    state = job + "|" + name + "|PENDING|JobHeldUser"
    monkeypatch.setenv("TEST_STATE", state)
    batch.check_held({batch_id: {}}, [job])
    for wrong in (state + "\n" + state, state.replace("JobHeldUser", "Priority"), ""):
        monkeypatch.setenv("TEST_STATE", wrong)
        with pytest.raises(subprocess.CalledProcessError):
            batch.check_held({batch_id: {}}, [job])
    monkeypatch.setenv("TEST_STATE", state)
    (dest / "generate-responses").mkdir()
    with pytest.raises(subprocess.CalledProcessError):
        batch.check_held({batch_id: {}}, [job])
    for jobs in ([], [job, job], [job + "; true"]):
        with pytest.raises(ValueError):
            batch.check_held({batch_id: {}}, jobs)


def test_cli_checks_before_open_and_before_sending(monkeypatch, roots):
    events = []
    monkeypatch.setattr(batch, "loopback_port", lambda: "17321")
    args = [
        "batch",
        "--execute",
        "--uuid",
        "a54e6c75-d9bf-4465-869b-ec3fb014eae2",
        "--name",
        "test",
        "--host",
        "gpu",
        "--minutes",
        "10",
        "--held-job",
        "1234",
        "--root",
        str(roots[0]),
    ]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(batch, "pinned_ssh", lambda *_args: events.append("ssh"))
    monkeypatch.setattr(batch, "check_held", lambda *_: events.append("held"))

    @contextmanager
    def staged(machine, value, *_args):
        events.append(value)
        try:
            yield URL
        finally:
            events.append("exit")

    monkeypatch.setattr(batch.shelving, "session", staged)
    monkeypatch.setattr(batch, "tunnel", staged)
    monkeypatch.setattr(batch, "_direct", lambda _url, _path, body: reply(body))
    batch.main()
    first = events.copy()
    assert first == ["ssh", "held", 10, "gpu", "held", "exit", "exit"]
    batch.main()
    assert events == first
    assert batch.inventory([roots[0]])["pending"] == 0


def test_serving_uses_private_port_and_pinned_image_only():
    text = batch.SERVE.read_text()
    subprocess.run(["bash", "-n", str(batch.SERVE)], check=True)
    assert "--pull=never" in text and "--max-model-len 16384" in text
    assert "127.0.0.1:$af_port:8000" in text
    assert "/var/lib/cloud/data/instance-id" in text
    assert "HF_HUB_OFFLINE=1" in text
    assert "OS_" not in text and not any(k.startswith("OS_") for k in batch._env())
    prime = batch.SERVE.with_name("prime_public.sh")
    subprocess.run(["bash", "-n", str(prime)], check=True)
    assert batch.IMAGE in prime.read_text()
    assert batch.api.worker.transport.REVISION in prime.read_text()
    assert "openstack" not in prime.read_text()


def test_ssh_needs_known_host_before_opening_session(monkeypatch):
    monkeypatch.setattr(
        batch.subprocess, "check_output", lambda *a, **kw: "hostname test\nport 22\n"
    )
    monkeypatch.setattr(
        batch.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1),
    )
    with pytest.raises(ValueError, match="key"):
        batch.pinned_ssh("js2gpu")
    with pytest.raises(ValueError, match="configured"):
        batch.pinned_ssh("-oOther")


@pytest.mark.parametrize("ready", [True, False])
def test_foreground_ssh_releases_stdin_and_waits_on_error(monkeypatch, ready):
    monkeypatch.setattr(batch, "loopback_port", lambda: "17321")
    machine = batch.shelving.Machine("a54e6c75-d9bf-4465-869b-ec3fb014eae2", "test")
    wait = []

    class Process:
        def __init__(self, args, **kwargs):
            assert "StrictHostKeyChecking=yes" in args and "-L" in args
            assert "127.0.0.1:" in args[args.index("-L") + 1]
            assert machine.uuid in args[-1] and "docker run" in args[-1]
            assert not any(k.startswith("OS_") for k in kwargs["env"])
            self.stdin = io.StringIO()
            self.stdout = io.StringIO("ready\n" if ready else "")

        def wait(self, timeout):
            assert self.stdin.closed and self.stdout.closed
            wait.append(timeout)

    monkeypatch.setattr(batch.subprocess, "Popen", Process)
    monkeypatch.setattr(
        batch.subprocess, "run", lambda args, **kw: subprocess.CompletedProcess(args, 0)
    )
    monkeypatch.setattr(batch, "verify", lambda url: None)
    with (
        pytest.raises(RuntimeError, match="worker" if ready else "start"),
        batch.tunnel(machine, "gpu"),
    ):
        raise RuntimeError("worker failed")
    assert wait == [12]
