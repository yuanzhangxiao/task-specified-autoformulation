"""A public time stamp says when a file existed, without a package or a Bitcoin node."""

import json
from base64 import b64decode
from hashlib import sha256

import pytest

from autoformalism.benchmarks.expansion import beacon
from scripts.benchmark_expansion import stamp

# A real file and its stamp of 28 December 2026, 16:49 in Hawaii, cut down to one of its
# ways. The official client leads it to the same block.
CONTENT = b"a test of the time stamp\n"
HEIGHT, TIME = 982_094, 1_798_512_771
ROOT = "4059a3ec7465d5de5e2951d38c45dc890830b847ad602d47aab60a1566c45c7c"
REAL = b64decode("""
AE9wZW5UaW1lc3RhbXBzAABQcm9vZgC/ieLohOiSlAEI0pCeaa3JVeXscDZSa4o9Cq2jYqB6kCxlz06a
ryTZoODwEH37R4wpLUXC2Q6JdLPK39kI8BChlLXT8e8ZXSzlUBKldbqgCPEgD5ctcLnFszI2Cay1RSI5
g4BtmehqbiHqPk5W3V+I25YI8CCnC7dCr9dyRrge64ffJ0szgDN42jG0miN0g/b62DyJaQjxBGszH6rw
CCBXBAt069/uCPEgAYPczcyG/K/X1L/Aqb3iqUzUwY8rji0aD40jjtfHuK8I8SApRzONNlNvmDGpaif8
1zkHcx1dYPPc0sAkID9KTz/6EQjxIMpy3umszB7hW53Lr6vTUGffj+ZWaU61C6UGa+9RHruLCPAgdG11
Z9Xj3E7lvin6m3sFDdU4pfJrPb7j/Kpqd39W4b0I8SC15h7gea2HgaONln0pSYX4QDhR6v9u7IDu/CPT
3UikawjwIE2qpWVww7FjBuNnbH4u1T9MH+PzdhTR5dkXy8H/D5zUCPEgrhiLswSE3or5vvwtKtOBVGCU
QAYQg2zsZhPGcJesT1cI8SDArJQfEDu4tmM8Avw2B2uJ1IhDXSJiiZJuVWlyWHlnDQjxII31a+7Lp7Pt
2m+KlXFCxcZsd5vxNb/Kuam1nkYcqdwzCPEgzCI+saM3Q5v8dDKM3uva/MVmiy8Qi00vaZYzgPU/GZ8I
8CBzVzBvAJo3sfnBAc6wIIuKQY5Z02ahbF4Yy0v6b18oSAjxIF/dXC8hlnQzX05TkRqy2nngiyd8Iksq
2WEDq5GDdeHfCPEgLCbkSFKdoV1Edhd0Htu3xFPFbA/uYoygeo139HAvXIUI8SAeCa9WIS47L9gD4IqP
IwDWCHjxQndpCChFIpvX4Ux94QjxWQEAAAAB5UgdZyRdrhBprP2u77BCPWepkjGopOdsu2UJ1ko3UiYA
AAAAAP7///8CCtIIAAAAAAAWABRApGlC3feY+MC8hBDCfRZdLnYYJgAAAAAAAAAAImog8ARN/A4ACAjw
ICUCig0TKtS88oYj5s1gCVYfPsBQkgPLS+Wx5EI+wUaRCAjxIHMdVTES/MvS9MM7wGQDqOf89UyiGaqA
VQAmcpFdCB3sCAjwIMvIKs4XwWX4J7AfcSgslG4ZlTV6QPfEwb4SYU4g75b6CAjxILMprsk69i+RZCpL
n8tUPtOWCTCsuOG89OZ729yCkPa8CAjxIOPkxXcpgwMiEjxG9QzuIYU8E1YftYwm9i7iSEjTaMrRCAjx
IKwix+87vRkxTTszndJKTFdKosFIRew4Y7fwkfAMBJYvCAjxIKjE2xzPf7r/daFNo77AwfNpLTrJk9k9
BLA4UKmo+IwHCAjxIFCyh/dHUMY7nrz122RXY4HfBpczg9WH1Bi+psV1wunACAjwIOK/OVOFFJa0cXL1
Mp6yNeuq2ZRec7hb4H+eqeh24+SoCAjxIIQ2tEoqMbhdSQjsvVAwsNPWYe65kSHmsxrBuSxPf+hICAjw
IEF4ZYnJpTOfNsruRJx3JE3a0mPuhrlfe9XQ1BHTo13yCAjwIFfF2Y6Z0zBPMiBSsy31ZqQglE3BnHo2
P6w1jCOa0wVaCAjwIAsDLMHh6//GJm0AfBt+7x7GYz8hvRuZGU+DoLNb/doyCAgABYiWDXPXGQEDzvg7
""")


def _explorer(root=ROOT, time=TIME):
    """An explorer of the chain that knows one block."""

    def ask(url):
        if url.endswith(f"/block-height/{HEIGHT}"):
            return "00ab\n"
        assert url.endswith("/block/00ab")
        return json.dumps({"merkle_root": root, "timestamp": time})

    return ask


@pytest.fixture
def stamped(tmp_path):
    path = tmp_path / "announcement.json"
    path.write_bytes(CONTENT)
    path.with_name("announcement.json.ots").write_bytes(REAL)
    return path


def test_a_real_stamp_leads_to_its_block(stamped):
    assert stamp.blocks(REAL, CONTENT) == {HEIGHT: ROOT}
    moment = stamp.existed(stamped, _explorer())  # two hours after the header's time
    assert beacon.written(moment) == "2026-12-29T04:52:51Z"


def test_every_explorer_has_to_know_the_block(stamped):
    asked = []

    def differ(url):
        asked.append(url)
        late = "mempool" in url
        return _explorer(time=TIME + 600 * late)(url)

    assert beacon.written(stamp.existed(stamped, differ)) == "2026-12-29T05:02:51Z"
    assert {u.split("/api")[0] + "/api" for u in asked} == set(stamp.EXPLORERS)
    with pytest.raises(ValueError, match="does not lead to block 982094"):
        stamp.existed(stamped, _explorer(root="0" * 64))

    def silent(url):
        raise OSError("no route")

    for ask in (silent, lambda url: "<html>", lambda url: "[]"):
        with pytest.raises(ValueError, match="gave no answer, try again"):
            stamp.existed(stamped, ask)


def test_a_stamp_belongs_to_one_file(stamped, monkeypatch, capsys):
    stamped.write_bytes(CONTENT + b" ")
    with pytest.raises(ValueError, match="belongs to another file"):
        stamp.existed(stamped, _explorer())
    stamped.with_name("announcement.json.ots").unlink()
    monkeypatch.setattr("sys.argv", ["x", f"{stamped}"])
    with pytest.raises(SystemExit, match=r"has no stamp: announcement\.json\.ots is"):
        stamp.main()
    stamped.write_bytes(CONTENT)
    monkeypatch.setattr(stamp, "existed", lambda path: beacon.time_of(1))
    stamp.main()
    assert "existed at 2023-08-23T15:09:27Z" in capsys.readouterr().out


# ---------------------------------------------------------------------- invented stamps
START = stamp.MAGIC + bytes([stamp.DIGEST]) + sha256(CONTENT).digest()


def _block(height):
    number = bytes([height])
    return b"\x00" + stamp.BITCOIN + bytes([len(number)]) + number


def test_every_way_of_a_stamp_is_followed():
    """Two ways fork at the file. One begins with an old step that nobody follows."""
    digest = sha256(CONTENT).digest()
    known = b"\xf0\x02ab" + b"\xf1\x01c" + b"\x08" + _block(7)
    pending = b"\x00" + b"\x01" * 8 + b"\x03xyz"
    old = b"\x03" + b"\x08" + _block(9)
    found = stamp.blocks(START + b"\xff" + old + b"\xff" + pending + known, CONTENT)
    assert found == {7: sha256(b"c" + digest + b"ab").digest()[::-1].hex()}
    assert stamp.blocks(START + pending, CONTENT) == {}


@pytest.mark.parametrize(
    ("data", "words"),
    [
        (b"", "ends too early"),
        (b"x" * 100, "no stamp of the known kind"),
        (START[:-1], "ends too early"),
        (START, "ends too early"),
        (START + b"\x55" + _block(7), "an unknown step 0x55"),
        (START + _block(7) + b"x", "holds something after its end"),
        (START + b"\x08" * 300 + _block(7), "too many steps"),
        (START + b"\xf0" + b"\xff" * 20, "an endless number"),
    ],
)
def test_a_broken_stamp_is_refused(data, words):
    with pytest.raises(ValueError, match=words):
        stamp.blocks(data, CONTENT)


def test_no_changed_byte_leads_to_the_same_block():
    """Every byte from the file to the block matters, and none ends in a crash."""
    for i in range(len(REAL)):
        changed = REAL[:i] + bytes([REAL[i] ^ 1]) + REAL[i + 1 :]
        try:
            found = stamp.blocks(changed, CONTENT)
        except ValueError:
            continue
        assert found.get(HEIGHT) != ROOT
