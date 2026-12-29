"""A public random number that nobody can know before its time: one round of drand.

drand is run by a group of independent organisations. Every three seconds they publish
a round. It holds a signature, which none of them can make alone, and the digest of
that signature, the random value. The number and the time of every future round are
known, its value is not. Afterwards anybody can look a round up at any relay.

The final test takes its key from a round that is named before it comes out, together
with all finished models (see ``scripts/benchmark_expansion/announce.py``). So nobody
can know or choose the test before the models are fixed, nobody has to keep a secret,
and everybody can draw the same test again.

A value is accepted if two relays, run by different operators, give the same one, or if
its signature is valid. The second needs the mathematics of a pairing and the package
``py_ecc``, which has nothing to do with drand or with this project. That the value is
the digest of its signature is not enough, because anybody can invent such a pair.

The scheme is ``bls-unchained-g1-rfc9380``: the message is the digest of the number of
the round, written as eight bytes. The signature is a point of the group G1, and the
public key of the chain one of G2. A round has exactly one valid signature, so it does
not matter where a value with a valid signature comes from. That holds only if the point
is checked to lie in G1: the curve has many more points, and a pairing cannot tell a
signature from the same signature plus one of those.
"""

from __future__ import annotations

import json
import re
import urllib.request
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from hashlib import sha256
from math import ceil

NAME = "drand quicknet"
CHAIN = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
PUBLIC_KEY = (
    "83cf0f2896adee7eb8b5f01fcad3912212c437e0073e911fb90022d3e760183c8c4b450b6a0a6c3ac6"
    "a5776a2d1064510d1fec758c921cc22b0e17e63aaf4bcb5ed66304de9cf809bd274ca73bab4af5a6e9"
    "c76a4bc09e76eae8991ef5ece45a"
)
GENESIS, PERIOD = 1692803367, 3  # in seconds; round 1 came out at GENESIS
RELAYS = ("https://api.drand.sh", "https://drand.cloudflare.com")
DOMAIN = b"BLS_SIG_BLS12381G1_XMD:SHA-256_SSWU_RO_NUL_"
FIELDS = {"round": None, "randomness": 64, "signature": 96}  # hexadecimal digits
TIME = "%Y-%m-%dT%H:%M:%SZ"


def time_of(number: int) -> datetime:
    """When a round comes out."""
    if type(number) is not int or number < 1:
        raise ValueError(f"{number!r} is no round")
    return datetime.fromtimestamp(GENESIS + (number - 1) * PERIOD, UTC)


def written(moment: datetime) -> str:
    """A time as it stands in all files."""
    return moment.astimezone(UTC).strftime(TIME)


def read_time(text: object) -> datetime:
    """The time that :func:`written` wrote, and nothing that looks similar."""
    return datetime.strptime(str(text), TIME).replace(tzinfo=UTC)


def first_round(moment: datetime) -> int:
    """The first round that comes out at this moment or after it."""
    if moment.tzinfo is None:
        raise ValueError("give the time with its zone, such as 2027-01-06T20:00Z")
    return max(1, ceil((moment.timestamp() - GENESIS) / PERIOD) + 1)


def check(value: object, number: int) -> dict:
    """The published value of one round, if it is whole and belongs to that round."""
    named = value.get("round") if isinstance(value, Mapping) else None
    if type(named) is not int or named != number:  # 5.0 would give another key than 5
        raise ValueError(f"this is not round {number} of {NAME}")
    found = {k: value.get(k) for k in FIELDS}
    for field, digits in FIELDS.items():
        text = found[field]
        if digits and not (
            isinstance(text, str) and re.fullmatch(f"[0-9a-f]{{{digits}}}", text)
        ):
            raise ValueError(f"round {number} has no {field}")
    if sha256(bytes.fromhex(found["signature"])).hexdigest() != found["randomness"]:
        raise ValueError(f"the value of round {number} is not that of its signature")
    return found


def signed(value: Mapping) -> bool:
    """Did the holders of the chain's key sign this round? Needs ``py_ecc``."""
    try:
        from py_ecc.bls.g2_primitives import subgroup_check
        from py_ecc.bls.hash_to_curve import hash_to_G1
        from py_ecc.bls.point_compression import decompress_G1, decompress_G2
        from py_ecc.optimized_bls12_381 import G2, pairing
    except ImportError:
        raise ValueError(
            "a signature can only be checked with the package py_ecc"
        ) from None
    value, half = check(value, value["round"]), len(PUBLIC_KEY) // 2
    public = decompress_G2((int(PUBLIC_KEY[:half], 16), int(PUBLIC_KEY[half:], 16)))
    message = sha256(value["round"].to_bytes(8, "big")).digest()
    try:
        signature = decompress_G1(int(value["signature"], 16))
    except ValueError:  # it is no point of the curve
        return False
    if not subgroup_check(signature):
        return False
    return pairing(G2, signature) == pairing(
        public, hash_to_G1(message, DOMAIN, sha256)
    )


def _ask(url: str) -> object:
    request = urllib.request.Request(url, headers={"User-Agent": "beacon-reader/1"})
    with urllib.request.urlopen(request, timeout=30) as reply:
        return json.loads(reply.read())


def fetch(number: int, ask: Callable[[str], object] = _ask) -> dict:
    """Ask every relay for one round. All of them have to give the same answer."""
    if datetime.now(UTC) < time_of(number):
        raise ValueError(f"round {number} comes out at {time_of(number):%F %T} UTC")
    found = []
    for relay in RELAYS:
        try:
            found.append(check(ask(f"{relay}/{CHAIN}/public/{number}"), number))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"{relay} gave no answer, try again: {error}") from error
    if any(value != found[0] for value in found):
        raise ValueError(f"the relays give different values for round {number}")
    return found[0]


def key(value: Mapping) -> str:
    """The key of the final test. It depends on the round and on nothing else.

    In particular it does not depend on the list of methods. Otherwise somebody could
    prepare many lists and publish the one with the most convenient test.
    """
    value = check(value, value["round"])
    text = f"expansion-final-test|{CHAIN}|{value['round']}|{value['randomness']}"
    return sha256(text.encode()).hexdigest()
