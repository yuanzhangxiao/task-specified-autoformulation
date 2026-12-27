"""Answer an explicitly stated first-order question, separate from interpreting prose.

'positive' means nonnegative throughout and strictly positive somewhere. 'negative'
is defined symmetrically. These properties concern infinitesimal displacements of
the specified type, with the original preparation. No change of scientific grade.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Sign:
    """An analytic weak bound plus, when known, the first nonzero sign."""

    bound: str = "unknown"
    onset: str = "unknown"

    def __post_init__(self):
        if self.bound not in {"zero", "nonnegative", "nonpositive", "unknown"} or (
            self.onset not in {"zero", "positive", "negative", "unknown"}
        ):
            raise ValueError("Invalid sign certificate")
        if (self.bound == "zero") != (self.onset == "zero") or (
            self.bound,
            self.onset,
        ) in {("nonnegative", "negative"), ("nonpositive", "positive")}:
            raise ValueError("Inconsistent sign certificate")

    def verdict(self, request: str):
        if request not in {"positive", "negative", "zero", "active"}:
            raise ValueError("Unrecognized first-order question")
        if self.bound == "zero":
            return "proved" if request == "zero" else "ruled_out"
        if request in {"active", "zero"}:
            if self.onset == "unknown":
                return "open"
            return "proved" if request == "active" else "ruled_out"
        opposite = "negative" if request == "positive" else "positive"
        if self.bound == WEAK[opposite] or self.onset == opposite:
            return "ruled_out"
        if self.bound == WEAK[request]:
            return "proved" if self.onset == request else "weak_bound"
        return "open"


ZERO = Sign("zero", "zero")
WEAK = {"positive": "nonnegative", "negative": "nonpositive"}


def _sign(direction, *, exact=False):
    if direction == "zero":
        return ZERO
    if direction in WEAK:
        return Sign(WEAK[direction], direction if exact else "unknown")
    if direction in (None, "mixed"):
        return Sign()
    raise ValueError("Invalid direction")


def _product(a: Sign, b: Sign):
    if ZERO in (a, b):
        return ZERO

    def multiply(x, y, plus, minus):
        if "unknown" in (x, y):
            return "unknown"
        return plus if x == y else minus

    return Sign(
        multiply(a.bound, b.bound, "nonnegative", "nonpositive"),
        multiply(a.onset, b.onset, "positive", "negative"),
    )


def _integral(enclosure, kernel=None, step=None):
    """A one-sided impulse implies a one-sided step. The converse can fail."""
    bound = _sign(enclosure).bound
    onset = "unknown"
    for item in (kernel, step):
        if item is None:
            continue
        direction = item["global"]
        if direction == "zero":
            return ZERO
        if direction in ("nonnegative", "nonpositive"):
            bound = direction
        # Integrating a nonzero analytic kernel preserves its leading sign.
        onset = item["initial"]
    return Sign(bound, "zero" if bound == "zero" else onset)


def bounds(pair: dict, paths: dict | None, endpoint: str):
    """Derive sign claims independent of the observed numerical curves."""
    cert = pair["certificate"]
    region = cert["invariant"] or {}
    dc = cert["constant_direct"]
    if dc is None:
        direct = _sign(region.get("direct"))
    else:
        direct = _sign(
            "positive" if dc > 0 else "negative" if dc < 0 else "zero", exact=True
        )
    kernel = cert.get("kernel")
    memory = _integral(region.get("memory"), kernel)
    local = _sign(region.get("memory"))
    if kernel is not None:
        local = _sign(kernel["initial"], exact=True) if kernel["order"] == 0 else ZERO
    result = {"direct": direct, "local": local, "via": memory}
    if endpoint == "level":
        result.update(frozen=direct, contrast=memory)
    elif endpoint != "rate":
        raise ValueError("Unknown endpoint")
    if paths:
        if endpoint != "rate" or any(pair[f] != paths[f] for f in ("source", "target")):
            raise ValueError("Different response pair")
        for key, row in paths["certificates"].items():
            part = {"full": "free", "internal": "contrast", "bypass": "frozen"}.get(
                key, key
            )
            result[part] = _integral(row["bound"], row.get("kernel"), row.get("step"))
    if "frozen" in result:
        result["alignment"] = _product(result["frozen"], result["contrast"])
    return result


def observed(direction, request):
    """One opposing sample is evidence against uniformity on the recorded grid."""
    if direction == "unresolved":
        return "unresolved"
    if direction == "quiet":
        return "no_signal"
    if direction not in {"mixed", "positive", "negative"}:
        raise ValueError("Unknown response")
    if request == "active":
        return "witnessed"
    if request == "zero":
        return "counterexample"
    if request not in WEAK:
        raise ValueError("Unknown request")
    if direction == "mixed":
        return "both_signs"
    return "one_sign" if direction == request else "opposite"


def ask(pair, paths, endpoint, quantity, request):
    """Attach separate mathematical and finite-grid answers, never an endorsement."""
    metric = pair["measurements"].get(quantity)
    if quantity in {"relay", "return"} and paths:
        metric = paths["stats"][quantity]
    if metric is None:
        raise ValueError("Quantity undefined for these roles")
    sign = bounds(pair, paths, endpoint).get(quantity, Sign())
    return {
        "quantity": quantity,
        "request": request,
        **asdict(sign),
        "analytic": sign.verdict(request),
        "grid": observed(metric["direction"], request),
        "direction": metric["direction"],
    }


# Companions for previously nominated structural claims. The companion need
# not be entailed. In particular, a path is existential, a net sign universal.
COMPANIONS = {
    "negative_loop": ("via", "negative"),
    "positive_loop": ("via", "positive"),
    "negative_relay": ("via", "negative"),
    "positive_relay": ("via", "positive"),
    "hidden_relay": ("via", "active"),
    "return_loop": ("via", "active"),
    "increases_rate": ("direct", "positive"),
    "decreases_rate": ("direct", "negative"),
    "exclusive_relay": ("frozen", "zero"),
    "opposition": ("alignment", "negative"),
    "adaptation": ("alignment", "negative"),
}


def companions(old: dict, study: dict, split: dict):
    """Match the original proposals to optional queries without altering the roster."""
    pairs = {(p["source"], p["target"]): p for p in study.get("pairs", [])}
    parts = {(p["source"], p["target"]): p for p in split.get("rows", [])}
    records = []
    for f in old["process"]["findings"]:
        key = f["source"], f["target"]
        item = {
            k: f.get(k)
            for k in ("kind", "source", "target", "citation", "status", "veto")
        }
        proposal = COMPANIONS.get(f["kind"])
        if proposal is None:
            reason = "structural_check"
        elif (
            key not in pairs
            or (f["kind"].endswith("_rate") and study["endpoint"] != "rate")
            or proposal[0] not in pairs[key]["measurements"]
        ):
            reason = "unavailable_intervention"
        else:
            item["effect"] = ask(
                pairs[key], parts.get(key), study["endpoint"], *proposal
            )
            reason = "separate_effect"
        records.append(item | {"scope": reason})
    return records
