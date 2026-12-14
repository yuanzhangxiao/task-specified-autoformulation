"""Conservative, incomplete grammar for direct public instructions.

Return only positive textual findings (including direct prohibitions). Absence
means defer to the reader. Never infer policy from a domain, unit or data.
"""

from __future__ import annotations

import re

from autoformalism.research.clause_reader import clauses

# Each match is an independent statement. Keep qualifiers in its scope.
_QUALIFIED = re.compile(
    r"\b(?:if|unless|when|except|excluding|sometimes|may|might|could|can|optional"
    r"|optionally|perhaps|only for|provided that|depending|example|hypothetical"
    r"|previously|formerly|suggest|recommend|instead|either|or)\b|[?\"“”]",
    re.I,
)
_CAUSAL = re.compile(
    r"(?:(?:all|every|each) (?:\w+ ){0,2}states? must (?:have|use|receive) "
    r"(?:[^,;:]* and )?(?:a |an )?causal initiali[sz]ation\b"
    r"|(?:require|use) (?:a )?causal initiali[sz]ation\b"
    r"|initiali[sz]ation (?:of (?:all )?\w+ states? )?must be causal\b"
    r"|initiali[sz]e (?:all |each |every )?(?:\w+ ){0,2}states? causally\b"
    r"|initiali[sz]e (?:all |each |every )?(?:\w+ ){0,2}states? (?:using |from |with )?"
    r"only (?:the )?(?:data|observations|information|measurements) available "
    r"(?:at|by) (?:the )?(?:start|initial time|time zero)\b)",
    re.I,
)
_COMMON = re.compile(
    r"(?:the )?(?:hidden|unobserved|latent) (?:initial|starting) "
    r"(?:states?|quantities|values|conditions)"
    r" (?:are|must be|shall be) (?:the )?(?:common|same|identical|shared) "
    r"(?:across|for|in) (?:all |every |each )?"
    r"(?:trajectories|trials|events|runs|experiments)\b",
    re.I,
)
_ALL = re.compile(
    r"(?:use|include|incorporate|apply) (?P<scope>all|both) "
    r"(?:(?:of the|supplied|external|declared|available|provided) )*inputs"
    r"(?: (?:in|into|to) (?:the |your )?(?:continuous-time |model |governing )?"
    r"(?:model|equations?))?$",
    re.I,
)
_MEASURED = re.compile(
    r"(?:(?:the )?(?:initial|first) (?:measured |observed )?(?:target|output) "
    r"(?:measurement|reading) is (?:supplied|provided|available)"
    r"|(?:use|supply) (?:the )?(?:initial|first) (?:target|output) "
    r"(?:measurement|reading) "
    r"(?:for initiali[sz]ation|to initiali[sz]e (?:the )?(?:output|target)))$",
    re.I,
)


def _named(prompt: str, name: str, kind: str) -> str | None:
    """Match one literal, case-sensitive symbol as the grammatical subject/object."""
    symbol = rf"(?-i:{re.escape(name)})(?:\(t\))?"
    if kind == "inputs":
        if re.fullmatch(
            rf"(?:(?:exclude|never use|do not use|omit) (?:input )?{symbol}"
            rf"|(?:input )?{symbol} (?:must not be used|is forbidden|is prohibited))"
            r"(?: (?:in|from) (?:the )?(?:model|equations?))?",
            prompt,
            re.I,
        ):
            return "forbidden"
        if re.fullmatch(
            rf"(?:(?:use|include|incorporate) (?:input )?{symbol}|(?:input )?{symbol} "
            r"(?:is required|must be (?:included|used)))"
            r"(?: (?:in|into) (?:the )?(?:model|equations?))?",
            prompt,
            re.I,
        ):
            return "required"
    elif re.fullmatch(
        rf"(?:(?:keep|constrain) {symbol} (?:to be )?|{symbol} "
        r"(?:is|must remain|must be|shall be|shall remain) )"
        r"(?:non-?negative|at least zero)(?: (?:always|at all times|throughout))?"
        rf"|{symbol} *(?:>=|≥) *0",
        prompt,
        re.I,
    ):
        return "explicit"
    return None


def facts(text: str, targets: list[str], inputs: list[str]) -> dict[str, dict]:
    """Find direct claims with their clause IDs. Preserve contradictory findings."""
    found = {}

    def note(field, value, cite):
        if field in found and found[field]["value"] != value:
            value = "unresolved"
        found.setdefault(field, {"evidence": cite})["value"] = value

    for cite, line in clauses(text).items():
        line = re.sub(r"^(?:[-*]|\d+[.)])\s+", "", line).replace("`", "")
        if re.search(r"\b(?:if|unless|except|depending|provided that)\b", line, re.I):
            continue
        for s in re.split(r";|,\s+but\s+|(?<=[.!])\s+", line, flags=re.I):
            s = " ".join(s.strip().rstrip(".!").split())
            if _QUALIFIED.search(s):
                continue
            if not re.search(r"\b(?:not|never|no|without|avoid)\b", s, re.I):
                if _CAUSAL.match(s):
                    note("causal_initialization", "explicit", cite)
                if _COMMON.fullmatch(s):
                    note("hidden_preparation", "common", cite)
                if _MEASURED.fullmatch(s):
                    note("initial_reading", "explicit", cite)
            use = _ALL.fullmatch(s)
            if use and (use["scope"].lower() != "both" or len(inputs) == 2):
                for name in inputs:
                    note("inputs." + name, "required", cite)
            for group, names in (("inputs", inputs), ("nonnegative", targets)):
                for name in names:
                    value = _named(s, name, group)
                    if value:
                        note(group + "." + name, value, cite)
    return found
