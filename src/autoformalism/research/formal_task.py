"""Versioned input for a fully specified, open-loop discovery task.

The runtime receives roles, permissions and scientific predicates. An external
review can cite their source in a public document. Neither an experiment ID,
a fitting method, a numerical tolerance nor an equation belongs in this schema.
"""

from __future__ import annotations

import json
import re
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from autoformalism.research.common_prompt import _roles

HEADER = "AUTOFORMALISM-TASK/1"
Name = Annotated[str, Field(pattern=r"^[a-zA-Z_][a-zA-Z_0-9]*$")]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Channel(Record):
    name: Name
    role: Literal["targets", "external_inputs", "auxiliaries", "fixed_covariates"]
    unit: str
    domain: Literal["positive", "nonnegative", "unspecified"] = "unspecified"
    use: Literal["required", "optional", "excluded"] | None = None

    @model_validator(mode="after")
    def permissions(self) -> Self:
        if (self.role == "external_inputs") != (self.use is not None):
            raise ValueError("Exactly the external inputs need explicit use policies")
        if self.role != "targets" and self.domain != "unspecified":
            raise ValueError("Only target domains are supported")
        return self


class Path(Record):
    kind: Literal["path", "memory", "delayed_path"]
    source: Name
    target: Name


class Removal(Record):
    """Delayed regulation of a measured total or an unobserved stock loss."""

    kind: Literal["delayed_removal"]
    source: Name
    stock: Name
    measured_rate: Name | None
    baseline: Name


class Assignment(Record):
    transport: Name
    source_driver: Name
    exchange_driver: Name
    source_auxiliary: Name | None
    exchange_auxiliary: Name | None


class Balance(Record):
    kind: Literal["transport_source_exchange"]
    target: Name
    roles: Assignment | None


class Feedback(Record):
    kind: Literal["persistent_nonlinear_feedback"]
    source: Name
    target: Name


class Store(Record):
    inflow: Name
    area: Name
    threshold: Name


class Upstream(Store):
    initial: Name


class Storage(Record):
    """A local accumulation with a threshold outlet and optional directed transfer."""

    kind: Literal["threshold_storage"]
    target: Name
    local: Store
    upstream: Upstream | None
    context: list[Name] = Field(default_factory=list)


Mechanism = Annotated[
    Path | Removal | Balance | Feedback | Storage, Field(discriminator="kind")
]


class Task(Record):
    """Parameters and initialization rules are shared across all events."""

    channels: list[Channel] = Field(min_length=2)
    initialization: Literal[
        "common_hidden_preparation", "shared_causal_initialization", "observed_initial"
    ]
    mechanisms: list[Mechanism] = Field(min_length=1)
    interpolation: Literal["piecewise_linear"]
    target_access: Literal["initial_only"]
    supplied_histories: Literal["inputs_and_auxiliaries"]
    parameters: Literal["shared"]
    observation_error: Literal["unspecified"]

    def names(self, role: str) -> list[str]:
        return [c.name for c in self.channels if c.role == role]

    def inputs(self, use: str) -> list[str]:
        return [c.name for c in self.channels if c.use == use]

    @property
    def roles(self) -> dict[str, list[str]]:
        return {
            k: self.names(k)
            for k in ("targets", "external_inputs", "auxiliaries", "fixed_covariates")
        }

    @property
    def domains(self) -> dict[str, str]:
        return {c.name: c.domain for c in self.channels if c.role == "targets"}

    @property
    def unassigned(self) -> bool:
        first = self.mechanisms[0]
        return isinstance(first, Feedback) or (
            isinstance(first, Balance) and first.roles is None
        )

    @model_validator(mode="after")
    def bindings(self) -> Self:
        names = {v.name for v in self.channels}
        targets = set(self.names("targets"))
        supplied = set(self.names("external_inputs")) - set(self.inputs("excluded"))
        aux = set(self.names("auxiliaries"))
        fixed = set(self.names("fixed_covariates"))
        if len(names) != len(self.channels) or not targets:
            raise ValueError("Need unique channel names and at least one target")
        if len({m.model_dump_json() for m in self.mechanisms}) != len(self.mechanisms):
            raise ValueError("Repeated mechanism")
        if sum(isinstance(m, Removal) for m in self.mechanisms) > 1:
            raise ValueError("Multiple regulated losses are unsupported")
        for m in self.mechanisms:
            if isinstance(m, Path):
                if (
                    m.source not in supplied | aux | targets
                    or m.target not in targets
                    or m.source == m.target
                ):
                    raise ValueError("Invalid pathway endpoints")
            elif isinstance(m, Removal):
                if (
                    {m.stock, m.source} - targets
                    or m.stock == m.source
                    or m.baseline not in aux
                    or (
                        m.measured_rate is not None
                        and m.measured_rate not in targets - {m.stock, m.source}
                    )
                ):
                    raise ValueError("Invalid regulated loss")
            else:
                if len(self.mechanisms) != 1 or targets != {m.target}:
                    raise ValueError(
                        "Expected a single complete balance or feedback task"
                    )
                if isinstance(m, Storage):
                    self._stores(m, supplied, fixed)
                else:
                    self._coupling(m, supplied, aux)
        store = isinstance(self.mechanisms[0], Storage)
        if store != (self.initialization == "observed_initial") or (
            fixed and not store
        ):
            raise ValueError("Unsupported initialization or fixed channel binding")
        return self

    def _coupling(self, m: Balance | Feedback, inputs: set, aux: set) -> None:
        if self.initialization != "common_hidden_preparation" or set(
            self.inputs("required")
        ) != set(self.names("external_inputs")):
            raise ValueError("Need shared preparation and required drivers")
        if isinstance(m, Feedback):
            if inputs != {m.source} or aux:
                raise ValueError("Expected one feedback driver without auxiliaries")
        elif a := m.roles:
            assignments = [a.transport, a.source_driver, a.exchange_driver]
            extra = [x for x in (a.source_auxiliary, a.exchange_auxiliary) if x]
            if (
                set(assignments) != inputs
                or len(inputs) != 3
                or set(extra) != aux
                or len(extra) != len(aux)
            ):
                raise ValueError(
                    "Balance bindings must cover the supplied channels once"
                )
        if self.unassigned and self.domains[m.target] != "unspecified":
            raise ValueError("The free assignment solver cannot certify a target bound")

    def _stores(self, m: Storage, inputs: set, fixed: set) -> None:
        levels = [*m.context, m.local.area, m.local.threshold]
        inflows = [m.local.inflow]
        if u := m.upstream:
            levels.extend((u.area, u.threshold, u.initial))
            inflows.append(u.inflow)
        if (
            set(inflows) != inputs
            or len(inflows) != len(inputs)
            or set(inflows) != set(self.inputs("required"))
            or len(set(levels)) != len(levels)
            or set(levels) - fixed
            or self.domains[m.target] != "nonnegative"
            or self.names("auxiliaries")
            or (u and (set(levels) != fixed or self.inputs("excluded")))
        ):
            raise ValueError("Incomplete or conflicting storage roles")

    def encode(self, source: str) -> str:
        """Bind the source document for provenance, outside the task semantics."""
        if not re.fullmatch("[a-f0-9]{64}", source):
            raise ValueError("Invalid source document digest")
        body = json.dumps(
            self.model_dump(exclude_defaults=True),
            sort_keys=True,
            separators=(",", ":"),
        )
        return HEADER + "\n" + source + "\n" + body


def marked(text: str) -> bool:
    return text.lstrip().startswith("AUTOFORMALISM-TASK/")


def decode(text: str, rows: list[dict]) -> Task:
    """Reject ambiguous encodings, unknown versions and non-training rows."""
    version, _, rest = text.partition("\n")
    if version != HEADER:
        raise ValueError("Unknown formal task version")
    source, _, body = rest.partition("\n")
    task = Task.model_validate_json(body)
    if text != task.encode(source):
        raise ValueError("Noncanonical formal task or duplicate fields")
    if _roles(rows) != {k: sorted(v) for k, v in task.roles.items()}:
        raise ValueError("Formal roles disagree with the training packet")
    return task
