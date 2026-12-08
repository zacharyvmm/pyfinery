# SPDX-FileCopyrightText: 2021-2025 The Refinery Authors <https://refinery.tools/>
# SPDX-FileCopyrightText: 2026 zacharyvmm <58368863+zacharyvmm@users.noreply.github.com>
#
# SPDX-License-Identifier: EPL-2.0

"""Request and response models of the Refinery HTTP API (``/api/v1``).

Ported from the zod schemas in ``dto/`` and ``chat/dto/`` of the official
JavaScript client ``@tools.refinery/client``:
https://github.com/graphs4value/refinery/tree/main/subprojects/client-js/src

Field names are snake_case in Python and camelCase on the wire. Models can be
constructed with either spelling.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import AliasChoices, Field, model_validator

from .._output import (
    AttributeDetail as AttributeDetail,
)
from .._output import (
    ClassDetail as ClassDetail,
)
from .._output import (
    ComputedDetail as ComputedDetail,
)
from .._output import (
    DomainDetail as DomainDetail,
)
from .._output import (
    ErrorValue as ErrorValue,
)
from .._output import (
    FunctionDetail as FunctionDetail,
)
from .._output import (
    JsonOutput as JsonOutput,
)
from .._output import (
    NodeMetadata as NodeMetadata,
)
from .._output import (
    OppositeDetail as OppositeDetail,
)
from .._output import (
    PredicateDetail as PredicateDetail,
)
from .._output import (
    ReferenceDetail as ReferenceDetail,
)
from .._output import (
    RefineryModel as RefineryModel,
)
from .._output import (
    RelationDetail as RelationDetail,
)
from .._output import (
    RelationMetadata as RelationMetadata,
)
from .._output import (
    TupleElement as TupleElement,
)
from .._output import (
    UnknownValue as UnknownValue,
)
from .._output import (
    Visibility as Visibility,
)


def _json_field(**kwargs):
    """``json`` on the wire, ``json_`` in Python (``json`` would shadow a BaseModel method)."""
    return Field(
        validation_alias=AliasChoices("json", "json_"), serialization_alias="json", **kwargs
    )


PartialInterpretationPreservation = Literal["keep", "discard"]


class ProblemInput(RefineryModel):
    source: str


class JsonOutputFormat(RefineryModel):
    enabled: bool = True
    non_existing_objects: PartialInterpretationPreservation = "discard"
    shadow_predicates: PartialInterpretationPreservation = "discard"
    relations: list[str] | None = None
    """Names of the relations to return; all of them if ``None``."""
    excluded_relations: list[str] | None = None
    """Names of the relations to leave out, even if ``relations`` lists them.

    ``relations`` and ``excluded_relations`` need the server of
    :class:`~pyfinery.RefineryServer`'s default image; other servers ignore
    them and return every relation. A relation that is left out can't be
    checked for errors, so :meth:`~pyfinery.Metamodel.validate` and
    :meth:`~pyfinery.Metamodel.query` don't use them.
    """


class SourceOutputFormat(RefineryModel):
    enabled: bool = True


class OutputFormats(RefineryModel):
    """Which outputs the server should return (both are enabled by default)."""

    json_: JsonOutputFormat = _json_field(default_factory=JsonOutputFormat)
    source: SourceOutputFormat = Field(default_factory=SourceOutputFormat)


_SCOPE_PATTERN = re.compile(
    r"^\s*(?P<relation>[^\s+=]+)\s*(?P<incremental>\+?)=\s*"
    r"(?P<lower>\d+)\s*(?:\.\.\s*(?P<upper>\d+|\*))?\s*$"
)


class Scope(RefineryModel):
    """Bounds on the number of objects of a type (or tuples of a relation).

    Equivalent to a ``scope`` declaration in the problem source, e.g.
    ``Scope.parse("File=10..*")`` corresponds to ``scope File = 10..*.``.
    """

    relation: str
    override: bool = False
    incremental: bool = False
    lower_bound: int = Field(default=0, ge=0)
    upper_bound: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check_bounds(self) -> Scope:
        if self.upper_bound is not None and self.lower_bound > self.upper_bound:
            raise ValueError("lower_bound must be less than or equal to upper_bound")
        return self

    @classmethod
    def parse(cls, constraint: str, *, override: bool = False) -> Scope:
        """Parse ``relation=lower..upper`` syntax.

        Accepted forms: ``node=10..20``, ``File=5`` (exactly 5), ``Dir=2..*``
        (no upper bound) and ``Dir+=1..3`` (incremental, i.e., on top of the
        objects already present in the problem).
        """
        match = _SCOPE_PATTERN.match(constraint)
        if match is None:
            raise ValueError(f"Invalid scope constraint: {constraint!r}")
        lower = int(match["lower"])
        upper_text = match["upper"]
        if upper_text is None:
            upper: int | None = lower
        elif upper_text == "*":
            upper = None
        else:
            upper = int(upper_text)
        return cls(
            relation=match["relation"],
            override=override,
            incremental=bool(match["incremental"]),
            lower_bound=lower,
            upper_bound=upper,
        )


class GenerateRequest(RefineryModel):
    input: ProblemInput
    format: OutputFormats = Field(default_factory=OutputFormats)
    scopes: list[Scope] | None = None
    random_seed: int = 1


class GenerateManyRequest(GenerateRequest):
    count: int = Field(default=1, gt=0, le=2**31 - 1)


class SemanticsRequest(RefineryModel):
    input: ProblemInput
    format: OutputFormats = Field(default_factory=OutputFormats)


class TextToModelRequest(RefineryModel):
    metamodel: ProblemInput
    text: str
    format: OutputFormats = Field(default_factory=OutputFormats)


Severity = Literal["error", "warning", "info", "ignore"]


class Issue(RefineryModel):
    description: str
    severity: Severity
    line: int
    column: int
    offset: int
    length: int

    def __str__(self) -> str:
        return f"{self.line}:{self.column}: {self.severity}: {self.description}"


class GenerateResult(RefineryModel):
    """A generated model. ``source`` is the model in Refinery syntax."""

    json_: JsonOutput | None = _json_field(default=None)
    source: str | None = None


class GenerateStatus(RefineryModel):
    message: str


StopReason = Literal["requestFulfilled", "noMoreSolutions", "unsatisfiable", "timeout"]


class GenerateManyResult(RefineryModel):
    stop_reason: StopReason
    models: list[GenerateResult] = Field(default_factory=list, exclude=True)
    """Models received as status updates (filled in by the client)."""


class SemanticsResult(RefineryModel):
    issues: list[Issue]
    json_: JsonOutput | None = _json_field(default=None)


class ConcretizationResult(SemanticsResult):
    source: str | None = None


class ChatMessage(RefineryModel):
    """Status update of the text-to-model chat service."""

    role: Literal["refinery", "assistant"]
    content: str


TextToModelResult = ConcretizationResult


class RequestErrorDetail(RefineryModel):
    property_path: str
    message: str


class ErrorResult(RefineryModel):
    result: Literal[
        "timeout", "cancelled", "requestError", "serverError", "invalidProblem", "unsatisfiable"
    ]
    message: str
    details: list[RequestErrorDetail] | None = None
    issues: list[Issue] | None = None
