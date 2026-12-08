# SPDX-FileCopyrightText: 2021-2025 The Refinery Authors <https://refinery.tools/>
# SPDX-FileCopyrightText: 2026 zacharyvmm <58368863+zacharyvmm@users.noreply.github.com>
#
# SPDX-License-Identifier: EPL-2.0

"""Refinery JSON model output schemas shared by graph results and HTTP responses."""

from __future__ import annotations

from typing import Annotated, Literal, cast

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class RefineryModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel,
        validate_by_name=True,
        validate_by_alias=True,
        serialize_by_alias=True,
        extra="ignore",
    )


class NodeMetadata(RefineryModel):
    name: str
    simple_name: str
    color: str | None = None
    kind: Literal["default", "atom", "multi"]


class ClassDetail(RefineryModel):
    type: Literal["class"]
    is_abstract: bool
    color: str | None = None


class ComputedDetail(RefineryModel):
    type: Literal["computed"]
    of: str


class ReferenceDetail(RefineryModel):
    type: Literal["reference"]
    is_containment: bool


class AttributeDetail(RefineryModel):
    type: Literal["attribute"]


class OppositeDetail(RefineryModel):
    type: Literal["opposite"]
    of: str
    is_container: bool


class PredicateDetail(RefineryModel):
    type: Literal["pred"]
    kind: Literal["defined", "base", "error", "shadow"]


class FunctionDetail(RefineryModel):
    type: Literal["function"]
    kind: Literal["defined", "base", "shadow"]


class DomainDetail(RefineryModel):
    type: Literal["domain"]
    of: str


RelationDetail = Annotated[
    ClassDetail
    | ComputedDetail
    | ReferenceDetail
    | AttributeDetail
    | OppositeDetail
    | PredicateDetail
    | FunctionDetail
    | DomainDetail,
    Field(discriminator="type"),
]

Visibility = Literal["all", "must", "none"]


class RelationMetadata(RefineryModel):
    name: str
    simple_name: str
    arity: int
    parameter_names: list[str] | None = None
    detail: RelationDetail
    visibility: Visibility | None = None
    data_type: str | None = None


class UnknownValue(RefineryModel):
    unknown: str


class ErrorValue(RefineryModel):
    error: str


TupleElement = int | float | str | UnknownValue | ErrorValue


class JsonOutput(RefineryModel):
    """A (partial or candidate) model in Refinery's JSON output format.

    ``partial_interpretation`` maps each relation name to a list of tuples.
    The first ``arity`` elements of a tuple are indices into ``nodes`` and the
    last element is the logic value (e.g., ``"true"``, ``"unknown"``,
    ``"error"``) or the value of an attribute.
    """

    concreteness: Literal["partial", "candidate"]
    nodes: list[NodeMetadata]
    relations: list[RelationMetadata]
    partial_interpretation: dict[str, list[list[TupleElement]]]

    def relation(self, name: str) -> RelationMetadata:
        """Look up a relation by its qualified or simple name."""
        for relation in self.relations:
            if relation.name == name:
                return relation
        matches = [r for r in self.relations if r.simple_name == name]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise KeyError(name)
        candidates = ", ".join(r.name for r in matches)
        raise KeyError(f"Ambiguous relation name {name!r}: {candidates}")

    def tuples(self, relation: str) -> list[tuple[TupleElement, ...]]:
        """Tuples of ``relation`` with node indices replaced by node names."""
        metadata = self.relation(relation)
        result: list[tuple[TupleElement, ...]] = []
        for raw in self.partial_interpretation.get(metadata.name, []):
            indices = cast(list[int], raw[: metadata.arity])
            nodes = tuple(self.nodes[index].name for index in indices)
            result.append(nodes + tuple(raw[metadata.arity :]))
        return result

    def true_tuples(self, relation: str) -> list[tuple[str, ...]]:
        """Node names of the tuples for which ``relation`` is definitely true."""
        return [cast(tuple[str, ...], t[:-1]) for t in self.tuples(relation) if t[-1] == "true"]

    def tuple_counts(self) -> dict[str, int]:
        """The number of tuples of each relation, largest first.

        Refinery computes and returns every relation in full, so a large count,
        e.g. of a helper predicate with three parameters, usually explains a
        slow request.
        """
        counts = {name: len(tuples) for name, tuples in self.partial_interpretation.items()}
        return dict(sorted(counts.items(), key=lambda item: item[1], reverse=True))
