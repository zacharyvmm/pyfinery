"""Queries on Refinery's own partial-model semantics, in this process.

:func:`query_semantics` answers a query as a server's ``semantics`` does: it
renders the same problem (:func:`~pyfinery._render.render_query_problem`),
builds its partial model with Refinery's ``ModelSemanticsFactory``, and reads
the model's JSON output with the reader the Refinery client uses
(:func:`~pyfinery.http.engine.read_matches`). So it reasons about what only may
hold, which the plain model of :mod:`.engine` can't, and its matches are the
server's.

It is slower than the plain model: each query parses its problem, compiles its
rules and builds a model, as a server does, about as fast as a local server
without the HTTP. :class:`~pyfinery.jvm.JvmEngine` uses it only for what the
plain model refuses.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from typing import Any

from .._instances import Graph
from .._options import Predicate
from .._render import render_metamodel, render_query_problem
from .._results import QueryResult
from .._schema import Schema
from ..errors import InvalidProblemError
from ..http.engine import read_matches
from ..http.models import JsonOutput
from .classes import java
from .compile import _load


def query_semantics(
    schema: Schema,
    graph: Graph,
    rules: Sequence[str],
    predicates: Sequence[Predicate],
    select: Sequence[str],
) -> QueryResult:
    """The matches of ``select`` and the errors over ``graph``, from Refinery's partial model of
    the problem a server's ``semantics`` is sent for it."""
    j = java()
    source = render_query_problem(
        schema, render_metamodel(schema, list(rules)), graph, [], predicates
    )
    injector = j.StandaloneRefinery.getInjector()
    problem = _load(injector, source)
    factory = injector.getInstance(j.ModelSemanticsFactory)
    # As the client asks a server: objects that don't exist, and shadow predicates, left out.
    factory.keepNonExistingObjects(False).keepShadowPredicates(False)
    try:
        semantics = factory.tryCreateSemantics(problem)
    except j.InvalidProblemException as error:
        raise InvalidProblemError(str(error.getMessage())) from None
    try:
        # A model propagation rejects is still read, as a server returns it with the issues
        # (which the client doesn't read): its contradictions are reported as errors.
        saved = injector.getInstance(j.PartialModel2Json).savePartialInterpretation(semantics)
        # UTF-8 bytes, as a server sends them: Java's encoder writes "?" for a lone surrogate,
        # which a Python str can't hold.
        text = bytes(_gson().toJson(saved).getBytes(j.StandardCharsets.UTF_8))
    finally:
        semantics.close()
    return read_matches(JsonOutput.model_validate_json(text), graph, source, select)


@cache
def _gson() -> Any:
    """Gson writing Refinery's JSON output as a server does."""
    j = java()
    builder = j.GsonBuilder()
    j.PartialModelJson.register(builder)
    return builder.create()
