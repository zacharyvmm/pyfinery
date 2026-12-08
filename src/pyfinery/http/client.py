# SPDX-FileCopyrightText: 2021-2025 The Refinery Authors <https://refinery.tools/>
# SPDX-FileCopyrightText: 2026 zacharyvmm <58368863+zacharyvmm@users.noreply.github.com>
#
# SPDX-License-Identifier: EPL-2.0

"""Synchronous and asynchronous clients for the Refinery HTTP API.

Ported from ``Refinery.ts``, ``GenericRefinery.ts`` and ``chat/RefineryChat.ts`` of
the official JavaScript client ``@tools.refinery/client``:
https://github.com/graphs4value/refinery/tree/main/subprojects/client-js/src
"""

from __future__ import annotations

import atexit
import copy
import enum
import inspect
import os
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Self

import httpx
from pydantic import BaseModel

from .models import (
    ChatMessage,
    ConcretizationResult,
    GenerateManyRequest,
    GenerateManyResult,
    GenerateRequest,
    GenerateResult,
    GenerateStatus,
    OutputFormats,
    ProblemInput,
    Scope,
    SemanticsRequest,
    SemanticsResult,
    TextToModelRequest,
    TextToModelResult,
)
from .protocol import (
    DEFAULT_TIMEOUT,
    Endpoint,
    EventParser,
    ProblemSource,
    error_from_response,
    normalize_base_url,
    parse_generate_many_status,
    read_source,
    unexpected_end_of_stream,
)

DEFAULT_BASE_URL = "http://localhost:8888/api/v1"
"""API base of a local server, e.g., ``docker run -p 8888:8888 ghcr.io/zacharyvmm/refinery``."""

BASE_URL_ENV = "REFINERY_API_BASE"


class _Unset(enum.Enum):
    """An argument the caller didn't pass."""

    VALUE = enum.auto()


@dataclass(frozen=True, slots=True)
class _SharedClient:
    """The client :meth:`Refinery.shared` made, and the options it was made with."""

    client: Refinery
    timeout: httpx.Timeout
    server_options: dict[str, Any]


_shared_lock = threading.Lock()
_shared: _SharedClient | None = None

_GENERATE = Endpoint("generate", GenerateResult, GenerateStatus.model_validate)
_GENERATE_MANY = Endpoint("generateMany", GenerateManyResult, parse_generate_many_status)
_SEMANTICS = Endpoint("semantics", SemanticsResult)
_CONCRETIZE = Endpoint("concretize", ConcretizationResult)
_TEXT_TO_MODEL = Endpoint("textToModel", TextToModelResult, ChatMessage.model_validate)

type ScopeLike = Scope | str
type StatusCallback[S] = Callable[[S], object]
type AsyncStatusCallback[S] = Callable[[S], object | Awaitable[object]]


def _scopes(scopes: Iterable[ScopeLike] | None) -> list[Scope] | None:
    if scopes is None:
        return None
    return [Scope.parse(s) if isinstance(s, str) else s for s in scopes]


def _generate_request(
    problem: ProblemSource,
    scopes: Iterable[ScopeLike] | None,
    random_seed: int,
    format: OutputFormats | None,
) -> GenerateRequest:
    return GenerateRequest(
        input=ProblemInput(source=read_source(problem)),
        format=format or OutputFormats(),
        scopes=_scopes(scopes),
        random_seed=random_seed,
    )


def _generate_many_request(
    problem: ProblemSource,
    count: int,
    scopes: Iterable[ScopeLike] | None,
    random_seed: int,
    format: OutputFormats | None,
) -> GenerateManyRequest:
    request = _generate_request(problem, scopes, random_seed, format)
    return GenerateManyRequest(**dict(request), count=count)


def _semantics_request(problem: ProblemSource, format: OutputFormats | None) -> SemanticsRequest:
    return SemanticsRequest(
        input=ProblemInput(source=read_source(problem)), format=format or OutputFormats()
    )


def _text_to_model_request(
    metamodel: ProblemSource, text: str, format: OutputFormats | None
) -> TextToModelRequest:
    return TextToModelRequest(
        metamodel=ProblemInput(source=read_source(metamodel)),
        text=text,
        format=format or OutputFormats(),
    )


def _with_models(result: GenerateManyResult, models: list[GenerateResult]) -> GenerateManyResult:
    return result.model_copy(update={"models": models})


class _BaseClient:
    def __init__(
        self,
        base_url: str,
        headers: Mapping[str, str] | None,
    ) -> None:
        self.base_url = normalize_base_url(base_url)
        self._headers = dict(headers or {})

    def _request_args(self, endpoint: str, request: BaseModel) -> dict[str, Any]:
        return {
            "method": "POST",
            "url": f"{self.base_url}/{endpoint}",
            "json": request.model_dump(mode="json", exclude_none=True),
            "headers": {**self._headers, "Accept": "text/event-stream"},
        }


class _SyncClient(_BaseClient):
    def __init__(
        self,
        base_url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: httpx.Timeout | float | None = DEFAULT_TIMEOUT,
        http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__(base_url, headers)
        self._owns_http_client = http_client is None
        self._http = http_client or httpx.Client(timeout=timeout)

    def close(self) -> None:
        if self._owns_http_client:
            self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _stream(
        self,
        endpoint: Endpoint,
        request: BaseModel,
    ) -> Iterator[Any]:
        """Yield status updates followed by the final result.

        Closing the iterator early disconnects, which cancels the server-side task.
        """
        result: Any = None
        with self._http.stream(**self._request_args(endpoint.path, request)) as response:
            if not response.is_success:
                response.read()
                raise error_from_response(response)
            events = EventParser(endpoint)
            for line in response.iter_lines():
                event = events.feed(line)
                if event is None:
                    continue
                if event.kind == "success":
                    result = event.value
                    break
                yield event.value
            else:
                result = events.finish()
        # Yield the result only after the connection was released.
        if result is None:
            raise unexpected_end_of_stream()
        yield result

    def _run(
        self,
        stream: Iterator[Any],
        on_status: StatusCallback[Any] | None,
    ) -> Any:
        last: Any = None
        for item in stream:
            if last is not None and on_status is not None:
                on_status(last)
            last = item
        return last


def _copy_timeout(timeout: httpx.Timeout | float | None) -> httpx.Timeout:
    if isinstance(timeout, httpx.Timeout):
        return httpx.Timeout(
            connect=timeout.connect,
            read=timeout.read,
            write=timeout.write,
            pool=timeout.pool,
        )
    return httpx.Timeout(timeout)


def _snapshot_option(value: Any) -> Any:
    """Detach mutable containers and normalize read-only mappings (such as ``MappingProxyType``)
    so saved options can be compared reliably without breaking on non-deepcopyable mappings."""
    if isinstance(value, Mapping):
        return {key: _snapshot_option(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_snapshot_option(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_snapshot_option(item) for item in value)
    if isinstance(value, set):
        return {_snapshot_option(item) for item in value}
    if isinstance(value, frozenset):
        return frozenset(_snapshot_option(item) for item in value)
    if isinstance(value, httpx.Timeout):
        return _copy_timeout(value)
    return copy.deepcopy(value)


def _start_shared(
    timeout: httpx.Timeout | float | None | _Unset, server_options: dict[str, Any]
) -> _SharedClient:
    chosen_timeout = _copy_timeout(DEFAULT_TIMEOUT if timeout is _Unset.VALUE else timeout)
    saved_options = _snapshot_option(server_options)
    base_url = os.environ.get(BASE_URL_ENV)
    if not base_url:
        from .server import RefineryServer  # which imports this module

        server = RefineryServer(**server_options).start()
        atexit.register(server.stop)
        base_url = server.base_url
    client = Refinery(base_url, timeout=chosen_timeout)
    return _SharedClient(client, chosen_timeout, saved_options)


def _conflicting_option_names(
    shared: _SharedClient,
    timeout: httpx.Timeout | float | None | _Unset,
    server_options: dict[str, Any],
) -> list[str]:
    conflicts: list[str] = []
    if timeout is not _Unset.VALUE and _copy_timeout(timeout) != shared.timeout:
        conflicts.append("timeout")
    normalized = _snapshot_option(server_options) if server_options else {}
    if normalized and normalized != shared.server_options:
        all_keys = set(normalized) | set(shared.server_options)
        for key in sorted(all_keys):
            in_both = key in normalized and key in shared.server_options
            if not in_both or normalized[key] != shared.server_options[key]:
                conflicts.append(key)
    return conflicts


def _check_shared_options(
    shared: _SharedClient,
    timeout: httpx.Timeout | float | None | _Unset,
    server_options: dict[str, Any],
) -> None:
    conflicts = _conflicting_option_names(shared, timeout, server_options)
    if not conflicts:
        return
    # Name only the differing keys: server options such as ``env`` may hold secrets.
    names = ", ".join(conflicts)
    raise ValueError(
        f"Refinery.shared() already made its client with different options ({names}); "
        "pass the same options or none, or make a Refinery of your own"
    )


class Refinery(_SyncClient):
    """Client for a Refinery server.

    >>> with Refinery("http://localhost:8888/api/v1") as refinery:
    ...     result = refinery.generate(problem_source, scopes=["node=10..20"])
    ...     print(result.source)

    ``base_url`` defaults to the ``REFINERY_API_BASE`` environment variable or
    a local server on port 8888.

    All methods take the problem either as source text (``str``) or as a path
    to a ``.problem`` file (:class:`os.PathLike`), and raise a subclass of
    :class:`~pyfinery.RefineryError` if the server reports an error (e.g.,
    :class:`~pyfinery.UnsatisfiableError`).
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: httpx.Timeout | float | None = DEFAULT_TIMEOUT,
        http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__(
            base_url or os.environ.get(BASE_URL_ENV, DEFAULT_BASE_URL),
            headers=headers,
            timeout=timeout,
            http_client=http_client,
        )

    @classmethod
    def shared(
        cls,
        *,
        timeout: httpx.Timeout | float | None | _Unset = _Unset.VALUE,
        **server_options: Any,
    ) -> Refinery:
        """A client shared by the whole process, for code that just needs a server.

        >>> Refinery.shared(semantics_timeout=600_000, timeout=None).semantics(source)

        The server at ``REFINERY_API_BASE`` if it is set; otherwise a
        :class:`~pyfinery.RefineryServer` started with ``server_options`` (e.g.,
        ``image=...``, ``semantics_timeout=...``) the first time it is needed,
        and stopped when the process exits. Set ``REFINERY_API_BASE`` to have
        processes, such as parallel test workers, share one server.

        Every call returns the same client, from any thread. Later calls may pass
        no options or the first call's; other options raise :class:`ValueError`,
        since the client already exists. Don't close the client.
        """
        global _shared
        with _shared_lock:
            if _shared is None:
                _shared = _start_shared(timeout, server_options)
            else:
                _check_shared_options(_shared, timeout, server_options)
            return _shared.client

    def stream_generate(
        self,
        problem: ProblemSource,
        *,
        scopes: Iterable[ScopeLike] | None = None,
        random_seed: int = 1,
        format: OutputFormats | None = None,
    ) -> Iterator[GenerateStatus | GenerateResult]:
        """Generate a model, yielding progress messages and finally the model."""
        request = _generate_request(problem, scopes, random_seed, format)
        return self._stream(_GENERATE, request)

    def generate(
        self,
        problem: ProblemSource,
        *,
        scopes: Iterable[ScopeLike] | None = None,
        random_seed: int = 1,
        format: OutputFormats | None = None,
        on_status: StatusCallback[GenerateStatus] | None = None,
    ) -> GenerateResult:
        """Generate a consistent concrete model from a partial model.

        ``scopes`` add (or with ``Scope(override=True)`` replace) ``scope``
        declarations, e.g. ``["node=10..20", "File=3..*"]``. Generation is
        deterministic for a given ``random_seed``.
        """
        stream = self.stream_generate(
            problem, scopes=scopes, random_seed=random_seed, format=format
        )
        return self._run(stream, on_status)

    def stream_generate_many(
        self,
        problem: ProblemSource,
        count: int,
        *,
        scopes: Iterable[ScopeLike] | None = None,
        random_seed: int = 1,
        format: OutputFormats | None = None,
    ) -> Iterator[GenerateStatus | GenerateResult | GenerateManyResult]:
        """Generate up to ``count`` models, yielding each model as it is found.

        Yields :class:`GenerateStatus` progress messages, a
        :class:`GenerateResult` per model, and finally a
        :class:`GenerateManyResult` with the stop reason (its ``models`` list
        is left empty when streaming).
        """
        request = _generate_many_request(problem, count, scopes, random_seed, format)
        return self._stream(_GENERATE_MANY, request)

    def generate_many(
        self,
        problem: ProblemSource,
        count: int,
        *,
        scopes: Iterable[ScopeLike] | None = None,
        random_seed: int = 1,
        format: OutputFormats | None = None,
        on_status: StatusCallback[GenerateStatus | GenerateResult] | None = None,
    ) -> GenerateManyResult:
        """Generate up to ``count`` distinct models.

        Fewer models are returned if the server runs out of solutions or time;
        check ``stop_reason``.
        """
        models: list[GenerateResult] = []

        def collect(status: GenerateStatus | GenerateResult) -> None:
            if isinstance(status, GenerateResult):
                models.append(status)
            if on_status is not None:
                on_status(status)

        stream = self.stream_generate_many(
            problem, count, scopes=scopes, random_seed=random_seed, format=format
        )
        return _with_models(self._run(stream, collect), models)

    def semantics(
        self, problem: ProblemSource, *, format: OutputFormats | None = None
    ) -> SemanticsResult:
        """Compute the partial model described by the problem, without generation."""
        request = _semantics_request(problem, format)
        return self._run(self._stream(_SEMANTICS, request), None)

    def concretize(
        self, problem: ProblemSource, *, format: OutputFormats | None = None
    ) -> ConcretizationResult:
        """Turn the partial model into a concrete one by resolving unknowns to false."""
        request = _semantics_request(problem, format)
        return self._run(self._stream(_CONCRETIZE, request), None)


class RefineryChat(_SyncClient):
    """Client for Refinery's text-to-model chat service (``chatURL`` of the server)."""

    def stream_text_to_model(
        self,
        metamodel: ProblemSource,
        text: str,
        *,
        format: OutputFormats | None = None,
    ) -> Iterator[ChatMessage | TextToModelResult]:
        request = _text_to_model_request(metamodel, text, format)
        return self._stream(_TEXT_TO_MODEL, request)

    def text_to_model(
        self,
        metamodel: ProblemSource,
        text: str,
        *,
        format: OutputFormats | None = None,
        on_status: StatusCallback[ChatMessage] | None = None,
    ) -> TextToModelResult:
        """Build an instance model of ``metamodel`` from a natural language description."""
        return self._run(self.stream_text_to_model(metamodel, text, format=format), on_status)


class _AsyncClient(_BaseClient):
    def __init__(
        self,
        base_url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: httpx.Timeout | float | None = DEFAULT_TIMEOUT,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(base_url, headers)
        self._owns_http_client = http_client is None
        self._http = http_client or httpx.AsyncClient(timeout=timeout)

    async def aclose(self) -> None:
        if self._owns_http_client:
            await self._http.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def _stream(
        self,
        endpoint: Endpoint,
        request: BaseModel,
    ) -> AsyncIterator[Any]:
        result: Any = None
        async with self._http.stream(**self._request_args(endpoint.path, request)) as response:
            if not response.is_success:
                await response.aread()
                raise error_from_response(response)
            events = EventParser(endpoint)
            async for line in response.aiter_lines():
                event = events.feed(line)
                if event is None:
                    continue
                if event.kind == "success":
                    result = event.value
                    break
                yield event.value
            else:
                result = events.finish()
        if result is None:
            raise unexpected_end_of_stream()
        yield result

    async def _run(
        self,
        stream: AsyncIterator[Any],
        on_status: AsyncStatusCallback[Any] | None,
    ) -> Any:
        last: Any = None
        async for item in stream:
            if last is not None and on_status is not None:
                outcome = on_status(last)
                if inspect.isawaitable(outcome):
                    await outcome
            last = item
        return last


class AsyncRefinery(_AsyncClient):
    """Asynchronous variant of :class:`Refinery` with the same methods.

    Cancelling the awaiting task (or closing a ``stream_*`` iterator)
    disconnects, which cancels the server-side task. Use
    :func:`contextlib.aclosing` when breaking out of a ``stream_*`` loop early.
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: httpx.Timeout | float | None = DEFAULT_TIMEOUT,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            base_url or os.environ.get(BASE_URL_ENV, DEFAULT_BASE_URL),
            headers=headers,
            timeout=timeout,
            http_client=http_client,
        )

    def stream_generate(
        self,
        problem: ProblemSource,
        *,
        scopes: Iterable[ScopeLike] | None = None,
        random_seed: int = 1,
        format: OutputFormats | None = None,
    ) -> AsyncIterator[GenerateStatus | GenerateResult]:
        request = _generate_request(problem, scopes, random_seed, format)
        return self._stream(_GENERATE, request)

    async def generate(
        self,
        problem: ProblemSource,
        *,
        scopes: Iterable[ScopeLike] | None = None,
        random_seed: int = 1,
        format: OutputFormats | None = None,
        on_status: AsyncStatusCallback[GenerateStatus] | None = None,
    ) -> GenerateResult:
        stream = self.stream_generate(
            problem, scopes=scopes, random_seed=random_seed, format=format
        )
        return await self._run(stream, on_status)

    def stream_generate_many(
        self,
        problem: ProblemSource,
        count: int,
        *,
        scopes: Iterable[ScopeLike] | None = None,
        random_seed: int = 1,
        format: OutputFormats | None = None,
    ) -> AsyncIterator[GenerateStatus | GenerateResult | GenerateManyResult]:
        request = _generate_many_request(problem, count, scopes, random_seed, format)
        return self._stream(_GENERATE_MANY, request)

    async def generate_many(
        self,
        problem: ProblemSource,
        count: int,
        *,
        scopes: Iterable[ScopeLike] | None = None,
        random_seed: int = 1,
        format: OutputFormats | None = None,
        on_status: AsyncStatusCallback[GenerateStatus | GenerateResult] | None = None,
    ) -> GenerateManyResult:
        models: list[GenerateResult] = []

        async def collect(status: GenerateStatus | GenerateResult) -> None:
            if isinstance(status, GenerateResult):
                models.append(status)
            if on_status is not None:
                outcome = on_status(status)
                if inspect.isawaitable(outcome):
                    await outcome

        stream = self.stream_generate_many(
            problem, count, scopes=scopes, random_seed=random_seed, format=format
        )
        return _with_models(await self._run(stream, collect), models)

    async def semantics(
        self, problem: ProblemSource, *, format: OutputFormats | None = None
    ) -> SemanticsResult:
        request = _semantics_request(problem, format)
        return await self._run(self._stream(_SEMANTICS, request), None)

    async def concretize(
        self, problem: ProblemSource, *, format: OutputFormats | None = None
    ) -> ConcretizationResult:
        request = _semantics_request(problem, format)
        return await self._run(self._stream(_CONCRETIZE, request), None)


class AsyncRefineryChat(_AsyncClient):
    """Asynchronous variant of :class:`RefineryChat`."""

    def stream_text_to_model(
        self,
        metamodel: ProblemSource,
        text: str,
        *,
        format: OutputFormats | None = None,
    ) -> AsyncIterator[ChatMessage | TextToModelResult]:
        request = _text_to_model_request(metamodel, text, format)
        return self._stream(_TEXT_TO_MODEL, request)

    async def text_to_model(
        self,
        metamodel: ProblemSource,
        text: str,
        *,
        format: OutputFormats | None = None,
        on_status: AsyncStatusCallback[ChatMessage] | None = None,
    ) -> TextToModelResult:
        return await self._run(self.stream_text_to_model(metamodel, text, format=format), on_status)
