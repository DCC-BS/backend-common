"""Base agent with comprehensive pydantic AI features."""

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypedDict, cast

import httpx2
from openai import AsyncOpenAI
from pydantic_ai import (
    Agent,
    AgentRunResult,
    AgentRunResultEvent,
    AgentStreamEvent,
    PartDeltaEvent,
    PartStartEvent,
    UserContent,
)
from pydantic_ai.agent import NoneType
from pydantic_ai.messages import TextPart, TextPartDelta
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.result import StreamedRunResult
from pydantic_ai.retries import AsyncHTTPX2TenacityTransport, RetryConfig, wait_retry_after
from pydantic_ai.usage import RunUsage
from tenacity import (
    retry_if_exception_type,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from dcc_backend_common.config.app_config import LlmConfig
from dcc_backend_common.logger import get_logger, get_usage_logger
from dcc_backend_common.usage_tracking import log_llm_call

from .postprocessing import PostprocessingContext, replace_eszett, trim_text

logger = get_logger(__name__)
usage_logger = get_usage_logger()

type UserPrompt = str | Sequence[UserContent] | None
type Preprocessor = Callable[[Any, PostprocessingContext], Any]

# Sentinel context for non-streaming (complete) output.
_FINAL = PostprocessingContext(is_partial=False, index=0)

# 4xx statuses whose cause is transient, so a later attempt can legitimately differ:
# the request was too slow (408), raced another one (409), arrived too early for a
# replayed early-data handshake (425), or was rate limited (429). Every other 4xx is a
# statement about the request itself and will be answered identically forever.
# 5xx is retryable wholesale and is handled by the ``>= 500`` check below.
_RETRYABLE_CLIENT_ERRORS = frozenset({408, 409, 425, 429})


@dataclass(frozen=True)
class _AbortedResponse:
    """Minimal response stand-in for a run that never produced a final response."""

    parts: tuple[()] = ()
    finish_reason: None = None


@dataclass(frozen=True)
class _AbortedRun:
    """Duck-typed ``log_llm_call`` input carrying only the usage accrued so far."""

    usage: Any
    response: _AbortedResponse = _AbortedResponse()


def _validate_response(response: httpx2.Response) -> None:
    """Raise only for statuses worth another attempt; let the rest through untouched.

    ``raise_for_status()`` would be the obvious body here, and it is wrong for two
    reasons that share one cause. Any exception raised inside the HTTP client stack that is
    not the OpenAI SDK's own ``APIStatusError`` gets reclassified by the SDK as
    ``APIConnectionError``, which pydantic-ai surfaces as ``ModelAPIError: Connection
    error.`` So raising here on a 400 both burns ``llm_max_retries`` attempts on a
    verdict that cannot change, and replaces the server's explanation of what was wrong
    with the request with a message that points at the network instead.

    Returning normally hands the response back to the SDK, which reads the body and
    raises ``APIStatusError`` itself; pydantic-ai maps that to ``ModelHTTPError``
    carrying the status code and the body. A caller debugging a rejected request gets
    the server's own words.

    Retryable statuses still raise, because raising is what drives the tenacity loop.
    Those exhaust into the same ``Connection error.`` message, which is a fair
    description of a model that stayed unavailable across every attempt.
    """
    status = response.status_code
    if status < 400:
        return
    if status >= 500 or status in _RETRYABLE_CLIENT_ERRORS:
        response.raise_for_status()


class BaseAgent[DepsType, OutputType](ABC):
    """Abstract base class for reusable pydantic AI agents with full feature support."""

    def __init__(
        self,
        config: LlmConfig,
        deps_type: type[DepsType] | None = None,
        output_type: type[OutputType] | None = None,
        enable_thinking: bool = False,
    ):
        self.config = config
        self._enable_thinking = enable_thinking

        self.deps_type: type[Any] = deps_type if deps_type is not None else NoneType
        self.output_type: type[Any] = output_type if output_type is not None else str

        self._model_settings: OpenAIChatModelSettings = OpenAIChatModelSettings(
            timeout=config.llm_timeout,
            extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}},
        )
        if enable_thinking:
            self._model_settings["openai_reasoning_effort"] = "medium"

        # Cache once; depends only on output_type (immutable after __init__).
        self._postprocessors: list[Preprocessor] = self._get_postprocessors()
        self._stream_postprocessors: list[Preprocessor] = self._get_stream_postprocessors()

        # Build the OpenAI client explicitly with max_retries=0 so the SDK's built-in
        # retry layer does not multiply with AsyncHTTPX2TenacityTransport (e.g. 3 x 3 = 9 attempts).
        # Retries are handled solely by tenacity, which also honours Retry-After.
        self._openai_client = AsyncOpenAI(
            base_url=config.llm_url,
            api_key=config.llm_api_key,
            http_client=cast(Any, self._build_http_client()),
            max_retries=0,
        )
        provider = OpenAIProvider(openai_client=self._openai_client)

        profile = OpenAIModelProfile(
            openai_chat_supports_multiple_system_messages=False,
            openai_supports_strict_tool_definition=False,
            supports_json_schema_output=True,
            openai_responses_requires_function_call_status_none=True,
            thinking_always_enabled=enable_thinking,
        )

        self._model = OpenAIChatModel(
            config.llm_model,
            provider=provider,
            profile=profile,
        )

        self._agent = self.create_agent(self._model)

    def _build_http_client(self) -> httpx2.AsyncClient:
        """httpx2 client with tenacity retries for transient vLLM / network errors.

        Retries on transport errors, 5xx, and the transient 4xx statuses listed in
        ``_RETRYABLE_CLIENT_ERRORS`` — with one exception noted below. Honors the
        ``Retry-After`` header on rate limits, falling back to exponential backoff.
        Retry count comes from ``config.llm_max_retries``.

        Other 4xx responses are deliberately *not* retried and not raised here; see
        :func:`_validate_response` for why that is what makes the server's own error
        message reach the caller.

        **Not** retried: :class:`httpx2.ConnectError`. Nothing is listening on the other
        end, and no amount of backoff changes that. Retrying it converts "the model is
        down" from something the caller can report immediately into seconds of delay per
        call, paid again for every call the caller goes on to make. A caller that wants
        to ride out a rolling restart of the model should retry at its own level, where
        it can also decide to abandon the whole job instead of paying the cost per
        request.

        :class:`httpx2.ConnectTimeout` is deliberately unaffected: it derives from
        ``TimeoutException``, not from ``ConnectError``, so it stays retried — a
        connection accepted slowly is exactly the transient case worth waiting out.
        """
        transport = AsyncHTTPX2TenacityTransport(
            config=RetryConfig(
                # Retry all TransportError except ConnectError. Using an exclusion rather
                # than an allowlist ensures transient issues like RemoteProtocolError
                # (dropped keepalives on pooled connections) stay retried.
                retry=retry_if_exception_type((httpx2.HTTPStatusError, httpx2.TransportError))
                & retry_if_not_exception_type(httpx2.ConnectError),
                wait=wait_retry_after(
                    fallback_strategy=wait_exponential(multiplier=1, max=60),
                    max_wait=300,
                ),
                # +1: N retries == N+1 total attempts.
                stop=stop_after_attempt(self.config.llm_max_retries + 1),
                reraise=True,
            ),
            validate_response=_validate_response,
        )
        return httpx2.AsyncClient(transport=transport, timeout=self.config.llm_timeout)

    def _get_postprocessors(self) -> list[Preprocessor]:
        """Override to customise the postprocessing pipeline."""
        postprocessors: list[Preprocessor] = [replace_eszett]
        if self.output_type is str:
            postprocessors.append(trim_text)
        return postprocessors

    def _get_stream_postprocessors(self) -> list[Preprocessor]:
        """Override for per-delta streaming postprocessors. Default: all except trim_text."""
        return [p for p in self._postprocessors if p is not trim_text]

    def process_prompt(self, prompt: UserPrompt, deps: DepsType | None) -> UserPrompt:
        """Override to transform the prompt before it is sent to the model."""
        return prompt

    def _extract_model_settings(self, kwargs: dict[str, Any]) -> OpenAIChatModelSettings:
        """Pop model_settings from kwargs and deep-merge with the instance-level settings."""
        user_ms = kwargs.pop("model_settings", {})
        merged: dict[str, Any] = {**self._model_settings, **user_ms}
        # Deep-merge extra_body so chat_template_kwargs (enable_thinking) is never silently dropped.
        if "extra_body" in user_ms and "extra_body" in self._model_settings:
            instance_body = cast(dict[str, Any], self._model_settings["extra_body"])
            user_body = cast(dict[str, Any], user_ms["extra_body"])
            merged["extra_body"] = {**instance_body, **user_body}
        return cast(OpenAIChatModelSettings, merged)

    def _postprocess(self, output: Any) -> Any:
        for processor in self._postprocessors:
            output = processor(output, _FINAL)
        return output

    def _log_result[TOutput](self, result: AgentRunResult[TOutput] | StreamedRunResult[DepsType, TOutput]):
        log_llm_call(result, model=self._model.model_name)

    @abstractmethod
    def create_agent(self, model: Model) -> Agent[DepsType, OutputType]: ...

    async def run(self, user_prompt: UserPrompt = None, deps: DepsType | None = None, **kwargs: Any) -> OutputType:
        """Run the agent and return the postprocessed output."""
        ms = self._extract_model_settings(kwargs)
        result = await self._agent.run(  # ty: ignore[no-matching-overload]
            user_prompt=self.process_prompt(user_prompt, deps), deps=deps, model_settings=ms, **kwargs
        )
        self._log_result(result)
        return self._postprocess(result.output)

    async def run_stream_text(
        self,
        user_prompt: UserPrompt = None,
        deps: DepsType | None = None,
        delta: bool = True,
        **kwargs: Any,
    ) -> AsyncGenerator[str, None]:
        """Stream text chunks. _stream_postprocessors (e.g. replace_eszett, but not trim_text) are applied per chunk. AgentRunResultEvent is not postprocessed here."""
        generator = self.run_stream_events(user_prompt=user_prompt, deps=deps, **kwargs)

        result_text: str = ""

        async for event in generator:
            # The first piece of a text part arrives in PartStartEvent (event.part.content);
            # subsequent pieces arrive as PartDeltaEvent. Both must be emitted.
            chunk: str | None = None
            if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                chunk = event.part.content
            elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
                chunk = event.delta.content_delta

            if not chunk:
                continue

            for p in self._stream_postprocessors:
                chunk = p(chunk, _FINAL)
            if not delta:
                result_text += chunk
                yield result_text
            else:
                yield chunk

    async def stream_list[T](
        self,
        user_prompt: UserPrompt = None,
        deps: DepsType | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[T, None]:
        """Stream list items progressively. Each emission is the latest state of the last item; callers receive partial updates as each item is built, then new emissions as each subsequent item starts."""
        ms = self._extract_model_settings(kwargs)

        class Container(TypedDict):
            list: list[T]

        async with self._agent.run_stream(  # ty: ignore[no-matching-overload]
            user_prompt=self.process_prompt(user_prompt, deps),
            output_type=Container,
            deps=deps,
            model_settings=ms,
            **kwargs,
        ) as result:
            async for chunk in result.stream_output():
                if chunk["list"]:
                    yield self._postprocess(chunk["list"][-1])

            self._log_result(result)

    async def run_stream_output(
        self,
        user_prompt: UserPrompt = None,
        deps: DepsType | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[Any, None]:
        """Stream raw structured output chunks as they are validated."""
        ms = self._extract_model_settings(kwargs)

        async with self._agent.run_stream(  # ty: ignore[no-matching-overload]
            user_prompt=self.process_prompt(user_prompt, deps), deps=deps, model_settings=ms, **kwargs
        ) as result:
            async for chunk in result.stream_output():
                yield self._postprocess(chunk)

            self._log_result(result)

    async def run_stream_events(
        self,
        user_prompt: UserPrompt = None,
        deps: DepsType | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[AgentStreamEvent | AgentRunResultEvent[OutputType]]:
        """Stream raw pydantic-ai events. No postprocessing; use run() for a postprocessed final result.

        Usage is logged exactly once: from the final AgentRunResultEvent when the run
        completes, or — if the consumer stops early, as an SSE client that disconnects
        does — from the usage accrued up to that point, so abandoned runs are still
        accounted for.
        """
        ms = self._extract_model_settings(kwargs)
        usage = kwargs.pop("usage", None)
        if usage is None:
            usage = RunUsage()
        logged = False

        try:
            async with self._agent.run_stream_events(  # ty: ignore[no-matching-overload]
                user_prompt=self.process_prompt(user_prompt, deps),
                deps=deps,
                model_settings=ms,
                usage=usage,
                **kwargs,
            ) as stream:
                async for event in stream:
                    if isinstance(event, AgentRunResultEvent):
                        self._log_result(event.result)
                        logged = True
                    yield event
        finally:
            if not logged:
                log_llm_call(_AbortedRun(usage=usage), model=self._model.model_name)

    async def close(self) -> None:
        """Close the underlying OpenAI client and release resources."""
        await self._openai_client.close()

    async def cleanup(self) -> None:
        """Close the underlying OpenAI client and release resources. Alias for :meth:`close`."""
        await self.close()
