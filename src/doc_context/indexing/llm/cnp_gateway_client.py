"""LLMClient for the CNP Assurances LLM gateway (Azure OpenAI models behind Kong).

The gateway is OpenAI-compatible (``/chat/completions``) but needs the internal libraries
``cnp-oauth-utils`` (OAuth2 client_credentials token) and ``cnp-worker`` (``LlmHandler``,
which returns an ``openai`` client already configured with URL, token and SSL). These
packages come from the CNP Nexus registry and are imported lazily: install them in the
project that uses this library.

Gateway specifics handled here:

- structured outputs go through ``instructor`` in ``Mode.JSON`` (tools mode is rejected);
- the proxy requires a *string* system message: list contents are flattened, including
  the ones instructor produces when a user message is multimodal;
- images are routed to a vision model (``vision_model``) when one is configured;
- only transient errors (429, 502, 503, 504, timeouts) are retried, with exponential
  backoff, under a concurrency limit;
- exception messages are never logged (they can echo business data): type + status only.
"""

from __future__ import annotations

import asyncio
import copy
import time
from collections.abc import Callable
from typing import Any, Literal, TypeVar

from loguru import logger
from pydantic import BaseModel

from doc_context.indexing.llm.errors import safe_error, status_code
from doc_context.indexing.llm.protocol import FinishReason, LLMResponse, Message

_T = TypeVar("_T", bound=BaseModel)
_R = TypeVar("_R")

DEFAULT_TOKEN_ENDPOINT = (
    "https://idg-dev.intranet.cnp.fr:443/idg/oauth2/realms/root/realms/cnptech/access_token"
)
TRANSIENT_STATUS = frozenset({429, 502, 503, 504})
_TRANSIENT_MARKERS = ("504", "503", "502", "429", "timeout", "timed out", "gateway", "connection")
_CHARS_PER_TOKEN = 4

MaxTokensParam = Literal["none", "max_tokens", "max_completion_tokens"]
ClientFactory = Callable[[bool], Any]  # use_async -> openai.OpenAI | openai.AsyncOpenAI


def is_transient(exc: BaseException) -> bool:
    """Retry only gateway/network hiccups, never 4xx request errors."""
    code = status_code(exc)
    if code is not None:
        return code in TRANSIENT_STATUS
    text = f"{type(exc).__name__} {exc}".lower()  # used for detection only, never logged
    return any(marker in text for marker in _TRANSIENT_MARKERS)


def _flatten_content(content: Any) -> str:  # noqa: ANN401
    return "\n\n".join(p["text"] for p in content if isinstance(p, dict) and p.get("type") == "text")


def flatten_system_messages(messages: list[dict[str, Any]]) -> None:
    """In place: the gateway rejects system messages whose content is a list."""
    for m in messages:
        if m.get("role") == "system" and isinstance(m.get("content"), list):
            m["content"] = _flatten_content(m["content"])


def _instructor_hook(*_args: Any, **kwargs: Any) -> None:  # noqa: ANN401
    """instructor `completion:kwargs` hook (receives the request kwargs)."""
    flatten_system_messages(kwargs.get("messages") or [])


def has_images(messages: list[Message]) -> bool:
    for m in messages:
        content = m.get("content")
        if isinstance(content, list) and any(
            isinstance(p, dict) and p.get("type") == "image_url" for p in content
        ):
            return True
    return False


def _map_finish_reason(reason: str | None) -> FinishReason:
    return "max_output_reached" if reason == "length" else "finished"


def default_client_factory(
    *,
    client_id: str,
    client_secret: str,
    token_endpoint: str = DEFAULT_TOKEN_ENDPOINT,
    scopes: list[str] | None = None,
    timeout: float = 600.0,
    sdk_max_retries: int = 2,
) -> ClientFactory:
    """Factory based on the internal CNP libraries (imported here, lazily)."""
    from dotenv import load_dotenv

    # LlmHandler reads LAB_CONFIG__* from os.environ when instantiated: load .env first,
    # otherwise the library default URL (wrong environment) is used.
    load_dotenv(override=False)
    try:
        from cnp_oauth_utils.token import CnpOauth2Token
        from cnp_worker.handlers.llm_handler import LlmHandler
    except ImportError as exc:  # pragma: no cover - depends on the CNP registry
        raise ImportError(
            "llm_provider='cnp' needs the internal packages cnp-oauth-utils and cnp-worker "
            "(CNP Nexus registry) and the `cnp` extra (openai, instructor)."
        ) from exc

    token = CnpOauth2Token(
        token_endpoint=token_endpoint,
        client_id=client_id,
        client_secret=client_secret,
        content_type="application/x-www-form-urlencoded",
        scopes=scopes or ["data_science.llm"],
    )

    def factory(use_async: bool) -> Any:  # noqa: ANN401
        # The token object refreshes itself and the CNP client re-injects it on every
        # request: do not cache the token value.
        return LlmHandler(token_config=token).get_open_ai_client(
            use_async=use_async, timeout=timeout, max_retries=sdk_max_retries
        )

    return factory


class CnpGatewayClient:
    """`LLMClient` implementation for the CNP LLM gateway."""

    def __init__(
        self,
        *,
        model: str,
        client_factory: ClientFactory,
        vision_model: str | None = None,
        retries: int = 3,
        retry_delay_s: float = 2.0,
        concurrency: int = 3,
        max_output_tokens: int | None = None,
        max_tokens_param: MaxTokensParam = "none",
        send_temperature: bool = False,
        structured_validation_retries: int = 2,
    ) -> None:
        self._model = model
        self._vision_model = vision_model
        self._factory = client_factory
        self._retries = max(0, retries)
        self._delay = retry_delay_s
        self._concurrency = max(1, concurrency)
        self._max_output_tokens = max_output_tokens
        self._max_tokens_param = max_tokens_param
        self._send_temperature = send_temperature
        self._validation_retries = structured_validation_retries
        self._sync: Any = None
        self._async: Any = None
        self._sync_structured: Any = None
        self._async_structured: Any = None
        self._sem: asyncio.Semaphore | None = None
        self._sem_loop: asyncio.AbstractEventLoop | None = None

    # ------------------------------------------------------------- helpers
    @property
    def model(self) -> str:
        return self._model

    def _model_for(self, messages: list[Message]) -> str:
        if self._vision_model and has_images(messages):
            return self._vision_model
        return self._model

    def _params(self, temperature: float, max_tokens: int | None) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if self._send_temperature:
            params["temperature"] = temperature
        limit = max_tokens or self._max_output_tokens
        if self._max_tokens_param != "none" and limit:
            params[self._max_tokens_param] = limit
        return params

    @staticmethod
    def _prepare(messages: list[Message]) -> list[dict[str, Any]]:
        msgs: list[dict[str, Any]] = copy.deepcopy([dict(m) for m in messages])
        flatten_system_messages(msgs)
        return msgs

    def _semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._sem is None or self._sem_loop is not loop:
            self._sem, self._sem_loop = asyncio.Semaphore(self._concurrency), loop
        return self._sem

    def _client(self, use_async: bool) -> Any:  # noqa: ANN401
        if use_async:
            if self._async is None:
                self._async = self._factory(True)
            return self._async
        if self._sync is None:
            self._sync = self._factory(False)
        return self._sync

    def _structured(self, use_async: bool) -> Any:  # noqa: ANN401
        import instructor

        attr = "_async_structured" if use_async else "_sync_structured"
        if getattr(self, attr) is None:
            client = instructor.from_openai(self._client(use_async), mode=instructor.Mode.JSON)
            client.on("completion:kwargs", _instructor_hook)
            setattr(self, attr, client)
        return getattr(self, attr)

    def _retry_sync(self, fn: Callable[[], _R]) -> _R:
        for attempt in range(1, self._retries + 2):
            try:
                return fn()
            except Exception as exc:
                if attempt > self._retries or not is_transient(exc):
                    raise
                logger.warning(
                    "CNP gateway call failed (attempt {}/{}): {}",
                    attempt,
                    self._retries + 1,
                    safe_error(exc),
                )
                time.sleep(self._delay * 2 ** (attempt - 1))
        raise AssertionError("unreachable")

    async def _retry_async(self, fn: Callable[[], Any]) -> Any:  # noqa: ANN401
        for attempt in range(1, self._retries + 2):
            try:
                async with self._semaphore():
                    return await fn()
            except Exception as exc:
                if attempt > self._retries or not is_transient(exc):
                    raise
                logger.warning(
                    "CNP gateway call failed (attempt {}/{}): {}",
                    attempt,
                    self._retries + 1,
                    safe_error(exc),
                )
                await asyncio.sleep(self._delay * 2 ** (attempt - 1))
        raise AssertionError("unreachable")

    @staticmethod
    def _to_response(resp: Any) -> LLMResponse:  # noqa: ANN401
        choice = resp.choices[0]
        return LLMResponse(
            content=choice.message.content or "",
            finish_reason=_map_finish_reason(getattr(choice, "finish_reason", None)),
        )

    # ------------------------------------------------------- LLMClient API
    def complete(
        self, messages: list[Message], *, temperature: float = 0.0, max_tokens: int | None = None
    ) -> LLMResponse:
        kwargs = {"model": self._model_for(messages), "messages": self._prepare(messages)}
        kwargs.update(self._params(temperature, max_tokens))
        resp = self._retry_sync(lambda: self._client(False).chat.completions.create(**kwargs))
        return self._to_response(resp)

    async def acomplete(
        self, messages: list[Message], *, temperature: float = 0.0, max_tokens: int | None = None
    ) -> LLMResponse:
        kwargs = {"model": self._model_for(messages), "messages": self._prepare(messages)}
        kwargs.update(self._params(temperature, max_tokens))
        resp = await self._retry_async(lambda: self._client(True).chat.completions.create(**kwargs))
        return self._to_response(resp)

    def complete_structured(
        self,
        messages: list[Message],
        response_model: type[_T],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> _T:
        kwargs = {
            "model": self._model_for(messages),
            "messages": self._prepare(messages),
            "response_model": response_model,
            "max_retries": self._validation_retries,
        }
        kwargs.update(self._params(temperature, max_tokens))
        result: _T = self._retry_sync(lambda: self._structured(False).chat.completions.create(**kwargs))
        return result

    async def acomplete_structured(
        self,
        messages: list[Message],
        response_model: type[_T],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> _T:
        kwargs = {
            "model": self._model_for(messages),
            "messages": self._prepare(messages),
            "response_model": response_model,
            "max_retries": self._validation_retries,
        }
        kwargs.update(self._params(temperature, max_tokens))
        result: _T = await self._retry_async(
            lambda: self._structured(True).chat.completions.create(**kwargs)
        )
        return result

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // _CHARS_PER_TOKEN) if text else 0
