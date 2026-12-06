"""CNP gateway client against a mocked gateway (real openai + instructor clients)."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from typing import Any

import httpx
import openai
import pytest
from loguru import logger
from pydantic import BaseModel

from doc_context.core.config import Settings
from doc_context.indexing.llm.cnp_gateway_client import CnpGatewayClient, is_transient
from doc_context.indexing.llm.factory import get_default_client

SECRET_TEXT = "données métier confidentielles"


class Verdict(BaseModel):
    similaire: bool
    commentaires: str


class Gateway:
    """Fake /chat/completions endpoint recording requests; scripted failures first."""

    def __init__(
        self, content: str = "bonjour", failures: list[int] | None = None, finish_reason: str = "stop"
    ) -> None:
        self.content = content
        self.failures = list(failures or [])
        self.finish_reason = finish_reason
        self.requests: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        if self.failures:
            code = self.failures.pop(0)
            return httpx.Response(code, json={"error": {"message": f"echo: {SECRET_TEXT}"}})
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": self.finish_reason,
                        "message": {"role": "assistant", "content": self.content},
                    }
                ],
            },
        )

    def factory(self, use_async: bool) -> Any:
        transport = httpx.MockTransport(self.handler)
        kw = dict(base_url="https://kong.test/data-science/v2/llm", api_key="token", max_retries=0)
        if use_async:
            return openai.AsyncOpenAI(http_client=httpx.AsyncClient(transport=transport), **kw)
        return openai.OpenAI(http_client=httpx.Client(transport=transport), **kw)


def make(gw: Gateway, **kw: Any) -> CnpGatewayClient:
    params: dict[str, Any] = dict(
        model="dl-gpt-56-terra-2026-07-09", vision_model="dl-gpt-6-astra-2026-09-03", retry_delay_s=0.0
    )
    params.update(kw)
    return CnpGatewayClient(client_factory=gw.factory, **params)


IMAGE_MSG = [
    {
        "role": "system",
        "content": [{"type": "text", "text": "Tu es"}, {"type": "text", "text": "précis."}],
    },
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Transcris."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    },
]


def test_text_call_defaults_match_validated_setup():
    gw = Gateway(finish_reason="length")
    resp = make(gw).complete([{"role": "user", "content": "Bonjour"}], temperature=0.3, max_tokens=50)
    assert resp.content == "bonjour" and resp.finish_reason == "max_output_reached"
    req = gw.requests[0]
    assert req["model"] == "dl-gpt-56-terra-2026-07-09"
    assert "temperature" not in req and "max_tokens" not in req and "max_completion_tokens" not in req


def test_optional_params():
    gw = Gateway()
    make(gw, max_tokens_param="max_completion_tokens", send_temperature=True).complete(
        [{"role": "user", "content": "x"}], temperature=0.2, max_tokens=99
    )
    assert gw.requests[0]["max_completion_tokens"] == 99 and gw.requests[0]["temperature"] == 0.2


def test_images_use_vision_model_and_flatten_system():
    gw = Gateway()
    asyncio.run(make(gw).acomplete(IMAGE_MSG))
    req = gw.requests[0]
    assert req["model"] == "dl-gpt-6-astra-2026-09-03"
    assert req["messages"][0]["content"] == "Tu es\n\nprécis."
    assert IMAGE_MSG[0]["content"][0]["type"] == "text"  # caller's messages untouched


def test_structured_json_mode_multimodal():
    gw = Gateway(content='{"similaire": true, "commentaires": "ok"}')
    client = make(gw)
    v = client.complete_structured(IMAGE_MSG, Verdict)
    assert (v.similaire, v.commentaires) == (True, "ok")
    req = gw.requests[0]
    assert "tools" not in req and "tool_choice" not in req  # JSON mode, not tools mode
    system = [m for m in req["messages"] if m["role"] == "system"]
    assert system and all(isinstance(m["content"], str) for m in system)
    assert req["model"] == "dl-gpt-6-astra-2026-09-03"
    v2 = asyncio.run(client.acomplete_structured([{"role": "user", "content": "A vs B"}], Verdict))
    assert v2.similaire is True and gw.requests[1]["model"] == "dl-gpt-56-terra-2026-07-09"


def test_retries_transient_only_and_never_logs_messages():
    logs: list[str] = []
    sink = logger.add(lambda m: logs.append(str(m)), level="DEBUG")
    try:
        gw = Gateway(failures=[504, 429])
        assert make(gw).complete([{"role": "user", "content": "x"}]).content == "bonjour"
        assert len(gw.requests) == 3
        gw_bad = Gateway(failures=[400])
        with pytest.raises(openai.BadRequestError):
            asyncio.run(make(gw_bad).acomplete([{"role": "user", "content": "x"}]))
        assert len(gw_bad.requests) == 1
        gw_down = Gateway(failures=[503] * 10)
        with pytest.raises(openai.InternalServerError):
            make(gw_down, retries=2).complete([{"role": "user", "content": "x"}])
        assert len(gw_down.requests) == 3
    finally:
        logger.remove(sink)
    assert any("status=504" in line for line in logs)
    assert not any(SECRET_TEXT in line for line in logs)


def test_is_transient():
    assert is_transient(TimeoutError("timed out"))
    assert not is_transient(ValueError("bad schema"))


def test_factory_wires_cnp_libraries(monkeypatch):
    seen: dict[str, Any] = {}

    class CnpOauth2Token:
        def __init__(self, **kw: Any) -> None:
            seen["token"] = kw

    class LlmHandler:
        def __init__(self, token_config: Any) -> None:
            seen["handler_token"] = token_config

        def get_open_ai_client(self, use_async: bool, timeout: float, max_retries: int) -> Any:
            seen["client"] = (use_async, timeout, max_retries)
            return Gateway().factory(use_async)

    mods = {
        "cnp_oauth_utils": types.ModuleType("cnp_oauth_utils"),
        "cnp_oauth_utils.token": types.ModuleType("cnp_oauth_utils.token"),
        "cnp_worker": types.ModuleType("cnp_worker"),
        "cnp_worker.handlers": types.ModuleType("cnp_worker.handlers"),
        "cnp_worker.handlers.llm_handler": types.ModuleType("cnp_worker.handlers.llm_handler"),
    }
    mods["cnp_oauth_utils.token"].CnpOauth2Token = CnpOauth2Token  # type: ignore[attr-defined]
    mods["cnp_worker.handlers.llm_handler"].LlmHandler = LlmHandler  # type: ignore[attr-defined]
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)

    settings = Settings(
        _env_file=None,
        llm_provider="cnp",
        cnp_client_id="id",
        cnp_client_secret="s",  # type: ignore[call-arg]
        llm_model="dl-gpt-56-terra-2026-07-09",
        llm_vision_model="dl-gpt-6-astra-2026-09-03",
    )
    client = get_default_client(settings)
    assert isinstance(client, CnpGatewayClient) and client.model == "dl-gpt-56-terra-2026-07-09"
    assert client.complete([{"role": "user", "content": "x"}]).content == "bonjour"
    assert seen["token"]["scopes"] == ["data_science.llm"]
    assert seen["token"]["client_id"] == "id"
    assert seen["token"]["content_type"] == "application/x-www-form-urlencoded"
    assert seen["client"] == (False, 600.0, 2)

    with pytest.raises(RuntimeError, match="CNP_CLIENT_ID"):
        get_default_client(Settings(_env_file=None, llm_provider="cnp"))  # type: ignore[call-arg]
