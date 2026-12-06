from doc_context.core.config import Settings
from doc_context.indexing.llm.openai_compatible_client import OpenAICompatibleClient
from doc_context.indexing.llm.protocol import LLMClient


def _build_cnp_client(settings: Settings) -> LLMClient:
    """Build the CNP gateway client (internal libraries imported lazily)."""
    from doc_context.indexing.llm.cnp_gateway_client import CnpGatewayClient, default_client_factory

    if settings.cnp_client_id is None or settings.cnp_client_secret is None:
        raise RuntimeError("CNP_CLIENT_ID / CNP_CLIENT_SECRET are not set; cannot build the CNP client.")
    factory = default_client_factory(
        client_id=settings.cnp_client_id.get_secret_value(),
        client_secret=settings.cnp_client_secret.get_secret_value(),
        token_endpoint=settings.cnp_token_endpoint,
        scopes=settings.cnp_scopes,
        timeout=settings.cnp_timeout,
        sdk_max_retries=settings.cnp_sdk_max_retries,
    )
    return CnpGatewayClient(
        model=settings.llm_model,
        vision_model=settings.llm_vision_model,
        client_factory=factory,
        retries=settings.cnp_retries,
        retry_delay_s=settings.cnp_retry_delay_s,
        concurrency=settings.cnp_concurrency,
        max_output_tokens=settings.llm_max_output_tokens,
        max_tokens_param=settings.cnp_max_tokens_param,
        send_temperature=settings.cnp_send_temperature,
    )


def _build_base_client(settings: Settings) -> LLMClient:
    """Build an OpenAI-compatible LLM client from settings.

    Args:
        settings: Configuration settings with llm_* fields.

    Returns:
        OpenAICompatibleClient instance.

    Raises:
        RuntimeError: If LLM_API_KEY is not set.
    """
    if settings.llm_provider == "cnp":
        return _build_cnp_client(settings)
    if settings.llm_api_key is None:
        raise RuntimeError("LLM_API_KEY is not set; cannot build OpenAICompatibleClient.")
    return OpenAICompatibleClient(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key.get_secret_value(),
        model=settings.llm_model,
        max_retries=settings.llm_max_retries,
        retry_delay_s=settings.llm_retry_delay_s,
        max_output_tokens=settings.llm_max_output_tokens,
        timeout=settings.llm_timeout,
    )


def get_default_client(settings: Settings) -> LLMClient:
    """Build the configured `LLMClient` from `Settings`.

    When `settings.tracing_enabled`, wraps the client in `TracingLLMClient`
    so every call is recorded as a Langfuse generation. Importing the
    Langfuse SDK is deferred to keep the no-tracing path cheap.
    """
    client = _build_base_client(settings)
    if not settings.tracing_enabled:
        return client

    if settings.langfuse_public_key is None or settings.langfuse_secret_key is None:
        raise RuntimeError(
            "tracing_enabled=True but LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are not set."
        )

    from langfuse import get_client

    from doc_context.indexing.llm.tracing_client import TracingLLMClient

    return TracingLLMClient(client, langfuse=get_client())
