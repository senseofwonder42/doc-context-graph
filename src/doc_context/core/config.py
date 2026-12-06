"""Settings for doc_context (pydantic-settings).

Priority: init args > environment variables > ``.env`` > ``config.yaml`` > defaults.
``config.yaml`` is read from the current working directory, or from the path in
``DOC_CONTEXT_CONFIG``.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)


def _config_yaml_path() -> Path:
    return Path(os.environ.get("DOC_CONTEXT_CONFIG", "config.yaml"))


class Settings(BaseSettings):
    """All configuration knobs: LLM backend, PageIndex pipeline, VLM, graph."""

    environment: Literal["local", "test", "dev", "preprod", "prod"] = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # LLM backend.
    # "openai_compatible": plain OpenAI-style HTTP API (OpenRouter, vLLM, ...) with LLM_API_KEY.
    # "cnp": CNP Assurances LLM gateway (OAuth2 + cnp-worker), see README.
    llm_provider: Literal["openai_compatible", "cnp"] = "openai_compatible"
    # Model used for text calls; must support vision if no llm_vision_model is set and a
    # VLM feature is enabled.
    llm_model: str = "google/gemini-2.5-flash"
    # Optional dedicated model for calls carrying images (TOC fallback, transcription, ask_pages).
    llm_vision_model: str | None = None
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_api_key: SecretStr | None = None
    llm_max_retries: int = 10
    llm_retry_delay_s: float = 1.0
    llm_temperature: float = 0.0
    llm_max_output_tokens: int = 4096
    llm_timeout: float = 120.0

    # CNP gateway (llm_provider="cnp"). Secrets come from CNP_CLIENT_ID / CNP_CLIENT_SECRET;
    # the gateway URL from LAB_CONFIG__* variables read by cnp-worker (put them in .env).
    cnp_client_id: SecretStr | None = None
    cnp_client_secret: SecretStr | None = None
    cnp_token_endpoint: str = (
        "https://idg-dev.intranet.cnp.fr:443/idg/oauth2/realms/root/realms/cnptech/access_token"
    )
    cnp_scopes: list[str] = ["data_science.llm"]
    cnp_concurrency: int = 3
    cnp_retries: int = 3
    cnp_retry_delay_s: float = 2.0
    cnp_sdk_max_retries: int = 2
    cnp_timeout: float = 600.0
    # The validated setup sends neither temperature nor an output limit. Enable them only
    # if the gateway/model accepts them (recent Azure models expect max_completion_tokens).
    cnp_max_tokens_param: Literal["none", "max_tokens", "max_completion_tokens"] = "none"
    cnp_send_temperature: bool = False

    # PageIndex pipeline tuning
    pageindex_toc_check_page_num: int = 20
    pageindex_toc_index_max_tokens: int = 6000
    pageindex_toc_resolve_max_tokens: int = 6000
    pageindex_max_pages_per_node: int = 10
    pageindex_max_tokens_per_node: int = 20_000
    pageindex_token_ceiling: int = 110_000
    pageindex_toc_max_output_tokens: int = 16_000
    pageindex_add_node_id: bool = True
    pageindex_add_node_summary: bool = True
    pageindex_add_node_text: bool = False
    pageindex_add_doc_description: bool = True

    # VLM fallback during tree construction: render page images when text
    # verification fails.
    pageindex_vision_mode: Literal["off", "fallback"] = "off"
    pageindex_vision_dpi: int = 144
    pageindex_vision_fallback_threshold: float = 0.6
    # Pages sent per VLM call when rebuilding structure / locating titles. Several
    # consecutive pages give the model context (headings flowing across pages) and fewer
    # calls. Some providers cap images per prompt (e.g. OpenRouter→Nvidia: 10).
    pageindex_vision_max_images_per_call: int = 4
    # VLM structure re-extraction calls in flight per document (the LLM client may cap
    # further, e.g. cnp_concurrency).
    pageindex_vision_concurrency: int = 4

    # VLM transcription of pages before PageIndex.
    # "off": extracted text only; "empty": transcribe pages with less than
    # vlm_transcribe_min_chars extracted characters (scans); "all": transcribe every page.
    vlm_transcribe_pages: Literal["off", "empty", "all"] = "off"
    vlm_transcribe_min_chars: int = 40
    vlm_transcribe_concurrency: int = 4

    # Collection building
    collection_dir: Path = Path("collection")
    index_concurrency: int = 2
    copy_source_pdfs: bool = True

    # Graph construction
    graph_similarity_top_k: int = 3
    graph_similarity_min_score: float = 0.2
    graph_llm_relations: bool = False
    graph_llm_max_pairs: int = 300
    graph_llm_concurrency: int = 4

    # Langfuse tracing (off by default; needs the `tracing` extra)
    tracing_enabled: bool = False
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,  # noqa: ARG003
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Order sources: init > env > .env > config.yaml > defaults."""
        sources: list[PydanticBaseSettingsSource] = [init_settings, env_settings, dotenv_settings]
        yaml_path = _config_yaml_path()
        if yaml_path.exists():
            sources.append(YamlConfigSettingsSource(settings_cls, yaml_file=yaml_path))
        return tuple(sources)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


settings = get_settings()
