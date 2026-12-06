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

    # LLM client (OpenAI-compatible backend: OpenRouter, vLLM, ...). Must support vision
    # if any VLM feature is enabled.
    llm_model: str = "google/gemini-2.5-flash"
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_api_key: SecretStr | None = None
    llm_max_retries: int = 10
    llm_retry_delay_s: float = 1.0
    llm_temperature: float = 0.0
    llm_max_output_tokens: int = 4096
    llm_timeout: float = 120.0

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
    # Some providers cap images-per-prompt (e.g. OpenRouter→Nvidia: 10).
    pageindex_vision_max_images_per_call: int = 1

    # VLM transcription of pages whose extracted text is (almost) empty, e.g. scans.
    # "off": keep the extracted text; "empty": transcribe pages below the threshold.
    vlm_transcribe_pages: Literal["off", "empty"] = "off"
    vlm_transcribe_min_chars: int = 40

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
