from __future__ import annotations

import os
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    demo_mode: str
    inference_provider: str
    local_model_revision: str
    local_inference_device: str
    hf_token: str | None
    eodhd_api_token: str | None
    google_news_resolver_enabled: bool = True
    google_news_resolver_timeout_seconds: float = 8.0
    google_news_resolver_max_connections: int = 2

    @classmethod
    def from_environment(cls) -> "Settings":
        demo_mode = os.getenv("DEMO_MODE", "live").strip().lower()
        if demo_mode not in {"live", "fixture"}:
            raise ValueError("DEMO_MODE must be either 'live' or 'fixture'.")

        inference_provider = os.getenv("INFERENCE_PROVIDER", "transformers-local").strip().lower()
        if inference_provider not in {"transformers-local", "hf-inference"}:
            raise ValueError("INFERENCE_PROVIDER must be 'transformers-local' or 'hf-inference'.")

        local_inference_device = os.getenv("LOCAL_INFERENCE_DEVICE", "cpu").strip().lower()
        if local_inference_device not in {"cpu", "auto", "cuda"}:
            raise ValueError("LOCAL_INFERENCE_DEVICE must be 'cpu', 'auto', or 'cuda'.")

        resolver_enabled = os.getenv("GOOGLE_NEWS_RESOLVER_ENABLED", "true").strip().lower()
        if resolver_enabled not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
            raise ValueError("GOOGLE_NEWS_RESOLVER_ENABLED must be true or false.")
        resolver_timeout = float(os.getenv("GOOGLE_NEWS_RESOLVER_TIMEOUT_SECONDS", "8"))
        resolver_connections = int(os.getenv("GOOGLE_NEWS_RESOLVER_MAX_CONNECTIONS", "2"))
        if not math.isfinite(resolver_timeout) or not 0 < resolver_timeout <= 15:
            raise ValueError("GOOGLE_NEWS_RESOLVER_TIMEOUT_SECONDS must be in (0, 15].")
        if not 1 <= resolver_connections <= 4:
            raise ValueError("GOOGLE_NEWS_RESOLVER_MAX_CONNECTIONS must be between 1 and 4.")

        return cls(
            demo_mode=demo_mode,
            inference_provider=inference_provider,
            local_model_revision=(
                os.getenv("LOCAL_MODEL_REVISION", "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031").strip()
                or "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
            ),
            local_inference_device=local_inference_device,
            hf_token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN"),
            eodhd_api_token=os.getenv("EODHD_API_TOKEN") or os.getenv("EODHD_TOKEN"),
            google_news_resolver_enabled=resolver_enabled in {"true", "1", "yes", "on"},
            google_news_resolver_timeout_seconds=resolver_timeout,
            google_news_resolver_max_connections=resolver_connections,
        )


MODEL_ID = "ProsusAI/finbert"
DEFAULT_LOCAL_MODEL_REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
HF_PROVIDER = "hf-inference"
HF_ENDPOINT = f"https://router.huggingface.co/{HF_PROVIDER}/models/{MODEL_ID}"
EODHD_NEWS_ENDPOINT = "https://eodhd.com/api/news"
BBC_MIDDLE_EAST_RSS = "https://feeds.bbci.co.uk/news/world/middle_east/rss.xml"
GOOGLE_NEWS_RSS = "https://news.google.com/rss/search"
