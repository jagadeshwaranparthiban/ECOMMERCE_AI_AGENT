from typing import Any

from crewai import LLM
from app.config.settings import settings


def is_authenticated_context(
    user_context: dict | None,
    access_token: str | None,
) -> bool:
    """Return True when the caller has an authenticated session and bearer token."""

    context = user_context or {}
    return context.get("is_authenticated") is True and bool(access_token)


def is_admin_context(
    user_context: dict | None,
    access_token: str | None,
) -> bool:
    """Return True when the caller is an authenticated ADMIN with a bearer token."""

    context = user_context or {}
    return (
        is_authenticated_context(context, access_token)
        and context.get("role") == "ADMIN"
    )


def build_llm(
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 1024,
) -> LLM:
    """Create a configured CrewAI LLM client backed by the LiteLLM gateway."""
    resolved_model = model or f"openai/{settings.llm_gateway_model}"
    kwargs: dict[str, Any] = {
        "model": resolved_model,
        "base_url": settings.llm_gateway_url,
        "api_key": settings.litellm_master_key,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if resolved_model.startswith("bedrock/"):
        kwargs["region_name"] = settings.aws_region
        
    return LLM(**kwargs)
