from openai import AsyncOpenAI

from voice_assist.config.settings import AiProvider, Settings


def build_openai_compatible_client(settings: Settings, provider: AiProvider) -> AsyncOpenAI:
    """OpenAI SDK client for OpenAI, Groq, or Gemini OpenAI-compatible endpoints."""
    if provider == "groq":
        key = settings.groq_api_key
        if not key:
            return AsyncOpenAI(api_key="not-configured", base_url=settings.groq_base_url, _enforce_credentials=False)
        return AsyncOpenAI(api_key=key, base_url=settings.groq_base_url)

    if provider == "gemini":
        key = settings.gemini_api_key
        if not key:
            return AsyncOpenAI(
                api_key="not-configured",
                base_url=settings.gemini_openai_base_url,
                _enforce_credentials=False,
            )
        return AsyncOpenAI(api_key=key, base_url=settings.gemini_openai_base_url)

    if provider == "nvidia":
        key = settings.nvidia_api_key
        if not key:
            return AsyncOpenAI(
                api_key="not-configured",
                base_url=settings.nvidia_base_url,
                _enforce_credentials=False,
            )
        return AsyncOpenAI(api_key=key, base_url=settings.nvidia_base_url)

    if provider == "ollama":
        return AsyncOpenAI(
            api_key="ollama",
            base_url=settings.ollama_base_url,
            _enforce_credentials=False,
        )

    if provider == "openrouter":
        key = settings.openrouter_api_key
        if not key:
            return AsyncOpenAI(
                api_key="not-configured",
                base_url=settings.openrouter_base_url,
                _enforce_credentials=False,
            )
        return AsyncOpenAI(api_key=key, base_url=settings.openrouter_base_url)

    key = settings.openai_api_key
    if not key:
        return AsyncOpenAI(api_key="not-configured", _enforce_credentials=False)
    return AsyncOpenAI(api_key=key)


def build_llm_client(settings: Settings) -> AsyncOpenAI:
    return build_openai_compatible_client(settings, settings.llm_provider)


def build_stt_client(settings: Settings) -> AsyncOpenAI | None:
    if settings.stt_provider == "gemini":
        return None
    return build_openai_compatible_client(settings, settings.stt_provider)


def build_tts_client(settings: Settings) -> AsyncOpenAI | None:
    provider = settings.resolved_tts_provider()
    if provider == "gemini":
        return None
    return build_openai_compatible_client(settings, provider)