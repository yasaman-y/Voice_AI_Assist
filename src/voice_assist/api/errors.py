import logging

from fastapi import HTTPException
from openai import APIStatusError, AuthenticationError, RateLimitError

from voice_assist.config.logging_utils import format_exception_full, log_error_full
from voice_assist.config.settings import PROJECT_ROOT, AiProvider, Settings

_log = logging.getLogger("voice_assist.api")

_KEY_ENV: dict[AiProvider, str] = {
    "openai": "OPENAI_API_KEY",
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "nvidia": "NVIDIA_API_KEY",
    "ollama": "OLLAMA_BASE_URL (run: ollama serve)",
    "openrouter": "OPENROUTER_API_KEY",
}


def ensure_llm_model(runtime: Settings, llm_model: str | None) -> None:
    if not llm_model:
        return
    from voice_assist.config.models_catalog import allowed_llm_model_ids

    allowed = allowed_llm_model_ids(runtime.llm_provider)
    if llm_model not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{llm_model}' is not in the UI catalog for {runtime.llm_provider}.",
        )


def ensure_stt_credentials(runtime: Settings) -> None:
    if runtime.has_stt_credentials():
        return
    from voice_assist.config.speech_catalog import SPEECH_KEY_ENV

    provider = runtime.resolved_speech_stt_backend()
    env_key = SPEECH_KEY_ENV.get(provider) or _KEY_ENV.get(provider, "API key")  # type: ignore[arg-type]
    raise HTTPException(
        status_code=400,
        detail=f"STT provider '{provider}' has no API key. Set {env_key} in .env and restart.",
    )


def ensure_llm_credentials(runtime: Settings) -> None:
    if runtime.has_llm_credentials():
        return
    provider = runtime.llm_provider
    env_key = _KEY_ENV[provider]
    env_path = PROJECT_ROOT / ".env"
    if not env_path.is_file():
        detail = (
            f"No .env file found. Copy .env.example to {env_path}, set {env_key}, "
            "then restart the server."
        )
    else:
        detail = f"Missing or empty {env_key} in .env for provider '{provider}'. Restart after saving."
    raise HTTPException(status_code=400, detail=detail)


def _api_error_message(exc: APIStatusError) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str):
            return err
    return str(exc)


def http_exception_from_llm_error(exc: Exception) -> HTTPException | None:
    """Map OpenAI SDK errors (also used for Groq/Gemini compat) to HTTP responses."""
    if isinstance(exc, AuthenticationError):
        return HTTPException(status_code=401, detail="Invalid API key for this provider. Check .env.")
    if isinstance(exc, RateLimitError):
        return HTTPException(
            status_code=429,
            detail=(
                "OpenAI quota exhausted (429). For voice: select Gemini in the UI, "
                "restart the server after .env changes, and send WAV recording. "
                "Or add OpenAI billing credits."
            ),
        )
    if isinstance(exc, APIStatusError):
        message = _api_error_message(exc)
        if exc.status_code == 401:
            return HTTPException(status_code=401, detail="Invalid API key for this provider. Check .env.")
        if exc.status_code == 429:
            return HTTPException(
                status_code=429,
                detail="Too many requests or no quota. Try another provider or wait and retry.",
            )
        if exc.status_code == 404 and "model" in message.lower():
            return HTTPException(
                status_code=502,
                detail=(
                    f"Model not available: {message}. "
                    "For Gemini use gemini-3.5-flash-lite or gemini-3.8-flash in the UI / .env. "
                    "For Groq see console.groq.com/docs/models."
                ),
            )
        return HTTPException(
            status_code=502,
            detail=f"LLM provider error ({exc.status_code}): {message}",
        )
    return None


def raise_llm_http_or_log(exc: Exception) -> None:
    from voice_assist.providers.errors import SpeechProviderError

    if isinstance(exc, SpeechProviderError):
        _log.warning("Speech provider: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    log_error_full(_log, "Assistant/LLM request failed", exc)
    _log.debug("Full error dump:\n%s", format_exception_full(exc))

    mapped = http_exception_from_llm_error(exc)
    if mapped:
        raise mapped
    raise HTTPException(
        status_code=500,
        detail="Internal server error. See logs/errors.log for the full traceback.",
    ) from exc