from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

from voice_assist.config.gemini_models import resolve_gemini_chat_model

AiProvider = Literal["openai", "groq", "gemini", "nvidia", "ollama", "openrouter"]

LLM_ONLY_PROVIDERS: frozenset[AiProvider] = frozenset({"nvidia", "ollama", "openrouter"})

ALLOWED_UI_PROVIDERS: frozenset[str] = frozenset(
    {"openai", "groq", "gemini", "nvidia", "ollama", "openrouter"}
)

# …/Voice AI assist/src/voice_assist/config/settings.py → project root
PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(ENV_FILE, ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Per capability (mix providers, e.g. Groq LLM + OpenAI TTS)
    llm_provider: AiProvider = "openai"
    stt_provider: AiProvider = "openai"
    tts_provider: AiProvider = "openai"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_stt_model: str = "whisper-1"
    openai_tts_model: str = "gpt-4o-mini-tts"
    openai_tts_voice: str = "alloy"

    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "openai/gpt-oss-20b"
    groq_stt_model: str = "whisper-large-v3"

    gemini_api_key: str = ""
    gemini_openai_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_stt_model: str = "gemini-3.5-flash-lite"
    gemini_tts_model: str = "gemini-2.5-flash-preview-tts"
    gemini_tts_voice: str = "Kore"

    # NVIDIA NIM (open-source Nemotron) — https://build.nvidia.com/
    nvidia_api_key: str = ""
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"

    # Ollama — https://ollama.com (local OpenAI-compatible server)
    ollama_base_url: str = "http://127.0.0.1:11434/v1"
    ollama_model: str = "llama3.2:3b"

    # OpenRouter — https://openrouter.ai (many :free models; LLM only)
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "deepseek/deepseek-v4.1-flash:free"

    crm_mode: Literal["mock", "http"] = "mock"
    crm_base_url: str = "https://api.example.com/v1"
    crm_api_key: str = ""
    crm_timeout_seconds: float = 30.0

    app_port: int = 8765
    public_base_url: str = "http://127.0.0.1:8765"
    twilio_auth_token: str = ""
    twilio_say_language: str = "fa-IR"
    use_openai_tts_on_calls: bool = True

    log_level: str = "INFO"
    environment: str = "development"

    def resolved_llm_model(self) -> str:
        if self.llm_provider == "groq":
            return self.groq_model
        if self.llm_provider == "gemini":
            return resolve_gemini_chat_model(self.gemini_model)
        if self.llm_provider == "nvidia":
            return self.nvidia_model
        if self.llm_provider == "ollama":
            return self.ollama_model
        if self.llm_provider == "openrouter":
            return self.openrouter_model
        return self.openai_model

    def resolved_stt_model(self) -> str:
        if self.stt_provider == "groq":
            return self.groq_stt_model
        if self.stt_provider == "gemini":
            return resolve_gemini_chat_model(self.gemini_stt_model)
        return self.openai_stt_model

    def resolved_tts_provider(self) -> AiProvider:
        if self.tts_provider == "groq":
            if self.openai_api_key:
                return "openai"
            if self.gemini_api_key:
                return "gemini"
        return self.tts_provider

    def resolved_tts_model(self) -> str:
        provider = self.resolved_tts_provider()
        if provider == "gemini":
            return self.gemini_tts_model
        return self.openai_tts_model

    def has_llm_credentials(self) -> bool:
        if self.llm_provider == "openai":
            return bool(self.openai_api_key.strip())
        if self.llm_provider == "groq":
            return bool(self.groq_api_key.strip())
        if self.llm_provider == "nvidia":
            return bool(self.nvidia_api_key.strip())
        if self.llm_provider == "ollama":
            return True
        if self.llm_provider == "openrouter":
            return bool(self.openrouter_api_key.strip())
        return bool(self.gemini_api_key.strip())

    def has_stt_credentials(self) -> bool:
        if self.stt_provider == "openai":
            return bool(self.openai_api_key.strip())
        if self.stt_provider == "groq":
            return bool(self.groq_api_key.strip())
        return bool(self.gemini_api_key.strip())

    def has_tts_credentials(self) -> bool:
        provider = self.resolved_tts_provider()
        if provider == "openai":
            return bool(self.openai_api_key.strip())
        return bool(self.gemini_api_key.strip())


def apply_provider_choice(settings: Settings, provider: AiProvider | None) -> Settings:
    """UI / API: same vendor for LLM+STT+TTS, except LLM-only providers keep existing STT/TTS."""
    if provider is None:
        return settings
    if provider in LLM_ONLY_PROVIDERS:
        return settings.model_copy(update={"llm_provider": provider})
    return settings.model_copy(
        update={
            "llm_provider": provider,
            "stt_provider": provider,
            "tts_provider": provider,
        }
    )


def provider_stack_key(settings: Settings) -> str:
    return f"{settings.llm_provider}|{settings.stt_provider}|{settings.tts_provider}|{settings.resolved_llm_model()}"


def first_configured_llm_provider(settings: Settings) -> AiProvider | None:
    for name in ("openai", "groq", "gemini", "nvidia", "openrouter", "ollama"):
        s = apply_provider_choice(settings, name)
        if s.has_llm_credentials():
            return name
    return None


def get_settings() -> Settings:
    if ENV_FILE.is_file():
        load_dotenv(ENV_FILE, override=False)
    return Settings()