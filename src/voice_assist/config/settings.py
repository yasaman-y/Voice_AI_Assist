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

    # Persian speech catalog (empty = keep the provider's current STT/TTS).
    speech_stt_id: str = ""
    speech_stt_backend: str = ""
    speech_stt_model: str = ""
    speech_stt_family: str = ""
    speech_language: str = ""
    speech_tts_id: str = ""
    speech_tts_backend: str = ""
    speech_tts_model: str = ""
    speech_tts_family: str = ""
    speech_tts_voice: str = ""

    # Transcription accuracy. 1.0 keeps normal speech; unusually fast speech may drop to 0.87.
    stt_tempo: float = 1.0
    stt_slow_fast_speech: bool = True
    stt_denoise: bool = True
    stt_strip_music: bool = True
    stt_target_lufs: float = -16.0
    stt_llm_cleanup: bool = True
    stt_initial_prompt: str = (
        "رزرو، نوبت، مشتری، سفارش، ساعت، تاریخ، نام، شماره تلفن. می‌خواهم یک وقت رزرو کنم."
    )

    deepgram_api_key: str = ""
    assemblyai_api_key: str = ""
    speechmatics_api_key: str = ""
    soniox_api_key: str = ""
    elevenlabs_api_key: str = ""
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"
    azure_speech_key: str = ""
    azure_speech_region: str = "eastus"
    google_speech_api_key: str = ""
    google_cloud_project: str = ""
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_region: str = "us-east-1"
    aws_transcribe_bucket: str = ""
    sonex_api_key: str = ""
    sonex_voice_id: str = ""
    local_piper_dir: str = ""
    local_xtts_speaker_wav: str = ""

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

    def resolved_stt_language(self) -> str:
        """Whisper language code. Empty means the provider may detect it."""
        raw = (self.speech_language or "fa").strip()
        if raw.lower() in {"auto", "detect", "none"}:
            return ""
        return raw.split("-")[0].split("_")[0]

    def resolved_stt_model(self) -> str:
        if self.speech_stt_model and self.speech_stt_backend in {"openai", "groq", "gemini"}:
            if self.speech_stt_backend == "gemini":
                return resolve_gemini_chat_model(self.speech_stt_model)
            return self.speech_stt_model
        if self.stt_provider == "groq":
            return self.groq_stt_model
        if self.stt_provider == "gemini":
            return resolve_gemini_chat_model(self.gemini_stt_model)
        return self.openai_stt_model

    def resolved_speech_stt_backend(self) -> str:
        return self.speech_stt_backend or self.stt_provider

    def resolved_speech_tts_backend(self) -> str:
        return self.speech_tts_backend or self.resolved_tts_provider()

    def speech_backend_ready(self, backend: str) -> bool:
        if backend == "local":
            return True
        if backend == "google":
            return bool(self.google_speech_api_key.strip() and self.google_cloud_project.strip())
        if backend == "amazon":
            return bool(
                self.aws_access_key_id.strip()
                and self.aws_secret_access_key.strip()
                and self.aws_transcribe_bucket.strip()
            )
        keys = {
            "openai": self.openai_api_key,
            "groq": self.groq_api_key,
            "gemini": self.gemini_api_key,
            "deepgram": self.deepgram_api_key,
            "assemblyai": self.assemblyai_api_key,
            "speechmatics": self.speechmatics_api_key,
            "soniox": self.soniox_api_key,
            "azure": self.azure_speech_key,
            "elevenlabs": self.elevenlabs_api_key,
            "sonex": self.sonex_api_key,
        }
        key = keys.get(backend)
        return bool(key and key.strip())

    def resolved_tts_provider(self) -> AiProvider:
        if self.tts_provider == "groq":
            if self.openai_api_key:
                return "openai"
            if self.gemini_api_key:
                return "gemini"
        return self.tts_provider

    def resolved_tts_model(self) -> str:
        if self.speech_tts_model and self.speech_tts_backend in {"openai", "gemini"}:
            return self.speech_tts_model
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
        if self.speech_stt_backend:
            return self.speech_backend_ready(self.speech_stt_backend)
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

    def speech_output_enabled(self) -> bool:
        """Skip Gemini preview TTS: the API rejects speechConfig and returns no audio."""
        backend = self.resolved_speech_tts_backend()
        if backend == "gemini":
            return False
        if backend == "local":
            return True
        if self.speech_tts_backend:
            return self.speech_backend_ready(backend)
        return self.has_tts_credentials()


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