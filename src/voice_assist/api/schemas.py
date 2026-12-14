from typing import Literal

from pydantic import BaseModel, Field

AiProviderChoice = Literal["openai", "groq", "gemini", "nvidia", "ollama", "openrouter"]


class LlmModelOption(BaseModel):
    id: str
    label: str
    tier: str


class ProviderConfig(BaseModel):
    configured: bool
    llm: bool
    stt: bool
    tts: bool
    default_model: str
    models: list[LlmModelOption]


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = None
    caller_phone: str | None = None
    provider: AiProviderChoice | None = Field(
        default=None,
        description="OpenAI, Groq, or Gemini for LLM+STT+TTS on this session",
    )
    llm_model: str | None = Field(
        default=None,
        description="Chat model id from /v1/config (light models recommended)",
    )


class ChatResponse(BaseModel):
    session_id: str
    user_text: str
    assistant_text: str
    assistant_audio_base64: str | None = None
    audio_play_key: str | None = None
    provider: str | None = None
    llm_model: str | None = None


class VoiceMessageRequest(BaseModel):
    media_url: str
    session_id: str
    caller_phone: str | None = None
    provider: AiProviderChoice | None = None
    llm_model: str | None = None


class ClientConfigResponse(BaseModel):
    default_provider: str
    default_llm_model: str | None = None
    providers: dict[str, ProviderConfig]