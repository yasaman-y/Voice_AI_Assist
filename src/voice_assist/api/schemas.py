from typing import Literal

from pydantic import BaseModel, Field

AiProviderChoice = Literal["openai", "groq", "gemini", "nvidia", "ollama", "openrouter"]


class LlmModelOption(BaseModel):
    id: str
    label: str
    tier: str


class SpeechChoice(BaseModel):
    id: str
    label: str
    source: str
    license: str
    ready: bool
    notes: str = ""
    hosted: bool = False
    unavailable_reason: str = ""


class ProviderConfig(BaseModel):
    configured: bool
    llm: bool
    stt: bool
    tts: bool
    default_model: str
    models: list[LlmModelOption]
    stt_model: str = ""
    stt_label: str = ""
    tts_model: str = ""
    tts_label: str = ""


class RefineRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = None
    provider: AiProviderChoice | None = None
    llm_model: str | None = None
    stt_model: str | None = None
    tts_model: str | None = None
    correct_with_llm: bool = False
    agent_suggestion: bool = False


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
    stt_model: str | None = Field(default=None, description="Speech catalog id for speech-to-text")
    tts_model: str | None = Field(default=None, description="Speech catalog id for text-to-speech")


class TokenCounts(BaseModel):
    stt: int = 0
    correct: int = 0
    agent: int = 0
    total: int = 0


class UnclearWordOption(BaseModel):
    word: str
    suggestions: list[str]


class ChatResponse(BaseModel):
    session_id: str
    user_text: str
    assistant_text: str
    assistant_audio_base64: str | None = None
    audio_play_key: str | None = None
    provider: str | None = None
    llm_model: str | None = None
    needs_clarification: bool = False
    unclear: list[UnclearWordOption] = []
    tts_error: str | None = None
    heard_text: str | None = None
    corrected_text: str | None = None
    suggestions: list[str] = []
    tokens: TokenCounts = Field(default_factory=TokenCounts)
    keep_heard: bool = False


class VoiceMessageRequest(BaseModel):
    media_url: str
    session_id: str
    caller_phone: str | None = None
    provider: AiProviderChoice | None = None
    llm_model: str | None = None
    stt_model: str | None = None
    tts_model: str | None = None


class ClientConfigResponse(BaseModel):
    default_provider: str
    default_llm_model: str | None = None
    default_stt_model: str | None = None
    default_tts_model: str | None = None
    stt_models: list[SpeechChoice] = []
    tts_models: list[SpeechChoice] = []
    providers: dict[str, ProviderConfig]