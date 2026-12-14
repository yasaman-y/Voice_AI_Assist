from openai import AsyncOpenAI

from voice_assist.config.settings import Settings
from voice_assist.providers.clients import build_llm_client, build_stt_client, build_tts_client
from voice_assist.stt.base import SpeechToTextProvider
from voice_assist.stt.gemini_stt import GeminiSTT
from voice_assist.stt.openai_whisper import OpenAIWhisperSTT
from voice_assist.tts.base import TextToSpeechProvider
from voice_assist.tts.gemini_tts import GeminiTTS
from voice_assist.tts.openai_tts import OpenAITTS


class ProviderRegistry:
    """Build STT / LLM / TTS implementations from settings."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.llm_client: AsyncOpenAI = build_llm_client(settings)

    def create_stt(self) -> SpeechToTextProvider:
        if self.settings.stt_provider == "gemini":
            return GeminiSTT(self.settings)
        client = build_stt_client(self.settings)
        assert client is not None
        return OpenAIWhisperSTT(self.settings, client)

    def create_tts(self) -> TextToSpeechProvider:
        if self.settings.resolved_tts_provider() == "gemini":
            return GeminiTTS(self.settings)
        client = build_tts_client(self.settings)
        assert client is not None
        return OpenAITTS(self.settings, client)