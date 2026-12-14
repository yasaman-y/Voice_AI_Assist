from openai import AsyncOpenAI

from voice_assist.config.settings import Settings
from voice_assist.providers.clients import build_llm_client, build_stt_client, build_tts_client
from voice_assist.stt.base import SpeechToTextProvider
from voice_assist.stt.cloud import CloudSpeechToText
from voice_assist.stt.gemini_stt import GeminiSTT
from voice_assist.stt.openai_whisper import OpenAIWhisperSTT
from voice_assist.stt.open_weights import OpenWeightsSTT
from voice_assist.stt.prepared import PreparedSTT
from voice_assist.tts.base import TextToSpeechProvider
from voice_assist.tts.cloud import CloudTextToSpeech
from voice_assist.tts.gemini_tts import GeminiTTS
from voice_assist.tts.openai_tts import OpenAITTS
from voice_assist.tts.open_weights import OpenWeightsTTS

_CLOUD_STT = frozenset(
    {"deepgram", "assemblyai", "speechmatics", "soniox", "azure", "google", "amazon"}
)
_CLOUD_TTS = frozenset({"elevenlabs", "azure", "sonex"})


class ProviderRegistry:
    """Build STT / LLM / TTS implementations from settings."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.llm_client: AsyncOpenAI = build_llm_client(settings)

    def create_stt(self) -> SpeechToTextProvider:
        backend = self.settings.resolved_speech_stt_backend()
        if backend == "local":
            inner = OpenWeightsSTT(self.settings)
        elif backend == "gemini":
            inner = GeminiSTT(self.settings)
        elif backend in _CLOUD_STT:
            inner = CloudSpeechToText(self.settings)
        else:
            client = build_stt_client(self.settings)
            assert client is not None
            inner = OpenAIWhisperSTT(self.settings, client)
        return PreparedSTT(inner, self.settings)

    def create_tts(self) -> TextToSpeechProvider:
        backend = self.settings.resolved_speech_tts_backend()
        if backend == "local":
            return OpenWeightsTTS(self.settings)
        if backend == "gemini":
            return GeminiTTS(self.settings)
        if backend in _CLOUD_TTS:
            return CloudTextToSpeech(self.settings)
        client = build_tts_client(self.settings)
        assert client is not None
        return OpenAITTS(self.settings, client)