import logging
from dataclasses import dataclass

from voice_assist.config.settings import Settings
from voice_assist.llm.booking_agent import BookingAgent
from voice_assist.llm.hearing_check import polish_persian_transcript
from voice_assist.providers.errors import SpeechProviderError
from voice_assist.stt.base import SpeechToTextProvider
from voice_assist.tts.base import TextToSpeechProvider

_log = logging.getLogger("voice_assist.pipeline")


@dataclass
class TurnResult:
    user_text: str
    assistant_text: str
    assistant_audio: bytes | None = None


def compose_user_message(transcript: str, note: str | None = None) -> str:
    """One turn can include typed text, speech, or both."""
    spoken = (transcript or "").strip()
    written = (note or "").strip()
    if written and spoken:
        return f"{written}\n\nمتن گفتار: {spoken}"
    if spoken:
        return spoken
    if written:
        return written
    raise ValueError("صدایی تشخیص داده نشد و متنی هم نوشته نشده.")


class VoicePipeline:
    """Classic STT → LLM → TTS pipeline (one user turn)."""

    def __init__(
        self,
        stt: SpeechToTextProvider,
        agent: BookingAgent,
        tts: TextToSpeechProvider,
        *,
        synthesize_audio: bool = True,
        settings: Settings | None = None,
    ) -> None:
        self._stt = stt
        self._agent = agent
        self._tts = tts
        self._synthesize = synthesize_audio
        self._settings = settings
        self.last_tts_error: str | None = None
        self.last_stt_tokens = 0
        self.last_cleanup_tokens = 0

    async def _maybe_synthesize(self, assistant_text: str) -> bytes | None:
        self.last_tts_error = None
        if not self._synthesize:
            return None
        try:
            return await self._tts.synthesize(assistant_text)
        except SpeechProviderError as exc:
            self.last_tts_error = str(exc)
            _log.warning("TTS failed (%s); reply will be text-only.", exc)
            return None
        except Exception as exc:
            _log.warning("TTS failed (%s); reply will be text-only.", exc)
            return None

    async def transcribe(self, audio_bytes: bytes, *, mime_type: str = "audio/wav") -> str:
        if hasattr(self._stt, "last_tokens"):
            self._stt.last_tokens = 0
        text = await self._stt.transcribe(audio_bytes, mime_type=mime_type)
        self.last_stt_tokens = int(getattr(self._stt, "last_tokens", 0) or 0)
        self.last_cleanup_tokens = 0
        if self._settings is not None and text.strip():
            polished = await polish_persian_transcript(self._settings, text)
            self.last_cleanup_tokens = polished.tokens
            text = polished.text
        return text

    async def synthesize(self, assistant_text: str) -> bytes | None:
        return await self._maybe_synthesize(assistant_text)

    async def process_audio_turn(
        self,
        audio_bytes: bytes,
        *,
        mime_type: str = "audio/wav",
        accompanying_text: str | None = None,
    ) -> TurnResult:
        transcript = await self.transcribe(audio_bytes, mime_type=mime_type)
        user_text = compose_user_message(transcript, accompanying_text)
        assistant_text = await self._agent.reply(user_text)
        audio_out = await self._maybe_synthesize(assistant_text)
        return TurnResult(user_text=user_text, assistant_text=assistant_text, assistant_audio=audio_out)

    async def process_text_turn(self, user_text: str) -> TurnResult:
        assistant_text = await self._agent.reply(user_text)
        audio_out = await self._maybe_synthesize(assistant_text)
        return TurnResult(user_text=user_text, assistant_text=assistant_text, assistant_audio=audio_out)