import io
from openai import AsyncOpenAI

from voice_assist.config.settings import Settings


class OpenAIWhisperSTT:
    def __init__(self, settings: Settings, client: AsyncOpenAI | None = None) -> None:
        self._settings = settings
        self._client = client or AsyncOpenAI(api_key=settings.openai_api_key)

    async def transcribe(self, audio_bytes: bytes, *, mime_type: str = "audio/wav") -> str:
        ext = "wav" if "wav" in mime_type else "webm"
        file_tuple = (f"audio.{ext}", io.BytesIO(audio_bytes), mime_type)
        kwargs: dict = {
            "model": self._settings.resolved_stt_model(),
            "file": file_tuple,
        }
        language = self._settings.speech_language.strip()
        if language:
            kwargs["language"] = language.split("-")[0]
        response = await self._client.audio.transcriptions.create(**kwargs)
        return response.text.strip()