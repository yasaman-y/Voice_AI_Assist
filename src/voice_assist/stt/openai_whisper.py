import io
from openai import AsyncOpenAI

from voice_assist.config.settings import Settings
from voice_assist.llm.token_usage import chat_total_tokens


class OpenAIWhisperSTT:
    def __init__(self, settings: Settings, client: AsyncOpenAI | None = None) -> None:
        self._settings = settings
        self._client = client or AsyncOpenAI(api_key=settings.openai_api_key)
        self.last_tokens = 0

    async def transcribe(self, audio_bytes: bytes, *, mime_type: str = "audio/wav") -> str:
        ext = "wav" if "wav" in mime_type else "webm"
        file_tuple = (f"audio.{ext}", io.BytesIO(audio_bytes), mime_type)
        kwargs: dict = {
            "model": self._settings.resolved_stt_model(),
            "file": file_tuple,
        }
        language = self._settings.resolved_stt_language()
        if language:
            kwargs["language"] = language
        prompt = (self._settings.stt_initial_prompt or "").strip()
        if prompt:
            kwargs["prompt"] = prompt
        response = await self._client.audio.transcriptions.create(**kwargs)
        self.last_tokens = chat_total_tokens(response)
        return response.text.strip()