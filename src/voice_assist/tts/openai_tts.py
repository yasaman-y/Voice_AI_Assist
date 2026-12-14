from openai import AsyncOpenAI

from voice_assist.config.settings import Settings
from voice_assist.tts.persian_text import normalize_persian_for_tts


class OpenAITTS:
    def __init__(self, settings: Settings, client: AsyncOpenAI | None = None) -> None:
        self._settings = settings
        self._client = client or AsyncOpenAI(api_key=settings.openai_api_key)

    async def synthesize(self, text: str) -> bytes:
        response = await self._client.audio.speech.create(
            model=self._settings.resolved_tts_model(),
            voice=self._settings.openai_tts_voice,
            input=normalize_persian_for_tts(text),
        )
        return response.content