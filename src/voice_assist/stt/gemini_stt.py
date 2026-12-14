import asyncio

from voice_assist.config.settings import Settings
from voice_assist.llm.token_usage import usage_total


class GeminiSTT:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.last_tokens = 0

    def _transcribe_sync(self, audio_bytes: bytes, mime_type: str) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self._settings.gemini_api_key)
        prompt = (
            "Transcribe the speech in this audio exactly. "
            "The speaker may use Persian (Farsi) or English. Return only the transcript."
        )
        mime = mime_type.split(";")[0].strip().lower() or "audio/wav"
        if mime in ("application/octet-stream", "binary/octet-stream"):
            mime = "audio/wav"
        response = client.models.generate_content(
            model=self._settings.resolved_stt_model(),
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type=mime),
                prompt,
            ],
        )
        self.last_tokens = usage_total(getattr(response, "usage_metadata", None))
        return (response.text or "").strip()

    async def transcribe(self, audio_bytes: bytes, *, mime_type: str = "audio/wav") -> str:
        return await asyncio.to_thread(self._transcribe_sync, audio_bytes, mime_type)