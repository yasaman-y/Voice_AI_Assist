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
        language = self._settings.resolved_stt_language()
        if language in {"", "fa", "fas", "per", "pes"}:
            prompt = (
                "این صدا را فقط به فارسی رونویسی کن. زبان را عربی یا اردو تشخیص نده. "
                "واژه‌های انگلیسی داخل جمله را با حروف انگلیسی نگه دار. "
                "فقط متن گفته‌شده را برگردان."
            )
        else:
            prompt = f"Transcribe this audio exactly in '{language}'. Return only the transcript."
        hint = (self._settings.stt_initial_prompt or "").strip()
        if hint and language in {"", "fa", "fas", "per", "pes"}:
            prompt += "\nواژه‌هایی که ممکن است شنیده شوند: " + hint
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