import asyncio

from voice_assist.config.settings import Settings
from voice_assist.llm.token_usage import usage_total


def gemini_transcribe_prompt(language: str, hint: str = "") -> str:
    """Verbatim Persian transcript. The hint is a word list, never a sample sentence."""
    if language in {"", "fa", "fas", "per", "pes"}:
        prompt = (
            "این صدا را کلمه به کلمه به فارسی بنویس. "
            "هر واژه‌ای که گفته شده را بیاور، از جمله سلام و من. "
            "گفتار محاوره را رسمی نکن. "
            "هیچ واژه‌ای را با واژهٔ دیگر عوض نکن. "
            "فقط متن گفته‌شده را برگردان."
        )
        words = (hint or "").strip()
        if words:
            prompt += " این فهرست را کپی نکن و فقط اگر همان واژه گفته شد در املا کمک می‌کند: " + words
        return prompt
    return f"Transcribe this audio exactly in '{language}'. Return only the transcript."


class GeminiSTT:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.last_tokens = 0

    def _transcribe_sync(self, audio_bytes: bytes, mime_type: str) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self._settings.gemini_api_key)
        language = self._settings.resolved_stt_language()
        prompt = gemini_transcribe_prompt(language, self._settings.stt_initial_prompt)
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