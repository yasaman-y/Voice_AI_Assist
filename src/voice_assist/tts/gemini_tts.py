import asyncio
import base64

from voice_assist.config.settings import Settings
from voice_assist.tts.persian_text import normalize_persian_for_tts


class GeminiTTS:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def _synthesize_sync(self, text: str) -> bytes:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self._settings.gemini_api_key)
        response = client.models.generate_content(
            model=self._settings.resolved_tts_model(),
            contents=text,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=self._settings.gemini_tts_voice,
                        )
                    )
                ),
            ),
        )
        for part in response.candidates[0].content.parts:
            inline = getattr(part, "inline_data", None)
            if inline and inline.data:
                data = inline.data
                if isinstance(data, str):
                    return base64.b64decode(data)
                return bytes(data)
        raise RuntimeError("Gemini TTS returned no audio; try OPENAI for TTS or another gemini_tts_model")

    async def synthesize(self, text: str) -> bytes:
        return await asyncio.to_thread(self._synthesize_sync, normalize_persian_for_tts(text))