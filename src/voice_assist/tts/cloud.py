from xml.sax.saxutils import escape

import httpx

from voice_assist.config.settings import Settings
from voice_assist.providers.errors import SpeechProviderError
from voice_assist.tts.persian_text import normalize_persian_for_tts


def _fail(response: httpx.Response, label: str) -> None:
    if response.status_code < 400:
        return
    raise SpeechProviderError(f"{label} returned {response.status_code}: {response.text[:500]}")


class CloudTextToSpeech:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def synthesize(self, text: str) -> bytes:
        text = normalize_persian_for_tts(text)
        backend = self._settings.resolved_speech_tts_backend()
        if backend == "elevenlabs":
            return await self._elevenlabs(text)
        if backend == "azure":
            return await self._azure(text)
        if backend == "sonex":
            return await self._sonex(text)
        raise SpeechProviderError(f"No cloud text-to-speech client for '{backend}'.")

    async def _elevenlabs(self, text: str) -> bytes:
        key = self._settings.elevenlabs_api_key.strip()
        voice = self._settings.elevenlabs_voice_id.strip()
        if not voice:
            raise SpeechProviderError("ELEVENLABS_VOICE_ID is empty.")
        model = self._settings.speech_tts_model or "eleven_v4"
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{voice}",
                params={"output_format": "mp3_44100_128"},
                headers={"xi-api-key": key, "Accept": "audio/mpeg"},
                json={"text": text, "model_id": model, "language_code": "fa"},
            )
        _fail(response, "ElevenLabs")
        if not response.content:
            raise SpeechProviderError("ElevenLabs returned empty audio.")
        return response.content

    async def _azure(self, text: str) -> bytes:
        key = self._settings.azure_speech_key.strip()
        region = self._settings.azure_speech_region.strip() or "eastus"
        voice = self._settings.speech_tts_voice or self._settings.speech_tts_model
        if not voice:
            raise SpeechProviderError("Azure neural voice is not set.")
        ssml = (
            "<speak version='1.0' xml:lang='fa-IR'>"
            f"<voice name='{escape(voice)}'>{escape(text)}</voice>"
            "</speak>"
        )
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1",
                headers={
                    "Ocp-Apim-Subscription-Key": key,
                    "Content-Type": "application/ssml+xml",
                    "X-Microsoft-OutputFormat": "audio-16khz-128kbitrate-mono-mp3",
                    "User-Agent": "voice-assist",
                },
                content=ssml.encode("utf-8"),
            )
        _fail(response, "Azure TTS")
        if not response.content:
            raise SpeechProviderError("Azure TTS returned empty audio.")
        return response.content

    async def _sonex(self, text: str) -> bytes:
        key = self._settings.sonex_api_key.strip()
        body: dict[str, str] = {"text": text, "output_format": "mp3", "language": "auto"}
        voice = self._settings.sonex_voice_id.strip() or self._settings.speech_tts_voice.strip()
        if voice:
            body["voice_id"] = voice
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                "https://api.sonexlabs.com/v1/speech",
                headers={"Authorization": f"Bearer {key}"},
                json=body,
            )
        _fail(response, "Sonex")
        if not response.content:
            raise SpeechProviderError("Sonex returned empty audio.")
        return response.content
