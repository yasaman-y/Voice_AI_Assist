from typing import Protocol


class SpeechToTextProvider(Protocol):
    async def transcribe(self, audio_bytes: bytes, *, mime_type: str = "audio/wav") -> str:
        """Return transcript text for the given audio payload."""
        ...