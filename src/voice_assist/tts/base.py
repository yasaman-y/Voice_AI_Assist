from typing import Protocol


class TextToSpeechProvider(Protocol):
    async def synthesize(self, text: str) -> bytes:
        """Return audio bytes (e.g. MP3 or WAV)."""
        ...