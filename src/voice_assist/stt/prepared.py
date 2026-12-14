"""Run every speech engine on cleaned 16 kHz mono audio, then normalize Persian script."""

import asyncio

from voice_assist.stt.prepare import prepare_wav_chunks
from voice_assist.tts.persian_text import normalize_persian_transcript


class PreparedSTT:
    def __init__(self, inner, settings=None) -> None:
        self._inner = inner
        self._settings = settings
        self.last_tokens = 0

    async def transcribe(self, audio_bytes: bytes, *, mime_type: str = "audio/wav") -> str:
        chunks, mime = await asyncio.to_thread(
            prepare_wav_chunks, audio_bytes, mime_type, self._settings
        )
        parts: list[str] = []
        total = 0
        for chunk in chunks:
            if hasattr(self._inner, "last_tokens"):
                self._inner.last_tokens = 0
            text = await self._inner.transcribe(chunk, mime_type=mime)
            total += int(getattr(self._inner, "last_tokens", 0) or 0)
            spoken = " ".join((text or "").split())
            if spoken:
                parts.append(spoken)
        self.last_tokens = total
        return normalize_persian_transcript(" ".join(parts))
