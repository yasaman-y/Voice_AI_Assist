import numpy as np

from voice_assist.config.settings import Settings
from voice_assist.llm.hearing_check import accept_polished_text
from voice_assist.stt.audio_io import _read_wav, wav_bytes
from voice_assist.stt.prepare import (
    apply_tempo,
    choose_tempo,
    collapse_long_silences,
    highpass,
    normalize_loudness,
    prepare_wav_chunks,
    split_at_pauses,
    syllable_rate,
)
from voice_assist.stt.prepared import PreparedSTT
from voice_assist.tts.persian_text import normalize_persian_transcript


def _tone(seconds: float, freq: float = 220.0, sr: int = 16000, amp: float = 0.2) -> np.ndarray:
    t = np.linspace(0.0, seconds, int(seconds * sr), endpoint=False)
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _bursts(rate: float, seconds: float = 2.0, sr: int = 16000) -> np.ndarray:
    audio = np.zeros(int(seconds * sr), dtype=np.float32)
    period = max(1, int(sr / rate))
    width = int(0.03 * sr)
    window = np.hanning(width).astype(np.float32)
    pulse = (0.7 * np.sin(2 * np.pi * np.linspace(0, 1, width, endpoint=False)) * window).astype(np.float32)
    for start in range(0, len(audio) - width, period):
        audio[start : start + width] += pulse
    return audio


def _zero_cross_rate(samples: np.ndarray) -> float:
    signs = np.sign(samples)
    signs[signs == 0] = 1
    return float(np.mean(np.abs(np.diff(signs)) > 0))


def test_highpass_removes_rumble():
    sr = 16000
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    mixed = (0.4 + 0.2 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    cleaned = highpass(mixed, sr, 80.0)
    assert abs(float(cleaned.mean())) < abs(float(mixed.mean())) * 0.25


def test_quiet_speech_is_lifted_without_clipping():
    quiet = _tone(1.0, amp=0.01)
    leveled = normalize_loudness(quiet, 16000, -16.0)
    assert float(np.max(np.abs(leveled))) > float(np.max(np.abs(quiet)))
    assert float(np.max(np.abs(leveled))) <= 0.98


def test_normal_speech_stays_at_full_speed_and_fast_speech_slows_slightly():
    assert syllable_rate(_tone(1.0), 16000) < 7.0
    assert syllable_rate(_bursts(4.0), 16000) < 7.0
    assert syllable_rate(_bursts(8.0), 16000) >= 7.0
    silence = np.zeros(16000, dtype=np.float32)
    assert choose_tempo(silence, 16000, requested=1.0, slow_fast=True) == 1.0
    assert choose_tempo(_bursts(8.0), 16000, requested=1.0, slow_fast=True) == 0.87
    assert choose_tempo(silence, 16000, requested=0.5, slow_fast=True) == 0.85
    assert choose_tempo(silence, 16000, requested=0.9, slow_fast=False) == 0.9


def test_pitch_stays_when_audio_is_slowed():
    tone = _tone(1.0, freq=440.0)
    slowed = apply_tempo(tone, 16000, 0.87)
    assert len(slowed) > len(tone) * 1.08
    original = _zero_cross_rate(tone)
    stretched = _zero_cross_rate(slowed)
    assert 0.85 <= stretched / original <= 1.15


def test_long_silences_are_shortened_and_both_phrases_remain():
    sr = 16000
    phrase = _tone(1.0)
    gap = np.zeros(int(2.5 * sr), dtype=np.float32)
    audio = np.concatenate([phrase, gap, phrase])
    shortened = collapse_long_silences(audio, sr)
    assert len(shortened) < len(audio) * 0.75
    assert float(np.max(np.abs(shortened[: sr // 2]))) > 0.05
    assert float(np.max(np.abs(shortened[-sr // 2 :]))) > 0.05


def test_long_audio_splits_on_a_pause():
    sr = 16000
    rng = np.random.default_rng(0)
    left = rng.normal(0, 0.1, int(18 * sr)).astype(np.float32)
    pause = np.zeros(int(0.6 * sr), dtype=np.float32)
    right = rng.normal(0, 0.1, int(18 * sr)).astype(np.float32)
    parts = split_at_pauses(np.concatenate([left, pause, right]), sr)
    assert len(parts) == 2
    assert all(10 * sr < len(part) < 30 * sr for part in parts)


def test_prepare_returns_16k_mono_wav():
    chunks, mime = prepare_wav_chunks(wav_bytes(_tone(0.6), 16000), "audio/wav")
    assert mime == "audio/wav"
    assert len(chunks) == 1
    samples, rate = _read_wav(chunks[0])
    assert rate == 16000
    assert samples.ndim == 1
    assert samples.size > 1000


def test_persian_transcript_folds_letters_digits_and_half_spaces():
    assert normalize_persian_transcript("كتاب ياس") == "کتاب یاس"
    assert normalize_persian_transcript("می خواهم") == "می‌خواهم"
    assert normalize_persian_transcript("کتاب ها") == "کتاب‌ها"
    assert normalize_persian_transcript("شماره ١٢٣") == "شماره ۱۲۳"
    assert "\u200c" in normalize_persian_transcript("می‌خوام")


def test_hint_is_a_word_list_and_gemini_must_not_copy_it():
    from voice_assist.stt.gemini_stt import gemini_transcribe_prompt

    hint = Settings.model_construct().stt_initial_prompt
    assert "اتاق" in hint
    assert "می‌خواهم" not in hint
    prompt = gemini_transcribe_prompt("fa", hint)
    assert "کلمه به کلمه" in prompt
    assert "کپی نکن" in prompt
    assert "می‌خواهم یک وقت رزرو کنم" not in prompt


def test_polish_keeps_the_spoken_words():
    heard = "سلام من میخوام یک اتاق رزرو کنم"
    assert accept_polished_text(heard, "می‌خواهم یک وقت رزرو کنم.") == heard
    assert accept_polished_text(heard, "سلام، من میخوام یک اتاق رزرو کنم.") == "سلام، من میخوام یک اتاق رزرو کنم."


def test_polish_keeps_punctuation_and_rejects_a_rewrite():
    assert accept_polished_text("سلام خوبی", "سلام، خوبی؟") == "سلام، خوبی؟"
    heard = "می‌خوام برای اتوخیر رزرو کنم"
    rewrite = "لطفاً برای فردا ساعت پنج یک میز در رستوران رزرو کنید"
    assert accept_polished_text(heard, rewrite) == heard
    assert accept_polished_text("سلام خوبی", '{"text":"سلام، خوبی؟"}') == "سلام، خوبی؟"


def test_language_defaults_to_persian():
    assert Settings.model_construct(speech_language="").resolved_stt_language() == "fa"
    assert Settings.model_construct(speech_language="fa-IR").resolved_stt_language() == "fa"
    assert Settings.model_construct(speech_language="auto").resolved_stt_language() == ""


async def test_prepared_stt_normalizes_the_transcript():
    class Dummy:
        last_tokens = 0

        async def transcribe(self, audio_bytes: bytes, *, mime_type: str = "audio/wav") -> str:
            self.last_tokens = 4
            return "سلام ي"

    text = await PreparedSTT(Dummy(), settings=None).transcribe(
        wav_bytes(_tone(0.4), 16000),
        mime_type="audio/wav",
    )
    assert text == "سلام ی"
