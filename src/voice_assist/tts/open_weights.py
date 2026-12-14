import asyncio
import importlib.util
import tempfile
import threading
from pathlib import Path

from voice_assist.config.settings import PROJECT_ROOT, Settings
from voice_assist.providers.errors import SpeechProviderError
from voice_assist.tts.persian_text import normalize_persian_for_tts

_CACHE: dict[str, object] = {}
_LOCK = threading.Lock()


def _need(module: str, install: str) -> None:
    if importlib.util.find_spec(module) is None:
        raise SpeechProviderError(f"این مدل محلی به بستهٔ {install} نیاز دارد.")


class OpenWeightsTTS:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def synthesize(self, text: str) -> bytes:
        return await asyncio.to_thread(self._synthesize_sync, normalize_persian_for_tts(text))

    def _synthesize_sync(self, text: str) -> bytes:
        family = self._settings.speech_tts_family
        model = self._settings.speech_tts_model
        if family == "piper":
            return _piper(self._settings, model, text)
        if family == "mms":
            return _mms(model, text)
        if family == "xtts":
            return _xtts(self._settings, text)
        if family == "audio8":
            raise SpeechProviderError(
                "Audio8-TTS-Persian وزن باز Apache 2.0 است، ولی سنتزش به کد "
                "https://github.com/ard9/Audio8-Persian-TTS وابسته است و در این سرور "
                f"یک‌مرحله‌ای نیست. شناسهٔ وزن: {model}"
            )
        if family == "tacotron":
            raise SpeechProviderError(
                "ManaTTS Tacotron2 وزن CC0 دارد، ولی اجرا با نوت‌بوک inference همان مخزن است: "
                f"{model} و https://github.com/MahtaFetrat/ManaTTS-Persian-Tacotron2-Model"
            )
        raise SpeechProviderError(f"خانوادهٔ مدل '{family}' برای متن به صدا پیاده‌سازی نشده است.")


def _piper_dir(settings: Settings) -> Path:
    if settings.local_piper_dir.strip():
        return Path(settings.local_piper_dir).expanduser()
    return PROJECT_ROOT / "models" / "tts"


def _piper(settings: Settings, stem: str, text: str) -> bytes:
    _need("piper", "piper-tts")
    from piper import PiperVoice

    directory = _piper_dir(settings)
    onnx = directory / f"{stem}.onnx"
    if not onnx.is_file():
        raise SpeechProviderError(
            f"فایل Piper پیدا نشد: {onnx}. فایل onnx و onnx.json همان صدا را در این پوشه بگذارید."
        )
    key = f"piper:{onnx}"
    with _LOCK:
        voice = _CACHE.get(key)
        if voice is None:
            voice = PiperVoice.load(str(onnx))
            _CACHE[key] = voice
    import wave

    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        synthesize = getattr(voice, "synthesize_wav", None)
        if synthesize is None:
            raise SpeechProviderError("نسخهٔ piper-tts متد synthesize_wav ندارد.")
        with wave.open(tmp.name, "wb") as handle:
            synthesize(text, handle)
        return Path(tmp.name).read_bytes()


def _mms(repo: str, text: str) -> bytes:
    _need("transformers", "transformers")
    _need("torch", "torch")
    import torch
    from transformers import AutoTokenizer, VitsModel

    from voice_assist.stt.audio_io import wav_bytes

    key = f"mms:{repo}"
    with _LOCK:
        loaded = _CACHE.get(key)
        if loaded is None:
            tokenizer = AutoTokenizer.from_pretrained(repo)
            model = VitsModel.from_pretrained(repo)
            model.eval()
            loaded = (tokenizer, model)
            _CACHE[key] = loaded
    tokenizer, model = loaded
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        waveform = model(**inputs).waveform
    samples = waveform.squeeze().cpu().numpy()
    rate = int(getattr(model.config, "sampling_rate", 16000))
    return wav_bytes(samples, rate)


def _xtts(settings: Settings, text: str) -> bytes:
    _need("TTS", "TTS")
    speaker = settings.local_xtts_speaker_wav.strip()
    if not speaker or not Path(speaker).expanduser().is_file():
        raise SpeechProviderError(
            "ParsVoice به یک WAV نمونه نیاز دارد. LOCAL_XTTS_SPEAKER_WAV را تنظیم کنید. "
            "وزن: MohammadJRanjbar/ParsVoice-XTTS. مجوز وزن MIT؛ دادهٔ آموزش CC BY-NC 4.0. "
            "پایهٔ XTTS ممکن است محدودیت تجاری Coqui داشته باشد."
        )
    model_dir = PROJECT_ROOT / "models" / "tts" / "parsvoice"
    config = model_dir / "config.json"
    if not config.is_file():
        raise SpeechProviderError(
            "وزن ParsVoice در models/tts/parsvoice پیدا نشد. مخزن "
            "MohammadJRanjbar/ParsVoice-XTTS را آنجا دانلود کنید."
        )
    from TTS.api import TTS

    key = f"xtts:{model_dir}"
    with _LOCK:
        engine = _CACHE.get(key)
        if engine is None:
            engine = TTS(model_path=str(model_dir), config_path=str(config)).to("cpu")
            _CACHE[key] = engine
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        out = tmp.name
    try:
        engine.tts_to_file(text=text, speaker_wav=str(Path(speaker).expanduser()), language="fa", file_path=out)
        return Path(out).read_bytes()
    finally:
        Path(out).unlink(missing_ok=True)
