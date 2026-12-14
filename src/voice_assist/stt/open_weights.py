import asyncio
import importlib.util
import logging
import tempfile
import threading

from voice_assist.config.settings import Settings
from voice_assist.providers.errors import SpeechProviderError

_log = logging.getLogger("voice_assist.stt")

_CACHE: dict[str, object] = {}
_LOCK = threading.Lock()


def _need(module: str, install: str) -> None:
    if importlib.util.find_spec(module) is None:
        raise SpeechProviderError(f"این مدل محلی به بستهٔ {install} نیاز دارد.")


def _hyp_text(hyps: object) -> str:
    if isinstance(hyps, tuple):
        hyps = hyps[0]
    if not hyps:
        return ""
    first = hyps[0]
    if isinstance(first, str):
        return first.strip()
    text = getattr(first, "text", None)
    if text:
        return str(text).strip()
    return str(first).strip()


class OpenWeightsSTT:
    """Self-hosted Persian ASR. Weights download on first use into the Hugging Face cache."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def transcribe(self, audio_bytes: bytes, *, mime_type: str = "audio/wav") -> str:
        return await asyncio.to_thread(self._transcribe_sync, audio_bytes, mime_type)

    def _transcribe_sync(self, audio_bytes: bytes, mime_type: str) -> str:
        from voice_assist.stt.audio_io import load_mono_float

        try:
            samples = load_mono_float(audio_bytes, mime_type)
        except ValueError as exc:
            raise SpeechProviderError(str(exc)) from exc
        family = self._settings.speech_stt_family or "whisper"
        repo = self._settings.speech_stt_model
        if not repo:
            raise SpeechProviderError("مدل گفتار به متن انتخاب نشده است.")
        prompt = (self._settings.stt_initial_prompt or "").strip()
        if family == "whisper":
            return _whisper(repo, samples, prompt)
        if family == "wav2vec2":
            return _wav2vec2(repo, samples)
        if family == "seamless":
            return _seamless(repo, samples)
        if family == "nemo":
            return _nemo(repo, samples, prompt="fa-IR" if "nemotron" in repo else "")
        raise SpeechProviderError(f"خانوادهٔ مدل '{family}' برای گفتار به متن پیاده‌سازی نشده است.")


def _persian_only(repo: str) -> bool:
    name = repo.lower()
    return "persian" in name or "farsi" in name or "buzzasr" in name or "taraneh" in name


def _generate_whisper(model, processor, features, device: str, *, lock_language: bool, prompt: str):
    import torch

    base = {"num_beams": 5, "repetition_penalty": 1.15, "no_repeat_ngram_size": 3}
    if lock_language:
        base["language"] = "fa"
        base["task"] = "transcribe"
    attempts = [dict(base)]
    if prompt and hasattr(processor, "get_prompt_ids"):
        try:
            with_prompt = dict(base)
            with_prompt["prompt_ids"] = processor.get_prompt_ids(prompt, return_tensors="pt").to(device)
            attempts.insert(0, with_prompt)
        except Exception:
            _log.debug("Whisper initial prompt was skipped", exc_info=True)
    last_error: Exception | None = None
    with torch.no_grad():
        for kwargs in attempts:
            try:
                return model.generate(features, **kwargs)
            except (TypeError, ValueError) as exc:
                last_error = exc
                _log.debug("Whisper decode options were rejected (%s)", exc)
        fallback = {}
        if lock_language and hasattr(processor, "get_decoder_prompt_ids"):
            fallback["forced_decoder_ids"] = processor.get_decoder_prompt_ids(
                language="persian",
                task="transcribe",
            )
        try:
            return model.generate(features, **fallback)
        except (TypeError, ValueError):
            if last_error:
                raise last_error
            raise


def _torch_device() -> str:
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    try:
        major, _minor = torch.cuda.get_device_capability()
    except Exception:
        return "cpu"
    # The installed CUDA wheel only runs on compute capability 7.5 and newer.
    if major < 7:
        _log.info("GPU compute capability %s.0 is too old for this PyTorch; using CPU", major)
        return "cpu"
    return "cuda"


def _whisper(repo: str, samples, prompt: str) -> str:
    lock_language = not _persian_only(repo)
    if repo == "openai/whisper-large-v3" and importlib.util.find_spec("faster_whisper"):
        return _faster_whisper(samples, prompt)
    _need("transformers", "transformers")
    _need("torch", "torch")
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    device = _torch_device()
    dtype = torch.float16 if device == "cuda" else torch.float32
    key = f"whisper:{repo}:{device}"
    with _LOCK:
        loaded = _CACHE.get(key)
        if loaded is None:
            processor = AutoProcessor.from_pretrained(repo)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(repo, torch_dtype=dtype).to(device)
            model.eval()
            loaded = (processor, model)
            _CACHE[key] = loaded
    processor, model = loaded
    features = processor(samples, sampling_rate=16000, return_tensors="pt").input_features.to(device)
    if device == "cuda":
        features = features.half()
    ids = _generate_whisper(
        model,
        processor,
        features,
        device,
        lock_language=lock_language,
        prompt=prompt,
    )
    text = processor.batch_decode(ids, skip_special_tokens=True)[0]
    return text.strip()


def _faster_whisper(samples, prompt: str) -> str:
    key = "faster:large-v3"
    with _LOCK:
        model = _CACHE.get(key)
        if model is None:
            from faster_whisper import WhisperModel

            model = WhisperModel("large-v3", device="cpu", compute_type="int8")
            _CACHE[key] = model
    kwargs = {
        "language": "fa",
        "beam_size": 5,
        "repetition_penalty": 1.15,
        "no_repeat_ngram_size": 3,
        "condition_on_previous_text": False,
        "vad_filter": False,
    }
    if prompt:
        kwargs["initial_prompt"] = prompt
    optional = [
        "no_repeat_ngram_size",
        "repetition_penalty",
        "condition_on_previous_text",
        "vad_filter",
        "initial_prompt",
    ]
    last_error: Exception | None = None
    for _ in range(len(optional) + 1):
        try:
            segments, _info = model.transcribe(samples, **kwargs)
            return " ".join(segment.text.strip() for segment in segments).strip()
        except (TypeError, ValueError) as exc:
            last_error = exc
            dropped = False
            for key in list(optional):
                if key in kwargs:
                    kwargs.pop(key, None)
                    optional.remove(key)
                    dropped = True
                    break
            if not dropped:
                raise
    if last_error:
        raise last_error
    return ""


def _wav2vec2(repo: str, samples) -> str:
    _need("transformers", "transformers")
    _need("torch", "torch")
    import torch
    from transformers import AutoModelForCTC, AutoProcessor

    key = f"wav2vec2:{repo}"
    with _LOCK:
        loaded = _CACHE.get(key)
        if loaded is None:
            processor = AutoProcessor.from_pretrained(repo)
            model = AutoModelForCTC.from_pretrained(repo)
            model.eval()
            loaded = (processor, model)
            _CACHE[key] = loaded
    processor, model = loaded
    inputs = processor(samples, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        logits = model(inputs.input_values).logits
    predicted = torch.argmax(logits, dim=-1)
    return processor.batch_decode(predicted)[0].strip()


def _seamless(repo: str, samples) -> str:
    _need("transformers", "transformers")
    _need("torch", "torch")
    import torch
    from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText

    key = f"seamless:{repo}"
    with _LOCK:
        loaded = _CACHE.get(key)
        if loaded is None:
            processor = AutoProcessor.from_pretrained(repo)
            model = SeamlessM4Tv2ForSpeechToText.from_pretrained(repo)
            model.eval()
            loaded = (processor, model)
            _CACHE[key] = loaded
    processor, model = loaded
    inputs = processor(audios=samples, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        ids = model.generate(**inputs, tgt_lang="pes")
    return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def _nemo(repo: str, samples, prompt: str) -> str:
    _need("nemo", 'nemo_toolkit[asr]')
    import nemo.collections.asr as nemo_asr

    from voice_assist.stt.audio_io import write_wav

    key = f"nemo:{repo}"
    with _LOCK:
        model = _CACHE.get(key)
        if model is None:
            try:
                model = nemo_asr.models.ASRModel.from_pretrained(repo)
            except Exception:
                from huggingface_hub import hf_hub_download

                filename = f"{repo.rsplit('/', 1)[-1]}.nemo"
                path = hf_hub_download(repo, filename)
                model = nemo_asr.models.ASRModel.restore_from(path)
            _CACHE[key] = model
    if prompt and hasattr(model, "set_inference_prompt"):
        model.set_inference_prompt(prompt)
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        write_wav(tmp.name, samples)
        hyps = model.transcribe([tmp.name])
    return _hyp_text(hyps)
