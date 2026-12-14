"""Turn a recording into the audio shape Persian speech models were trained on.

Normal speech stays at 1.0x. Only unusually fast speech is slowed, and only to
about 0.87x with pitch preserved. Slower than 0.85x stretches phonemes outside
what Whisper-style models expect.
"""

import logging
import os
import shutil
import subprocess
import tempfile

import numpy as np

from voice_assist.stt.audio_io import load_mono_float, resample, wav_bytes, write_wav

_log = logging.getLogger("voice_assist.stt")

TARGET_SR = 16000
MIN_TEMPO = 0.85
FAST_TEMPO = 0.87
FAST_SYLLABLES_PER_SEC = 7.0
_MISSING: set[str] = set()


def _opt(settings: object | None, name: str, default):
    if settings is None:
        return default
    return getattr(settings, name, default)


def _missing(name: str, message: str) -> None:
    if name in _MISSING:
        return
    _MISSING.add(name)
    _log.debug(message)


def highpass(samples: np.ndarray, sr: int, cutoff: float = 80.0) -> np.ndarray:
    """Cut rumble below `cutoff` Hz. Length stays the same."""
    audio = np.asarray(samples, dtype=np.float32)
    taps = 255
    if audio.size < taps or cutoff <= 0 or sr <= 0:
        return audio
    n = np.arange(taps) - (taps - 1) / 2.0
    coeffs = np.sinc(2.0 * cutoff / float(sr) * n)
    coeffs *= np.hamming(taps)
    total = float(np.sum(coeffs))
    if total:
        coeffs /= total
    coeffs = -coeffs
    coeffs[(taps - 1) // 2] += 1.0
    return np.convolve(audio, coeffs.astype(np.float32), mode="same").astype(np.float32)


def normalize_loudness(samples: np.ndarray, sr: int, target_lufs: float = -16.0) -> np.ndarray:
    """Lift quiet speech toward `target_lufs` without clipping the peaks."""
    audio = np.asarray(samples, dtype=np.float32)
    if audio.size == 0:
        return audio
    block = max(1, int(sr * 0.4))
    hop = max(1, int(sr * 0.1))
    if len(audio) < block:
        powers = np.asarray([float(np.mean(audio**2))], dtype=np.float64)
    else:
        powers = np.asarray(
            [float(np.mean(audio[i : i + block] ** 2)) for i in range(0, len(audio) - block + 1, hop)],
            dtype=np.float64,
        )
    absolute_gate = 10 ** ((-70.0 + 0.691) / 10.0)
    loud = powers[powers > absolute_gate]
    if loud.size == 0:
        return audio
    ungated = float(np.mean(loud))
    gated = loud[loud >= ungated * 10 ** (-1.0)]
    mean_square = float(np.mean(gated if gated.size else loud))
    if mean_square < 1e-8:
        return audio
    current = -0.691 + 10.0 * np.log10(mean_square)
    gain = float(np.clip(10 ** ((float(target_lufs) - current) / 20.0), 0.15, 12.0))
    out = audio * np.float32(gain)
    peak = float(np.max(np.abs(out)))
    if peak > 0.98:
        out *= np.float32(0.98 / peak)
    return out.astype(np.float32)


def _hop_rms(samples: np.ndarray, sr: int, frame_s: float = 0.025, hop_s: float = 0.01) -> tuple[np.ndarray, int]:
    frame = max(1, int(sr * frame_s))
    hop = max(1, int(sr * hop_s))
    if len(samples) < frame:
        return np.zeros(0, dtype=np.float32), hop
    starts = range(0, len(samples) - frame + 1, hop)
    values = [float(np.sqrt(np.mean(samples[start : start + frame] ** 2) + 1e-12)) for start in starts]
    return np.asarray(values, dtype=np.float32), hop


def syllable_rate(samples: np.ndarray, sr: int) -> float:
    """Rough syllables per second of voiced audio. Flat tones score near zero."""
    energy, hop = _hop_rms(samples, sr)
    if energy.size < 8:
        return 0.0
    smooth = np.convolve(energy, np.ones(3, dtype=np.float32) / 3.0, mode="same")
    voiced_cut = max(float(np.percentile(smooth, 60)) * 0.5, 1e-4)
    voiced_idx = np.flatnonzero(smooth > voiced_cut)
    if voiced_idx.size < 2:
        return 0.0
    span = float(voiced_idx[-1] - voiced_idx[0]) * hop / float(sr)
    if span < 0.4:
        return 0.0
    peak_cut = max(float(np.percentile(smooth, 75)), voiced_cut * 1.5)
    min_dist = max(1, int(0.08 * sr / hop))
    peaks = 0
    last = -min_dist
    for i in range(1, len(smooth) - 1):
        prominence = float(smooth[i] - max(smooth[i - 1], smooth[i + 1]))
        if smooth[i] < peak_cut or prominence < peak_cut * 0.12:
            continue
        if smooth[i] < smooth[i - 1] or smooth[i] <= smooth[i + 1]:
            continue
        if i - last < min_dist:
            continue
        peaks += 1
        last = i
    return peaks / span


def choose_tempo(samples: np.ndarray, sr: int, requested: float = 1.0, slow_fast: bool = True) -> float:
    """1.0 for normal speech. 0.85–0.90 only when the speaker is unusually fast."""
    tempo = float(requested or 1.0)
    if tempo < MIN_TEMPO:
        _log.info(
            "Requested speech tempo %.2f is slower than these models expect; using %.2f.",
            tempo,
            MIN_TEMPO,
        )
        tempo = MIN_TEMPO
    elif tempo > 1.0:
        tempo = 1.0
    if tempo < 0.995:
        return round(tempo, 2)
    if slow_fast and syllable_rate(samples, sr) >= FAST_SYLLABLES_PER_SEC:
        return FAST_TEMPO
    return 1.0


def _overlap_add_stretch(samples: np.ndarray, tempo: float) -> np.ndarray:
    """Lengthen audio while each window keeps its original pitch."""
    audio = np.asarray(samples, dtype=np.float32)
    hop_in = 160
    hop_out = max(hop_in + 1, int(round(hop_in / tempo)))
    win = 480
    if len(audio) <= win:
        return audio
    window = np.hanning(win).astype(np.float32)
    n_frames = 1 + (len(audio) - win) // hop_in
    out = np.zeros(hop_out * (n_frames - 1) + win, dtype=np.float32)
    weight = np.zeros_like(out)
    for i in range(n_frames):
        dest = i * hop_out
        frame = audio[i * hop_in : i * hop_in + win] * window
        out[dest : dest + win] += frame
        weight[dest : dest + win] += window
    return (out / np.maximum(weight, 1e-6)).astype(np.float32)


def _ffmpeg_atempo(samples: np.ndarray, sr: int, tempo: float) -> np.ndarray | None:
    if shutil.which("ffmpeg") is None:
        return None
    try:
        from voice_assist.stt.audio_io import _read_wav

        with tempfile.TemporaryDirectory() as folder:
            src = os.path.join(folder, "in.wav")
            dst = os.path.join(folder, "out.wav")
            write_wav(src, samples, sr)
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    src,
                    "-filter:a",
                    f"atempo={tempo:.2f}",
                    "-ar",
                    str(sr),
                    "-ac",
                    "1",
                    dst,
                ],
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0 or not os.path.isfile(dst):
                return None
            with open(dst, "rb") as handle:
                audio, rate = _read_wav(handle.read())
            return resample(audio, rate, sr)
    except Exception:
        _log.debug("ffmpeg atempo failed", exc_info=True)
        return None


def apply_tempo(samples: np.ndarray, sr: int, tempo: float) -> np.ndarray:
    if tempo >= 0.995:
        return np.asarray(samples, dtype=np.float32)
    tempo = min(1.0, max(MIN_TEMPO, float(tempo)))
    stretched = _ffmpeg_atempo(samples, sr, tempo)
    if stretched is not None and stretched.size:
        return stretched
    return _overlap_add_stretch(samples, tempo)


def _frame_rms(samples: np.ndarray, sr: int, frame_s: float = 0.02) -> tuple[np.ndarray, int]:
    frame = max(1, int(sr * frame_s))
    if len(samples) < frame:
        level = float(np.sqrt(np.mean(np.asarray(samples, dtype=np.float32) ** 2) + 1e-12)) if len(samples) else 0.0
        return np.asarray([level], dtype=np.float32), frame
    count = len(samples) // frame
    trimmed = np.asarray(samples[: count * frame], dtype=np.float32).reshape(count, frame)
    return np.sqrt(np.mean(trimmed**2, axis=1) + 1e-12).astype(np.float32), frame


def _merge_spans(spans: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start - merged[-1][1] <= gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _energy_spans(samples: np.ndarray, sr: int) -> list[tuple[int, int]]:
    levels, frame = _frame_rms(samples, sr)
    if levels.size == 0:
        return []
    thresh = max(float(np.percentile(levels, 55)) * 0.55, float(np.max(levels)) * 0.08, 1e-4)
    raw: list[tuple[int, int]] = []
    start = None
    for index, level in enumerate(levels):
        if level >= thresh and start is None:
            start = index * frame
        elif level < thresh and start is not None:
            raw.append((start, index * frame))
            start = None
    if start is not None:
        raw.append((start, len(samples)))
    return _merge_spans(raw, int(0.35 * sr))


def _silero_spans(samples: np.ndarray, sr: int) -> list[tuple[int, int]] | None:
    try:
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad
    except Exception:
        _missing("silero", "Silero VAD is not installed; long silences are cut with an energy detector.")
        return None
    try:
        model = getattr(_silero_spans, "model", None)
        if model is None:
            model = load_silero_vad()
            _silero_spans.model = model
        stamps = get_speech_timestamps(
            torch.from_numpy(np.asarray(samples, dtype=np.float32)),
            model,
            sampling_rate=sr,
            min_silence_duration_ms=800,
            speech_pad_ms=150,
        )
        return [(int(item["start"]), int(item["end"])) for item in stamps or []]
    except Exception:
        _log.debug("Silero VAD failed", exc_info=True)
        return None


def _speech_spans(samples: np.ndarray, sr: int) -> list[tuple[int, int]]:
    spans = _silero_spans(samples, sr)
    if spans is None:
        return _energy_spans(samples, sr)
    return spans


def collapse_long_silences(
    samples: np.ndarray,
    sr: int,
    *,
    max_silence: float = 0.8,
    keep: float = 0.28,
    pad: float = 0.12,
) -> np.ndarray:
    """Drop silent gaps longer than `max_silence` seconds. Short pauses stay."""
    audio = np.asarray(samples, dtype=np.float32)
    spans = _speech_spans(audio, sr)
    if not spans:
        return audio
    pad_n = int(pad * sr)
    padded: list[tuple[int, int]] = []
    for start, end in spans:
        padded.append((max(0, start - pad_n), min(len(audio), end + pad_n)))
    merged = _merge_spans(padded, 0)
    keep_n = int(keep * sr)
    max_n = int(max_silence * sr)
    pieces: list[np.ndarray] = []
    cursor = 0
    for start, end in merged:
        gap = start - cursor
        if gap > max_n:
            pieces.append(audio[max(0, start - keep_n) : start])
        elif gap > 0:
            pieces.append(audio[cursor:start])
        pieces.append(audio[start:end])
        cursor = end
    tail = len(audio) - cursor
    if tail > max_n:
        pieces.append(audio[cursor : cursor + keep_n])
    elif tail > 0:
        pieces.append(audio[cursor:])
    if not pieces:
        return audio
    return np.concatenate(pieces).astype(np.float32)


def _pause_ranges(samples: np.ndarray, sr: int, min_pause: float = 0.30) -> list[tuple[int, int]]:
    levels, frame = _frame_rms(samples, sr)
    if levels.size == 0:
        return []
    thresh = max(float(np.percentile(levels, 30)) * 1.8, float(np.median(levels)) * 0.35, 1e-4)
    silent = levels < thresh
    ranges: list[tuple[int, int]] = []
    start = None
    min_frames = max(1, int(min_pause / 0.02))
    for index, flag in enumerate(silent):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            if index - start >= min_frames:
                ranges.append((start * frame, index * frame))
            start = None
    if start is not None and len(silent) - start >= min_frames:
        ranges.append((start * frame, len(samples)))
    return ranges


def _quietest_cut(samples: np.ndarray, start: int, end: int, sr: int) -> int:
    start = max(0, start)
    end = min(len(samples), end)
    if end - start < sr // 5:
        return end
    levels, frame = _frame_rms(samples[start:end], sr)
    if levels.size == 0:
        return end
    return start + int(np.argmin(levels)) * frame


def split_at_pauses(
    samples: np.ndarray,
    sr: int,
    *,
    min_chunk: float = 15.0,
    max_chunk: float = 30.0,
) -> list[np.ndarray]:
    """Split long audio on pauses into 15–30 second pieces. Short clips stay whole."""
    audio = np.asarray(samples, dtype=np.float32)
    max_n = int(max_chunk * sr)
    if len(audio) <= max_n:
        return [audio]
    pauses = _pause_ranges(audio, sr)
    min_n = int(min_chunk * sr)
    cuts = [0]
    cursor = 0
    while len(audio) - cursor > max_n:
        window_end = cursor + max_n
        window_start = cursor + min_n
        candidates = [pause for pause in pauses if window_start <= pause[0] <= window_end]
        if candidates:
            target = cursor + int(22 * sr)
            pause = min(candidates, key=lambda item: abs(((item[0] + item[1]) // 2) - target))
            cut = (pause[0] + pause[1]) // 2
        else:
            cut = _quietest_cut(audio, window_end - int(5 * sr), window_end, sr)
        if cut <= cursor:
            cut = min(len(audio), cursor + max_n)
        cuts.append(cut)
        cursor = cut
    cuts.append(len(audio))
    parts = [audio[cuts[i] : cuts[i + 1]] for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]
    if len(parts) >= 2 and len(parts[-1]) < sr:
        parts[-2] = np.concatenate([parts[-2], parts[-1]])
        parts.pop()
    return parts or [audio]


def _spectral_denoise(samples: np.ndarray, sr: int) -> np.ndarray:
    """Subtract a noise floor learned from the quiet frames. Speech-only clips are left alone."""
    audio = np.asarray(samples, dtype=np.float32)
    frame = 512
    hop = 128
    if len(audio) < frame:
        return audio
    window = np.hanning(frame).astype(np.float32)
    starts = list(range(0, len(audio) - frame + 1, hop))
    if not starts or starts[-1] != len(audio) - frame:
        starts.append(len(audio) - frame)
    rms = np.asarray(
        [float(np.sqrt(np.mean(audio[start : start + frame] ** 2) + 1e-12)) for start in starts],
        dtype=np.float32,
    )
    noise_rms = float(np.percentile(rms, 20))
    loud_rms = float(np.percentile(rms, 80))
    if loud_rms < noise_rms * 2.2:
        return audio
    noise_mag = None
    count = 0
    specs: list[np.ndarray] = []
    for start, level in zip(starts, rms):
        spec = np.fft.rfft(audio[start : start + frame] * window)
        specs.append(spec)
        if level <= noise_rms * 1.15:
            mag = np.abs(spec)
            noise_mag = mag if noise_mag is None else noise_mag + mag
            count += 1
    if not count or noise_mag is None:
        return audio
    noise_mag = noise_mag / count
    out = np.zeros(len(audio), dtype=np.float32)
    weight = np.zeros(len(audio), dtype=np.float32)
    win2 = window * window
    kernel = np.asarray([1, 1, 2, 1, 1], dtype=np.float32)
    kernel /= kernel.sum()
    prev = None
    for start, spec in zip(starts, specs):
        gain = 1.0 - (1.5 * noise_mag) / (np.abs(spec) + 1e-8)
        gain = np.clip(gain, 0.08, 1.0).astype(np.float32)
        smooth = np.convolve(np.pad(gain, 2, mode="edge"), kernel, mode="valid")
        if prev is not None:
            smooth = 0.65 * smooth + 0.35 * prev
        prev = smooth
        cleaned = np.fft.irfft(spec * smooth, n=frame).astype(np.float32)
        out[start : start + frame] += cleaned * window
        weight[start : start + frame] += win2
    return (out / np.maximum(weight, 1e-8)).astype(np.float32)


def _try_deepfilter(samples: np.ndarray, sr: int) -> np.ndarray | None:
    try:
        import torch
        from df.enhance import enhance, init_df
    except Exception:
        _missing("deepfilternet", "DeepFilterNet is not installed; using the built-in denoiser.")
        return None
    try:
        loaded = getattr(_try_deepfilter, "loaded", None)
        if loaded is None:
            loaded = init_df()[:2]
            _try_deepfilter.loaded = loaded
        model, state = loaded
        tensor = torch.from_numpy(resample(samples, sr, 48000)).unsqueeze(0)
        with torch.no_grad():
            enhanced = enhance(model, state, tensor)
        out = np.asarray(enhanced.squeeze().detach().cpu().numpy(), dtype=np.float32)
        return resample(out, 48000, sr)
    except Exception:
        _log.debug("DeepFilterNet failed", exc_info=True)
        return None


def _try_rnnoise(samples: np.ndarray, sr: int) -> np.ndarray | None:
    try:
        from pyrnnoise import RNNoise
    except Exception:
        _missing("rnnoise", "RNNoise is not installed; using the built-in denoiser.")
        return None
    try:
        audio = np.clip(resample(samples, sr, 48000), -1.0, 1.0)
        ints = (audio * 32767.0).astype(np.int16).reshape(1, -1)
        frames = [np.asarray(frame).reshape(-1) for _prob, frame in RNNoise(sample_rate=48000).denoise_chunk(ints)]
        if not frames:
            return None
        merged = np.concatenate(frames).astype(np.float32) / 32768.0
        return resample(merged, 48000, sr)
    except Exception:
        _log.debug("RNNoise failed", exc_info=True)
        return None


def _try_demucs(samples: np.ndarray, sr: int) -> np.ndarray | None:
    try:
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except Exception:
        _missing("demucs", "Demucs is not installed; background music is not separated.")
        return None
    try:
        model = getattr(_try_demucs, "model", None)
        if model is None:
            model = get_model("htdemucs")
            model.eval()
            _try_demucs.model = model
        wav = resample(samples, sr, int(model.samplerate))
        mixture = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0).repeat(1, 2, 1)
        with torch.no_grad():
            sources = apply_model(model, mixture, device="cpu")
        names = list(getattr(model, "sources", []))
        index = names.index("vocals") if "vocals" in names else 0
        vocals = sources[0, index].mean(dim=0).detach().cpu().numpy().astype(np.float32)
        return resample(vocals, int(model.samplerate), sr)
    except Exception:
        _log.debug("Demucs failed", exc_info=True)
        return None


def reduce_noise(samples: np.ndarray, sr: int, *, strip_music: bool = False) -> np.ndarray:
    """Prefer DeepFilterNet or RNNoise, then Demucs for music, then a spectral gate."""
    for cleaner in (_try_deepfilter, _try_rnnoise):
        cleaned = cleaner(samples, sr)
        if cleaned is not None and cleaned.size:
            return cleaned
    audio = samples
    if strip_music:
        vocals = _try_demucs(samples, sr)
        if vocals is not None and vocals.size:
            audio = vocals
    return _spectral_denoise(audio, sr)


def prepare_wav_chunks(
    audio_bytes: bytes,
    mime_type: str = "audio/wav",
    settings: object | None = None,
) -> tuple[list[bytes], str]:
    """Return 16 kHz mono WAV pieces ready for a speech model."""
    try:
        samples = load_mono_float(audio_bytes, mime_type, target_sr=TARGET_SR)
    except Exception as exc:
        _log.warning("Could not normalize audio (%s); sending the original file.", exc)
        return [audio_bytes], mime_type
    if samples.size == 0:
        return [audio_bytes], mime_type
    samples = highpass(samples, TARGET_SR, 80.0)
    if bool(_opt(settings, "stt_denoise", True)):
        samples = reduce_noise(
            samples,
            TARGET_SR,
            strip_music=bool(_opt(settings, "stt_strip_music", True)),
        )
    samples = normalize_loudness(samples, TARGET_SR, float(_opt(settings, "stt_target_lufs", -16.0)))
    tempo = choose_tempo(
        samples,
        TARGET_SR,
        requested=float(_opt(settings, "stt_tempo", 1.0)),
        slow_fast=bool(_opt(settings, "stt_slow_fast_speech", True)),
    )
    if tempo < 0.995:
        _log.info("Slowing fast speech to %.2fx with pitch preserved.", tempo)
        samples = apply_tempo(samples, TARGET_SR, tempo)
    samples = collapse_long_silences(samples, TARGET_SR)
    parts = split_at_pauses(samples, TARGET_SR)
    chunks = [wav_bytes(part, TARGET_SR) for part in parts if part.size >= int(0.05 * TARGET_SR)]
    if not chunks:
        chunks = [wav_bytes(samples, TARGET_SR)]
    return chunks, "audio/wav"
