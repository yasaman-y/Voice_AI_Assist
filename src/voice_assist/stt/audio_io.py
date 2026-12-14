import io
import wave

import numpy as np


def _read_wav(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(audio_bytes), "rb") as src:
        channels = src.getnchannels()
        sample_width = src.getsampwidth()
        rate = src.getframerate()
        frames = src.readframes(src.getnframes())
    if sample_width == 2:
        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        samples = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError("WAV must be 16-bit or 32-bit PCM.")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, rate


def _read_soundfile(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    import soundfile as sf

    samples, rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    array = np.asarray(samples, dtype=np.float32)
    if array.ndim > 1:
        array = array.mean(axis=1)
    return array, int(rate)


def resample(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Convert to the rate speech models expect. Prefers a band-limited resample."""
    audio = np.asarray(samples, dtype=np.float32)
    if src_sr == dst_sr or audio.size == 0:
        return audio
    try:
        from math import gcd

        import scipy.signal

        divisor = gcd(int(src_sr), int(dst_sr))
        converted = scipy.signal.resample_poly(audio, int(dst_sr) // divisor, int(src_sr) // divisor)
        return np.asarray(converted, dtype=np.float32)
    except Exception:
        source = audio
        if dst_sr < src_sr:
            window = max(1, int(round(src_sr / dst_sr)))
            if window > 1:
                kernel = np.ones(window, dtype=np.float32) / window
                source = np.convolve(source, kernel, mode="same")
        count = max(1, int(round(len(audio) * float(dst_sr) / float(src_sr))))
        old_x = np.linspace(0.0, 1.0, num=len(source), endpoint=False)
        new_x = np.linspace(0.0, 1.0, num=count, endpoint=False)
        return np.interp(new_x, old_x, source).astype(np.float32)


def load_mono_float(audio_bytes: bytes, mime_type: str, target_sr: int = 16000) -> np.ndarray:
    mime = (mime_type or "").split(";")[0].strip().lower()
    if mime in {"audio/wav", "audio/x-wav", "audio/wave"} or audio_bytes[:4] == b"RIFF":
        samples, rate = _read_wav(audio_bytes)
    else:
        try:
            samples, rate = _read_soundfile(audio_bytes)
        except Exception as exc:
            raise ValueError(
                "Open-weight models need WAV or FLAC. The browser recorder already sends WAV."
            ) from exc
    return resample(samples, rate, target_sr)


def write_wav(path: str, samples: np.ndarray, sample_rate: int = 16000) -> None:
    pcm = np.clip(samples, -1.0, 1.0)
    ints = (pcm * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as dst:
        dst.setnchannels(1)
        dst.setsampwidth(2)
        dst.setframerate(sample_rate)
        dst.writeframes(ints.tobytes())


def wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    pcm = np.clip(samples, -1.0, 1.0)
    ints = (pcm * 32767.0).astype(np.int16)
    with wave.open(buf, "wb") as dst:
        dst.setnchannels(1)
        dst.setsampwidth(2)
        dst.setframerate(sample_rate)
        dst.writeframes(ints.tobytes())
    return buf.getvalue()
