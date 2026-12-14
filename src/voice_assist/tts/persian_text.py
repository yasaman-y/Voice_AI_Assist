"""Prepare Persian text so a voice does not misread Arabic letters or drop the half-space."""

import re

_ARABIC_TO_PERSIAN = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "ة": "ه",
        "ۀ": "ه",
    }
)
_EASTERN_TO_PERSIAN_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹")
_ZWNJ = "\u200c"


def normalize_persian_for_tts(text: str) -> str:
    """Fold Arabic yeh/kaf into Persian and keep ZWNJ (می‌خوام stays one word)."""
    return text.translate(_ARABIC_TO_PERSIAN)


def _hazm_normalize(text: str) -> str | None:
    try:
        from hazm import Normalizer
    except Exception:
        return None
    normalizer = getattr(_hazm_normalize, "impl", None)
    if normalizer is None:
        try:
            normalizer = Normalizer()
        except Exception:
            return None
        _hazm_normalize.impl = normalizer
    try:
        return normalizer.normalize(text).strip()
    except Exception:
        return None


def normalize_persian_transcript(text: str) -> str:
    """Fold Arabic letters and digits, and restore half-spaces STT often drops."""
    cleaned = (text or "").replace("\u0640", "")
    cleaned = cleaned.translate(_ARABIC_TO_PERSIAN).translate(_EASTERN_TO_PERSIAN_DIGITS)
    cleaned = re.sub(rf"[ \t]*{_ZWNJ}[ \t]*", _ZWNJ, cleaned)
    cleaned = re.sub(rf"{_ZWNJ}{{2,}}", _ZWNJ, cleaned)
    cleaned = re.sub(
        rf"(?<![\u0600-\u06FF])(نمی|می)[ \t]+(?=[\u0600-\u06FF])",
        rf"\1{_ZWNJ}",
        cleaned,
    )
    cleaned = re.sub(
        rf"(?<=[\u0600-\u06FF])[ \t]+(های|ها)(?![\u0600-\u06FF])",
        rf"{_ZWNJ}\1",
        cleaned,
    )
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    hazm = _hazm_normalize(cleaned)
    return hazm if hazm else cleaned
