"""Prepare Persian text so a voice does not misread Arabic letters or drop the half-space."""

_ARABIC_TO_PERSIAN = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "ة": "ه",
        "ۀ": "ه",
    }
)


def normalize_persian_for_tts(text: str) -> str:
    """Fold Arabic yeh/kaf into Persian and keep ZWNJ (می‌خوام stays one word)."""
    return text.translate(_ARABIC_TO_PERSIAN)
