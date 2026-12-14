"""Gemini model ids verified via notebooks/09_test_gemini_key.ipynb (Dec 2025)."""

# Recommended default for LLM + STT (OpenAI-compatible chat).
GEMINI_RECOMMENDED_CHAT = "gemini-3.5-flash-lite"

# Alternate light model (works on the same API key).
GEMINI_ALTERNATE_CHAT = "gemini-3.8-flash"

# Order used for runtime fallback if the configured id returns 404.
GEMINI_CHAT_TRY_ORDER: tuple[str, ...] = (
    GEMINI_RECOMMENDED_CHAT,
    GEMINI_ALTERNATE_CHAT,
)

# Retired or unavailable on the public Gemini API (notebook cell 3).
GEMINI_RETIRED_CHAT: frozenset[str] = frozenset(
    {
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-2.5-flash",
    }
)


def resolve_gemini_chat_model(configured: str) -> str:
    """Map .env model to a known-good id without requiring the user to edit .env."""
    model = (configured or "").strip()
    if not model or model in GEMINI_RETIRED_CHAT:
        return GEMINI_RECOMMENDED_CHAT
    return model


def gemini_chat_candidates(configured: str) -> list[str]:
    """Configured model first, then notebook fallbacks (deduplicated)."""
    ordered = [resolve_gemini_chat_model(configured), configured.strip(), *GEMINI_CHAT_TRY_ORDER]
    out: list[str] = []
    seen: set[str] = set()
    for m in ordered:
        if not m or m in seen:
            continue
        seen.add(m)
        out.append(m)
    return out