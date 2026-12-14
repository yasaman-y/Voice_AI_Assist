"""Find misheard, meaningless words in a Persian transcript and suggest fixes."""

import json
import logging
import re
from dataclasses import dataclass

from openai import APIStatusError

from voice_assist.config.settings import Settings

_log = logging.getLogger("voice_assist.hearing")

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

_REVIEW_PROMPT = """تو بازبین گفتار به متن برای یک دستیار رزرو فارسی هستی.
متن از روی صدای کاربر آمده است. فقط واژه‌هایی را پیدا کن که بی‌معنی‌اند یا واضح است که اشتباه شنیده شده‌اند، مثل «اتوخیر».
واژه‌های عادی، نام‌های محتمل، عدد، ساعت و جملهٔ روشن را علامت نزن.
برای هر واژهٔ نامفهوم ۲ تا ۴ جملهٔ کامل پیشنهاد بده.
هر پیشنهاد باید کل متن باشد، با همان واژه که اصلاح شده؛ یک واژهٔ تنها ننویس.
اگر چیزی نامفهوم نیست، unclear را خالی بگذار.
فقط JSON برگردان:
{"unclear":[{"word":"...","suggestions":["جملهٔ کامل اول","جملهٔ کامل دوم"]}]}

متن:
"""


@dataclass(frozen=True)
class UnclearWord:
    word: str
    suggestions: list[str]


def to_suggestion_sentence(transcript: str, word: str, suggestion: str) -> str:
    """Turn a short fix into the full spoken sentence."""
    spoken = " ".join((transcript or "").split())
    option = " ".join((suggestion or "").split())
    if not option or option == word or option == spoken:
        return ""
    neighbors = [part for part in spoken.replace(word, " ").split() if len(part) > 2]
    if any(part in option for part in neighbors):
        return option
    if word and word in spoken:
        return spoken.replace(word, option, 1)
    return option


def parse_hearing_review(raw: str, transcript: str) -> list[UnclearWord]:
    """Keep sentence rewrites for words that actually appear in the transcript."""
    text = _FENCE.sub("", (raw or "").strip())
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return []
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    items = payload.get("unclear") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return []
    found: list[UnclearWord] = []
    seen: set[str] = set()
    spoken = transcript or ""
    for item in items:
        if not isinstance(item, dict):
            continue
        word = str(item.get("word") or "").strip()
        if len(word) < 2 or word in seen or word not in spoken:
            continue
        suggestions: list[str] = []
        for option in item.get("suggestions") or []:
            sentence = to_suggestion_sentence(spoken, word, str(option))
            if not sentence or sentence in suggestions:
                continue
            suggestions.append(sentence)
            if len(suggestions) == 4:
                break
        if len(suggestions) < 2:
            continue
        seen.add(word)
        found.append(UnclearWord(word=word, suggestions=suggestions))
        if len(found) == 3:
            break
    return found


async def review_transcript(settings: Settings, transcript: str) -> list[UnclearWord]:
    """Ask the chat model which words are nonsense. Failures leave the turn unchanged."""
    spoken = (transcript or "").strip()
    if len(spoken) < 2 or not settings.has_llm_credentials():
        return []
    from voice_assist.config.gemini_models import gemini_chat_candidates
    from voice_assist.providers.clients import build_llm_client

    client = build_llm_client(settings)
    messages = [
        {"role": "system", "content": "You reply with JSON only."},
        {"role": "user", "content": _REVIEW_PROMPT + spoken},
    ]
    models = (
        gemini_chat_candidates(settings.gemini_model)
        if settings.llm_provider == "gemini"
        else [settings.resolved_llm_model()]
    )
    last_exc: Exception | None = None
    for model in models:
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0,
            )
            content = response.choices[0].message.content or ""
            return parse_hearing_review(content, spoken)
        except APIStatusError as exc:
            if exc.status_code == 404 and model != models[-1]:
                last_exc = exc
                continue
            _log.warning("Hearing review failed (%s); using the transcript as heard.", exc)
            return []
        except Exception as exc:
            _log.warning("Hearing review failed (%s); using the transcript as heard.", exc)
            return []
    if last_exc:
        _log.warning("Hearing review failed (%s); using the transcript as heard.", last_exc)
    return []
