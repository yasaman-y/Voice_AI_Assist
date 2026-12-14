"""Find misheard, meaningless words in a Persian transcript and suggest fixes."""

import json
import logging
import re
from dataclasses import dataclass

from openai import APIStatusError

from voice_assist.config.settings import Settings
from voice_assist.llm.token_usage import chat_total_tokens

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


@dataclass(frozen=True)
class TranscriptCorrection:
    corrected: str
    alternatives: list[str]
    tokens: int = 0


_CORRECT_PROMPT = """تو فقط غلط‌های واضح شنیداری را درست می‌کنی.
متن، همان حرف کاربر است. معنی، واژه‌ها و ترتیب را عوض نکن.
چیزی به جمله اضافه یا از آن حذف نکن. آن را رسمی، محاوره‌ای یا کامل‌تر نکن.
اگر جمله قابل فهم است، همان را بدون تغییر برگردان و alternatives را خالی بگذار.
فقط واژه‌ای را عوض کن که بی‌معنی است یا واضح است اشتباه شنیده شده.
اگر مطمئن نیستی، همان متن را برگردان.
alternatives را فقط برای همان واژهٔ مبهم بگذار و هر کدام یک جملهٔ کامل نزدیک به متن باشد.
فقط JSON برگردان:
{"corrected":"همان جمله با کمترین اصلاح","alternatives":[]}

متن:
"""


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


def _same_sentence(left: str, right: str) -> bool:
    return " ".join((left or "").split()) == " ".join((right or "").split())


_CONTENT = re.compile(r"[^\w]+", re.UNICODE)


def _content_words(text: str) -> list[str]:
    return _CONTENT.sub(" ", (text or "").replace("\u200c", "")).split()


def sentences_close(heard: str, corrected: str) -> bool:
    """True when the correction only touches a little of what was said."""
    from difflib import SequenceMatcher

    left = (heard or "").replace("\u200c", " ").split()
    right = (corrected or "").replace("\u200c", " ").split()
    if not left or not right or left == right:
        return True
    return SequenceMatcher(a=left, b=right).ratio() >= 0.72


def parse_transcript_correction(raw: str, transcript: str) -> TranscriptCorrection:
    """Best corrected sentence, plus other full-sentence readings when the audio is ambiguous."""
    spoken = " ".join((transcript or "").split())
    text = _FENCE.sub("", (raw or "").strip())
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return TranscriptCorrection(spoken, [])
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return TranscriptCorrection(spoken, [])
    if not isinstance(payload, dict):
        return TranscriptCorrection(spoken, [])
    corrected = " ".join(str(payload.get("corrected") or "").split())
    if len(corrected) < 2:
        corrected = spoken
    alternatives: list[str] = []
    for option in payload.get("alternatives") or []:
        sentence = " ".join(str(option or "").split())
        if len(sentence) < 2 or _same_sentence(sentence, corrected) or sentence in alternatives:
            continue
        alternatives.append(sentence)
        if len(alternatives) == 3:
            break
    return TranscriptCorrection(corrected, alternatives)


async def correct_transcript(settings: Settings, transcript: str) -> TranscriptCorrection:
    """Ask the selected chat model for the best reading of an STT sentence."""
    spoken = " ".join((transcript or "").split())
    if len(spoken) < 2 or not settings.has_llm_credentials():
        return TranscriptCorrection(spoken, [])
    from voice_assist.config.gemini_models import gemini_chat_candidates
    from voice_assist.providers.clients import build_llm_client

    client = build_llm_client(settings)
    messages = [
        {"role": "system", "content": "You reply with JSON only."},
        {"role": "user", "content": _CORRECT_PROMPT + spoken},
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
            found = parse_transcript_correction(content, spoken)
            return TranscriptCorrection(found.corrected, found.alternatives, chat_total_tokens(response))
        except APIStatusError as exc:
            if exc.status_code == 404 and model != models[-1]:
                last_exc = exc
                continue
            _log.warning("Transcript correction failed (%s); showing the text as heard.", exc)
            return TranscriptCorrection(spoken, [])
        except Exception as exc:
            _log.warning("Transcript correction failed (%s); showing the text as heard.", exc)
            return TranscriptCorrection(spoken, [])
    if last_exc:
        _log.warning("Transcript correction failed (%s); showing the text as heard.", last_exc)
    return TranscriptCorrection(spoken, [])


@dataclass(frozen=True)
class SentenceSuggestion:
    word: str
    instead: str
    sentence: str
    alternatives: list[str]
    tokens: int = 0


_SUGGEST_PROMPT = """تو ویرایشگر متن استخراج‌شده از صدا هستی. به کاربر جواب نده.
سلام نکن، سؤال نپرس، و پاسخ دستیار ننویس.
اگر واژه‌ای غلط شنیده شده، همان واژه و واژهٔ درست را بنویس.
سپس یک جملهٔ کامل بساز که حرف خود کاربر باشد تا بتواند آن را به گفتگو بفرستد.
اگر چند خوانش ممکن است، تا ۳ جملهٔ کامل دیگر در alternatives بگذار.
اگر متن درست است، word و instead را خالی بگذار و sentence همان متن باشد.
فقط JSON برگردان:
{"word":"","instead":"","sentence":"جملهٔ کامل کاربر","alternatives":[]}

متن:
"""

_ASSISTANT_REPLY = ("چطور می‌توانم", "چطور میتونم", "کمکتان", "کمکتون", "روزتون بخیر", "روزت بخیر")


def parse_sentence_suggestion(raw: str, transcript: str) -> SentenceSuggestion:
    """A corrected word plus a full sentence the user can send to chat."""
    spoken = " ".join((transcript or "").split())
    text = _FENCE.sub("", (raw or "").strip())
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return SentenceSuggestion("", "", spoken, [])
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return SentenceSuggestion("", "", spoken, [])
    if not isinstance(payload, dict):
        return SentenceSuggestion("", "", spoken, [])
    sentence = " ".join(str(payload.get("sentence") or "").split())
    if len(sentence) < 2 or any(phrase in sentence and phrase not in spoken for phrase in _ASSISTANT_REPLY):
        sentence = spoken
    alternatives: list[str] = []
    for option in payload.get("alternatives") or []:
        other = " ".join(str(option or "").split())
        if len(other) < 2 or _same_sentence(other, sentence) or other in alternatives:
            continue
        if any(phrase in other and phrase not in spoken for phrase in _ASSISTANT_REPLY):
            continue
        alternatives.append(other)
        if len(alternatives) == 3:
            break
    word = " ".join(str(payload.get("word") or "").split())
    instead = " ".join(str(payload.get("instead") or "").split())
    if word and word not in spoken:
        word = ""
        instead = ""
    return SentenceSuggestion(word, instead, sentence, alternatives)


async def suggest_user_sentence(settings: Settings, transcript: str) -> SentenceSuggestion:
    """Suggest the corrected word and a complete sentence from the extracted text."""
    spoken = " ".join((transcript or "").split())
    if len(spoken) < 2 or not settings.has_llm_credentials():
        return SentenceSuggestion("", "", spoken, [])
    from voice_assist.config.gemini_models import gemini_chat_candidates
    from voice_assist.providers.clients import build_llm_client

    client = build_llm_client(settings)
    messages = [
        {"role": "system", "content": "You reply with JSON only."},
        {"role": "user", "content": _SUGGEST_PROMPT + spoken},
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
            found = parse_sentence_suggestion(content, spoken)
            return SentenceSuggestion(
                found.word,
                found.instead,
                found.sentence,
                found.alternatives,
                chat_total_tokens(response),
            )
        except APIStatusError as exc:
            if exc.status_code == 404 and model != models[-1]:
                last_exc = exc
                continue
            _log.warning("Sentence suggestion failed (%s); keeping the extracted text.", exc)
            return SentenceSuggestion("", "", spoken, [])
        except Exception as exc:
            _log.warning("Sentence suggestion failed (%s); keeping the extracted text.", exc)
            return SentenceSuggestion("", "", spoken, [])
    if last_exc:
        _log.warning("Sentence suggestion failed (%s); keeping the extracted text.", last_exc)
    return SentenceSuggestion("", "", spoken, [])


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


@dataclass(frozen=True)
class PolishedTranscript:
    text: str
    tokens: int = 0


_POLISH_PROMPT = """فقط نشانه‌گذاری و نیم‌فاصلهٔ این رونوشت را درست کن.
هیچ واژه‌ای را عوض، حذف یا اضافه نکن. محاوره را رسمی نکن.
اتاق را وقت یا نوبت ننویس. سلام و من را حذف نکن.
فقط خود متن را برگردان، بدون توضیح.

متن:
"""


def accept_polished_text(original: str, candidate: str) -> str:
    """Keep a cleanup only when it still says the same thing."""
    spoken = " ".join((original or "").split())
    cleaned = _FENCE.sub("", (candidate or "").strip())
    cleaned = " ".join(cleaned.split())
    if cleaned.startswith("{") and cleaned.endswith("}"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        try:
            payload = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return spoken
        if not isinstance(payload, dict):
            return spoken
        cleaned = " ".join(str(payload.get("text") or payload.get("corrected") or "").split())
    cleaned = re.sub(r"^(متن|رونوشت)\s*:\s*", "", cleaned).strip().strip("\"'«»")
    if len(cleaned) < 2:
        return spoken
    if _content_words(spoken) == _content_words(cleaned):
        return cleaned
    return spoken


async def polish_persian_transcript(settings: Settings, transcript: str) -> PolishedTranscript:
    """Fix Persian spelling, homophones, and punctuation without changing the meaning."""
    spoken = " ".join((transcript or "").split())
    if len(spoken) < 2 or not settings.stt_llm_cleanup or not settings.has_llm_credentials():
        return PolishedTranscript(spoken)
    from voice_assist.config.gemini_models import gemini_chat_candidates
    from voice_assist.providers.clients import build_llm_client

    client = build_llm_client(settings)
    messages = [
        {"role": "system", "content": "You reply with the corrected transcript only."},
        {"role": "user", "content": _POLISH_PROMPT + spoken},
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
            return PolishedTranscript(accept_polished_text(spoken, content), chat_total_tokens(response))
        except APIStatusError as exc:
            if exc.status_code == 404 and model != models[-1]:
                last_exc = exc
                continue
            _log.warning("Transcript cleanup failed (%s); keeping the recognized text.", exc)
            return PolishedTranscript(spoken)
        except Exception as exc:
            _log.warning("Transcript cleanup failed (%s); keeping the recognized text.", exc)
            return PolishedTranscript(spoken)
    if last_exc:
        _log.warning("Transcript cleanup failed (%s); keeping the recognized text.", last_exc)
    return PolishedTranscript(spoken)
