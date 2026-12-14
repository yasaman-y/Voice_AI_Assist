"""Persian speech models: open weights you can self-host, and proprietary cloud APIs."""

from dataclasses import dataclass
from typing import Literal

from voice_assist.config.settings import AiProvider, Settings

SpeechKind = Literal["stt", "tts"]
SpeechSource = Literal["open", "proprietary"]


@dataclass(frozen=True)
class SpeechModel:
    id: str
    label: str
    kind: SpeechKind
    source: SpeechSource
    backend: str
    model: str
    license: str
    language: str = "fa"
    voice: str = ""
    family: str = ""
    notes: str = ""
    callable: bool = True
    # Open weights served through someone else's API (still needs a key).
    hosted: bool = False


def _stt(
    id: str,
    label: str,
    *,
    source: SpeechSource,
    backend: str,
    model: str,
    license: str,
    language: str = "fa",
    family: str = "",
    notes: str = "",
    callable: bool = True,
    hosted: bool = False,
) -> SpeechModel:
    return SpeechModel(
        id=id,
        label=label,
        kind="stt",
        source=source,
        backend=backend,
        model=model,
        license=license,
        language=language,
        family=family,
        notes=notes,
        callable=callable,
        hosted=hosted or source == "proprietary",
    )


def _tts(
    id: str,
    label: str,
    *,
    source: SpeechSource,
    backend: str,
    model: str,
    license: str,
    voice: str = "",
    family: str = "",
    notes: str = "",
    callable: bool = True,
    hosted: bool = False,
) -> SpeechModel:
    return SpeechModel(
        id=id,
        label=label,
        kind="tts",
        source=source,
        backend=backend,
        model=model,
        license=license,
        voice=voice,
        family=family,
        notes=notes,
        callable=callable,
        hosted=hosted or source == "proprietary",
    )


STT_MODELS: tuple[SpeechModel, ...] = (
    _stt(
        "local:taraneh-wbase",
        "Taraneh Whisper Base فارسی",
        source="open",
        backend="local",
        model="areffarhadi/Taraneh-WBase",
        license="MIT",
        family="whisper",
        notes="فاین‌تیون Whisper base روی حدود ۱۵۶۰ ساعت فارسی، شامل گفتار خودمانی. حدود ۲۹۰ مگابایت، روی CPU همین دستگاه اجرا می‌شود. FLEURS حدود ۷٫۹٪ WER.",
    ),
    _stt(
        "local:taraneh-wmedium",
        "Taraneh Whisper Medium فارسی",
        source="open",
        backend="local",
        model="areffarhadi/Taraneh-WMedium",
        license="MIT",
        family="whisper",
        notes="دقت بالاتر از نسخهٔ base (FLEURS حدود ۴٫۲٪ WER) ولی وزن حدود ۳ گیگابایت است و روی این دستگاه با حافظهٔ آزاد کم جا نمی‌شود.",
    ),
    _stt(
        "local:buzzasr-persian",
        "BuzzASR فارسی",
        source="open",
        backend="local",
        model="BuzzASR/persian",
        license="MIT",
        family="whisper",
        notes="بهترین دقت متن‌باز: حدود ۴٫۷٪ CER و ۱۴٫۵٪ WER روی FLEURS و Common Voice. فاین‌تیون Whisper Large v3.",
    ),
    _stt(
        "local:whisper-large-v3",
        "Whisper Large v3",
        source="open",
        backend="local",
        model="openai/whisper-large-v3",
        license="Apache-2.0",
        family="whisper",
        notes="وزن پایهٔ OpenAI. محلی با transformers یا faster-whisper.",
    ),
    _stt(
        "local:whisper-large-v3-turbo-persian",
        "Whisper Large v3 Turbo فارسی",
        source="open",
        backend="local",
        model="givia/whisper-large-v3-turbo-persian",
        license="وزن باز",
        family="whisper",
        notes="۰٫۸ میلیارد پارامتر. برای رونویسی دسته‌ای سریع‌تر از Large v3.",
    ),
    _stt(
        "local:whisper-medium-sps-persian",
        "Whisper medium SPS فارسی",
        source="open",
        backend="local",
        model="Behnooshn/whisper-medium-sps-persian",
        license="وزن باز",
        family="whisper",
        notes="برای گفتار خودمانی و بدون متن. از Whisper medium روی دادهٔ SPS.",
    ),
    _stt(
        "local:whisper-small-sps-persian",
        "Whisper small SPS فارسی",
        source="open",
        backend="local",
        model="Behnooshn/whisper-small-sps-persian",
        license="وزن باز",
        family="whisper",
        notes="نسخهٔ سبک‌تر همان فاین‌تیون گفتار خودمانی.",
    ),
    _stt(
        "local:parakeet-ctc-persian",
        "Parakeet CTC 1.1B فارسی",
        source="open",
        backend="local",
        model="MohammadGholizadeh/parakeet-ctc-1.1b-persian.nemo",
        license="وزن باز NVIDIA NeMo",
        family="nemo",
        notes='پایهٔ Conformer-CTC در NeMo. نصب: pip install "nemo_toolkit[asr]"',
    ),
    _stt(
        "local:nemotron-asr-farsi",
        "Nemotron ASR استریم فارسی",
        source="open",
        backend="local",
        model="mehdi-hf/nemotron-asr-streaming-farsi",
        license="وزن باز",
        family="nemo",
        notes="برای خبر و روخوانی رسمی. گفتار پادکست را مدل podcast بهتر می‌شنود. پرامپت fa-IR.",
    ),
    _stt(
        "local:nemotron-asr-farsi-podcast",
        "Nemotron ASR پادکست فارسی",
        source="open",
        backend="local",
        model="MohammadGholizadeh/nemotron-asr-streaming-farsi-podcast",
        license="وزن باز",
        family="nemo",
        notes="برای مکالمه و پادکست. محاوره می‌نویسد، پس روی متن رسمی ضعیف‌تر از مدل پایه است.",
    ),
    _stt(
        "local:seamless-m4t-v2",
        "SeamlessM4T v2",
        source="open",
        backend="local",
        model="facebook/seamless-m4t-v2-large",
        license="وزن باز متا",
        family="seamless",
        notes="مدل چندزبانه. برای فارسی کد زبان pes است.",
    ),
    _stt(
        "local:wav2vec2-shemo",
        "Wav2Vec2 فارسی ShEMO",
        source="open",
        backend="local",
        model="lnxdx/Wav2Vec2-Large-XLSR-Persian-ShEMO",
        license="وزن باز",
        family="wav2vec2",
    ),
    _stt(
        "groq:whisper-large-v3",
        "Whisper Large v3 (Groq)",
        source="open",
        backend="groq",
        model="whisper-large-v3",
        license="Apache-2.0، میزبانی Groq",
        hosted=True,
        notes="همان وزن باز Whisper از API گروک.",
    ),
    _stt(
        "openai:whisper-1",
        "Whisper (OpenAI API)",
        source="proprietary",
        backend="openai",
        model="whisper-1",
        license="API اختصاصی",
        notes="API اختصاصی است، نه وزن باز Whisper. جداسازی گوینده ندارد.",
    ),
    _stt(
        "openai:gpt-4o-transcribe",
        "GPT-4o Transcribe",
        source="proprietary",
        backend="openai",
        model="gpt-4o-transcribe",
        license="API اختصاصی",
        notes="حدود ۰٫۱۸ تا ۰٫۳۶ دلار در ساعت. endpoint استاندارد جداسازی گوینده ندارد.",
    ),
    _stt(
        "openai:gpt-4o-mini-transcribe",
        "GPT-4o mini Transcribe",
        source="proprietary",
        backend="openai",
        model="gpt-4o-mini-transcribe",
        license="API اختصاصی",
    ),
    _stt(
        "gemini:flash-lite",
        "Gemini 3.5 Flash-Lite",
        source="proprietary",
        backend="gemini",
        model="gemini-3.5-flash-lite",
        license="API اختصاصی",
    ),
    _stt(
        "deepgram:nova-3",
        "Deepgram Nova-3",
        source="proprietary",
        backend="deepgram",
        model="nova-3",
        license="API اختصاصی",
        notes="زبان fa. تأخیر زیر ۳۰۰ میلی‌ثانیه، جداسازی گوینده، حذف اطلاعات حساس.",
    ),
    _stt(
        "assemblyai:universal",
        "AssemblyAI Universal",
        source="proprietary",
        backend="assemblyai",
        model="universal-3-6-pro",
        license="API اختصاصی",
        notes="۹۹ زبان، تشخیص خودکار زبان، جداسازی گوینده. حدود ۰٫۲۷ دلار در ساعت.",
    ),
    _stt(
        "speechmatics:enhanced",
        "Speechmatics Enhanced",
        source="proprietary",
        backend="speechmatics",
        model="enhanced",
        license="API اختصاصی",
        notes="حدود ۱۷٫۴٪ WER روی FLEURS. فارسی ایرانی، دری و تاجیکی. جداسازی گوینده. حدود ۰٫۸۰ دلار در ساعت.",
    ),
    _stt(
        "soniox:stt-async",
        "Soniox",
        source="proprietary",
        backend="soniox",
        model="stt-async-v6",
        license="API اختصاصی",
        notes="پیشنهاد API لحظه‌ای: تأخیر کم، جداسازی گوینده و ترجمه. حدود ۰٫۱۰ تا ۰٫۱۲ دلار در ساعت.",
    ),
    _stt(
        "azure:stt-fa",
        "Azure Speech فارسی",
        source="proprietary",
        backend="azure",
        model="conversation",
        license="API اختصاصی",
        language="fa-IR",
        notes="حدود ۲۵٪ WER روی FLEURS. زبان fa-IR.",
    ),
    _stt(
        "google:chirp",
        "Google Chirp",
        source="proprietary",
        backend="google",
        model="chirp_2",
        license="API اختصاصی",
        language="fa-IR",
        notes="گفتار به متن Chirp 2. Google Cloud TTS صدای فارسی آماده ندارد.",
    ),
    _stt(
        "amazon:transcribe",
        "Amazon Transcribe",
        source="proprietary",
        backend="amazon",
        model="transcribe",
        license="API اختصاصی",
        language="fa-IR",
        notes="فایل را در AWS_TRANSCRIBE_BUCKET می‌گذارد و بعد حذف می‌کند.",
    ),
)

TTS_MODELS: tuple[SpeechModel, ...] = (
    _tts(
        "local:piper-fa-ir",
        "Piper fa_IR gyro",
        source="open",
        backend="local",
        model="fa_IR-gyro-medium",
        license="GPL-3.0-or-later",
        family="piper",
        notes="یکی از صداهای رسمی fa_IR. برای اضافه، با Piper-with-LCA-Phonemizer جفت شود. فایل onnx در models/tts.",
    ),
    _tts(
        "local:piper-amir",
        "Piper امیر",
        source="open",
        backend="local",
        model="fa_IR-amir-medium",
        license="GPL-3.0-or-later",
        family="piper",
        notes="صدای رسمی Piper fa_IR. فایل onnx و onnx.json در models/tts.",
    ),
    _tts(
        "local:piper-ganji",
        "Piper گنجی",
        source="open",
        backend="local",
        model="fa_IR-ganji-medium",
        license="GPL-3.0-or-later",
        family="piper",
        notes="صدای رسمی Piper fa_IR. فایل onnx و onnx.json در models/tts.",
    ),
    _tts(
        "local:piper-ganji-adabi",
        "Piper گنجی ادبی",
        source="open",
        backend="local",
        model="fa_IR-ganji_adabi-medium",
        license="GPL-3.0-or-later",
        family="piper",
        notes="صدای رسمی Piper fa_IR. فایل onnx و onnx.json در models/tts.",
    ),
    _tts(
        "local:piper-magnoliasis",
        "Piper magnoliasis",
        source="open",
        backend="local",
        model="fa_IR-magnoliasis-medium",
        license="GPL-3.0-or-later",
        family="piper",
        notes="صدای رسمی Piper fa_IR. فایل onnx و onnx.json در models/tts.",
    ),
    _tts(
        "local:piper-reza",
        "Piper رضا ابراهیم",
        source="open",
        backend="local",
        model="fa_IR-reza_ibrahim-medium",
        license="GPL-3.0-or-later",
        family="piper",
        notes="صدای رسمی Piper fa_IR. فایل onnx و onnx.json در models/tts.",
    ),
    _tts(
        "local:piper-mana",
        "Piper Mana فارسی",
        source="open",
        backend="local",
        model="fa_IR-mana-medium",
        license="GPL-3.0-or-later",
        family="piper",
        notes="فاین‌تیون ManaTTS روی Piper. برای اضافه با Piper-with-LCA-Phonemizer جفت شود.",
    ),
    _tts(
        "local:audio8-persian",
        "Audio8 فارسی",
        source="open",
        backend="local",
        model="ArminRahimi/Audio8-TTS-Persian",
        license="Apache-2.0",
        family="audio8",
        notes="۰٫۶ میلیارد پارامتر و کلون صدا، Apache 2.0. هنوز اولیه است: آهنگ گفتار رباتی است و G2P فارسی برای مصوت‌های نانوشته ندارد.",
    ),
    _tts(
        "local:mana-tacotron2",
        "ManaTTS Tacotron2",
        source="open",
        backend="local",
        model="MahtaFetrat/Persian-Tacotron2-on-ManaTTS",
        license="CC0-1.0",
        family="tacotron",
        notes="کد: MahtaFetrat/ManaTTS-Persian-Tacotron2-Model. اجرا با نوت‌بوک inference است.",
    ),
    _tts(
        "local:mms-tts-fas",
        "MMS-TTS فارسی",
        source="open",
        backend="local",
        model="facebook/mms-tts-fas",
        license="CC-BY-NC 4.0",
        family="mms",
        notes="سبک و محلی. از XTTS و ElevenLabs رباتی‌تر است. فقط غیرتجاری (CC-BY-NC 4.0).",
    ),
    _tts(
        "local:parsvoice-xtts",
        "ParsVoice (XTTS)",
        source="open",
        backend="local",
        model="MohammadJRanjbar/ParsVoice-XTTS",
        license="MIT برای وزن؛ داده CC BY-NC 4.0",
        family="xtts",
        notes="کلون صدا روی ۲۲۰۰ ساعت و ۱۸۱۵ گوینده، MOS حدود ۳٫۶. وزن MIT و داده CC BY-NC 4.0. پایهٔ XTTS ممکن است محدودیت تجاری داشته باشد.",
    ),
    _tts(
        "openai:gpt-4o-mini-tts",
        "GPT-4o mini TTS",
        source="proprietary",
        backend="openai",
        model="gpt-4o-mini-tts",
        license="API اختصاصی",
        notes="gpt-4o-mini-tts و tts-1 در ۶ ژانویه ۲۰۲۷ خاموش می‌شوند. مقصد مهاجرت gpt-realtime-2.1-mini است.",
    ),
    _tts(
        "openai:gpt-realtime-2.1-mini",
        "GPT Realtime 2.1 mini",
        source="proprietary",
        backend="openai",
        model="gpt-realtime-2.1-mini",
        license="API اختصاصی",
        callable=False,
        notes="مقصد مهاجرت بعد از خاموشی gpt-4o-mini-tts. هنوز نشست دوطرفه است، نه تبدیل یک‌باره.",
    ),
    _tts(
        "gemini:flash-tts",
        "Gemini 2.5 Flash TTS",
        source="proprietary",
        backend="gemini",
        model="gemini-2.5-flash-preview-tts",
        license="API اختصاصی (Preview)",
        notes="پیش‌نمایش گوگل. این سرور خروجی صوتی‌اش را پخش نمی‌کند.",
    ),
    _tts(
        "elevenlabs:v3",
        "ElevenLabs v3",
        source="proprietary",
        backend="elevenlabs",
        model="eleven_v3",
        license="API اختصاصی",
        notes="فارسی فقط روی v3 و v4 است، نه Flash v2.5 یا Multilingual v2. صدا از ELEVENLABS_VOICE_ID.",
    ),
    _tts(
        "elevenlabs:v4",
        "ElevenLabs v4",
        source="proprietary",
        backend="elevenlabs",
        model="eleven_v4",
        license="API اختصاصی",
        notes="طبیعی‌ترین صدای ابری و کلون صدا. فارسی فقط روی v3 و v4 است. صدا از ELEVENLABS_VOICE_ID.",
    ),
    _tts(
        "azure:dilara",
        "Azure Dilara",
        source="proprietary",
        backend="azure",
        model="fa-IR-DilaraNeural",
        license="API اختصاصی",
        voice="fa-IR-DilaraNeural",
        notes="صدای زن fa-IR. فونیم و واژه‌نامهٔ سفارشی ندارد؛ تلفظ را با املا درست کنید.",
    ),
    _tts(
        "azure:farid",
        "Azure Farid",
        source="proprietary",
        backend="azure",
        model="fa-IR-FaridNeural",
        license="API اختصاصی",
        voice="fa-IR-FaridNeural",
        notes="صدای مرد fa-IR. فونیم و واژه‌نامهٔ سفارشی ندارد؛ تلفظ را با املا درست کنید.",
    ),
    _tts(
        "sonex:panini",
        "Sonex Pāṇini",
        source="proprietary",
        backend="sonex",
        model="panini",
        license="API اختصاصی",
        notes="زبان از خود متن تشخیص داده می‌شود.",
    ),
)

SPEECH_KEY_ENV: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "deepgram": "DEEPGRAM_API_KEY",
    "assemblyai": "ASSEMBLYAI_API_KEY",
    "speechmatics": "SPEECHMATICS_API_KEY",
    "soniox": "SONIOX_API_KEY",
    "azure": "AZURE_SPEECH_KEY",
    "google": "GOOGLE_SPEECH_API_KEY and GOOGLE_CLOUD_PROJECT",
    "amazon": "AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, and AWS_TRANSCRIBE_BUCKET",
    "elevenlabs": "ELEVENLABS_API_KEY",
    "sonex": "SONEX_API_KEY",
    "local": "local weights under models/tts or the Hugging Face cache",
}

_BY_ID: dict[str, SpeechModel] = {m.id: m for m in (*STT_MODELS, *TTS_MODELS)}


def get_speech_model(model_id: str) -> SpeechModel | None:
    return _BY_ID.get(model_id)


def require_speech_model(model_id: str, kind: SpeechKind) -> SpeechModel:
    model = _BY_ID.get(model_id)
    if model is None or model.kind != kind:
        raise ValueError(f"Unknown {kind} model '{model_id}'.")
    if not model.callable:
        detail = model.notes or f"{model.label} is not a one-shot model."
        raise ValueError(detail)
    return model


def _resolved_pair(provider: AiProvider, settings: Settings) -> tuple[str, str]:
    from voice_assist.config.models_catalog import ui_stt_choice, ui_tts_choice

    stt_model, _stt_label = ui_stt_choice(provider, settings)
    tts_model, _tts_label = ui_tts_choice(provider, settings)
    return stt_model, tts_model


def default_stt_catalog_id(provider: AiProvider, settings: Settings) -> str:
    if settings.speech_stt_id and settings.speech_stt_id in _BY_ID:
        return settings.speech_stt_id
    resolved, _tts = _resolved_pair(provider, settings)
    for item in STT_MODELS:
        if item.model == resolved and item.callable:
            return item.id
    return "openai:whisper-1"


def default_tts_catalog_id(provider: AiProvider, settings: Settings) -> str:
    if settings.speech_tts_id and settings.speech_tts_id in _BY_ID:
        return settings.speech_tts_id
    _stt, resolved = _resolved_pair(provider, settings)
    for item in TTS_MODELS:
        if item.model == resolved and item.callable:
            return item.id
    return "openai:gpt-4o-mini-tts"


def speech_ready(model: SpeechModel, settings: Settings) -> bool:
    if not model.callable:
        return False
    if model.backend == "local":
        return True
    return settings.speech_backend_ready(model.backend)


def speech_unavailable_reason(model: SpeechModel, settings: Settings) -> str:
    if not model.callable:
        return "realtime"
    if model.backend != "local" and not settings.speech_backend_ready(model.backend):
        return "key"
    return ""


def apply_speech_models(
    settings: Settings,
    stt_id: str | None,
    tts_id: str | None,
) -> Settings:
    updates: dict[str, str] = {}
    if stt_id:
        model = require_speech_model(stt_id, "stt")
        updates.update(
            {
                "speech_stt_id": model.id,
                "speech_stt_backend": model.backend,
                "speech_stt_model": model.model,
                "speech_stt_family": model.family,
                "speech_language": model.language,
            }
        )
        if model.backend == "openai":
            updates["stt_provider"] = "openai"
            updates["openai_stt_model"] = model.model
        elif model.backend == "groq":
            updates["stt_provider"] = "groq"
            updates["groq_stt_model"] = model.model
        elif model.backend == "gemini":
            updates["stt_provider"] = "gemini"
            updates["gemini_stt_model"] = model.model
    if tts_id:
        model = require_speech_model(tts_id, "tts")
        updates.update(
            {
                "speech_tts_id": model.id,
                "speech_tts_backend": model.backend,
                "speech_tts_model": model.model,
                "speech_tts_family": model.family,
                "speech_tts_voice": model.voice,
            }
        )
        if model.backend == "openai":
            updates["tts_provider"] = "openai"
            updates["openai_tts_model"] = model.model
        elif model.backend == "gemini":
            updates["tts_provider"] = "gemini"
            updates["gemini_tts_model"] = model.model
    if not updates:
        return settings
    return settings.model_copy(update=updates)
