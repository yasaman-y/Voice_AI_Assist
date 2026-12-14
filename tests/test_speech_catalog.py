import pytest

from voice_assist.config.settings import Settings
from voice_assist.config.speech_catalog import (
    STT_MODELS,
    TTS_MODELS,
    apply_speech_models,
    default_stt_catalog_id,
    require_speech_model,
)
from voice_assist.providers.errors import SpeechProviderError
from voice_assist.providers.registry import ProviderRegistry
from voice_assist.stt.cloud import _google_text, _speechmatics_text
from voice_assist.tts.open_weights import OpenWeightsTTS
from voice_assist.tts.persian_text import normalize_persian_for_tts


def test_catalog_covers_persian_research_models():
    ids = {model.id for model in (*STT_MODELS, *TTS_MODELS)}
    expected = {
        "local:taraneh-wbase",
        "local:taraneh-wmedium",
        "local:buzzasr-persian",
        "local:whisper-large-v3",
        "local:whisper-large-v3-turbo-persian",
        "local:whisper-medium-sps-persian",
        "local:whisper-small-sps-persian",
        "local:parakeet-ctc-persian",
        "local:nemotron-asr-farsi",
        "local:nemotron-asr-farsi-podcast",
        "local:seamless-m4t-v2",
        "local:wav2vec2-shemo",
        "openai:gpt-4o-transcribe",
        "openai:gpt-4o-mini-transcribe",
        "deepgram:nova-3",
        "assemblyai:universal",
        "speechmatics:enhanced",
        "soniox:stt-async",
        "google:chirp",
        "azure:stt-fa",
        "amazon:transcribe",
        "local:parsvoice-xtts",
        "local:piper-fa-ir",
        "local:piper-amir",
        "local:piper-ganji",
        "local:piper-mana",
        "local:audio8-persian",
        "local:mana-tacotron2",
        "local:mms-tts-fas",
        "elevenlabs:v3",
        "elevenlabs:v4",
        "azure:dilara",
        "azure:farid",
        "sonex:panini",
        "openai:gpt-4o-mini-tts",
    }
    assert expected <= ids


def test_apply_speech_models_switches_backends():
    settings = Settings(openai_api_key="sk", deepgram_api_key="dg", elevenlabs_api_key="el")
    runtime = apply_speech_models(settings, "deepgram:nova-3", "elevenlabs:v4")
    assert runtime.resolved_speech_stt_backend() == "deepgram"
    assert runtime.speech_stt_model == "nova-3"
    assert runtime.speech_language == "fa"
    assert runtime.resolved_speech_tts_backend() == "elevenlabs"
    assert runtime.speech_tts_model == "eleven_v4"
    assert runtime.speech_output_enabled() is True
    prepared = ProviderRegistry(runtime).create_stt()
    assert prepared.__class__.__name__ == "PreparedSTT"
    assert prepared._inner.__class__.__name__ == "CloudSpeechToText"
    assert ProviderRegistry(runtime).create_tts().__class__.__name__ == "CloudTextToSpeech"


def test_open_weights_use_local_backends():
    runtime = apply_speech_models(Settings(), "local:buzzasr-persian", "local:mms-tts-fas")
    assert runtime.speech_stt_model == "BuzzASR/persian"
    assert runtime.speech_output_enabled() is True
    prepared = ProviderRegistry(runtime).create_stt()
    assert prepared.__class__.__name__ == "PreparedSTT"
    assert prepared._inner.__class__.__name__ == "OpenWeightsSTT"
    assert ProviderRegistry(runtime).create_tts().__class__.__name__ == "OpenWeightsTTS"


def test_realtime_tts_is_not_a_one_shot_model():
    with pytest.raises(ValueError):
        require_speech_model("openai:gpt-realtime-2.1-mini", "tts")


def test_default_stt_follows_gemini_when_that_is_the_provider():
    settings = Settings(gemini_api_key="g", speech_stt_id="")
    assert default_stt_catalog_id("gemini", settings) == "gemini:flash-lite"


def test_persian_tts_folds_arabic_letters_and_keeps_half_space():
    assert normalize_persian_for_tts("ميك") == "میک"
    assert normalize_persian_for_tts("می‌خوام") == "می‌خوام"
    assert "\u200c" in normalize_persian_for_tts("می‌خوام")


def test_catalog_ids_are_unique():
    ids = [model.id for model in (*STT_MODELS, *TTS_MODELS)]
    assert len(ids) == len(set(ids))


def test_cloud_transcript_parsers():
    text = _speechmatics_text(
        {
            "results": [
                {"type": "word", "alternatives": [{"content": "سلام"}]},
                {"type": "punctuation", "alternatives": [{"content": "."}]},
            ]
        }
    )
    assert text == "سلام."
    assert _google_text({"results": [{"alternatives": [{"transcript": "سلام"}]}]}) == "سلام"


@pytest.mark.asyncio
async def test_audio8_explains_that_synthesis_is_not_one_shot():
    runtime = apply_speech_models(Settings(), None, "local:audio8-persian")
    with pytest.raises(SpeechProviderError, match="Audio8"):
        await OpenWeightsTTS(runtime).synthesize("سلام")
