from voice_assist.config.models_catalog import (
    build_runtime_settings,
    default_light_model,
)
from voice_assist.config.settings import Settings


def test_ui_stt_choice_names_the_voice_model():
    from voice_assist.config.models_catalog import ui_stt_choice, ui_tts_choice

    gemini = Settings(gemini_api_key="g")
    assert ui_stt_choice("gemini", gemini) == (
        "gemini-3.5-flash-lite",
        "Gemini 3.5 Flash-Lite",
    )
    assert ui_tts_choice("gemini", gemini) == (
        "gemini-2.5-flash-preview-tts",
        "Gemini 2.5 Flash TTS",
    )
    groq = Settings(
        groq_api_key="g",
        groq_stt_model="whisper-large-v3",
        gemini_api_key="g",
        openai_api_key="",
    )
    assert ui_stt_choice("groq", groq)[1] == "Whisper Large v3"
    assert ui_tts_choice("groq", groq)[1] == "Gemini 2.5 Flash TTS"
    switched = Settings(openai_api_key="sk", gemini_api_key="g")
    assert ui_stt_choice("openai", switched)[1] == "Gemini 3.5 Flash-Lite"
    assert ui_tts_choice("openai", switched)[1] == "Gemini 2.5 Flash TTS"
    nvidia = Settings(
        gemini_api_key="g",
        nvidia_api_key="n",
        stt_provider="gemini",
        tts_provider="gemini",
    )
    assert ui_stt_choice("nvidia", nvidia)[1] == "Gemini 3.5 Flash-Lite"
    assert ui_tts_choice("nvidia", nvidia)[1] == "Gemini 2.5 Flash TTS"
    settings = Settings(groq_api_key="x", groq_model="openai/gpt-oss-20b")
    assert default_light_model("groq", settings) == "openai/gpt-oss-20b"


def test_build_runtime_applies_model_override():
    settings = Settings(openai_api_key="sk-test")
    runtime = build_runtime_settings(settings, "groq", "llama-3.1-8b-instant")
    assert runtime.llm_provider == "groq"
    assert runtime.resolved_llm_model() == "llama-3.1-8b-instant"


def test_nvidia_llm_only_keeps_stt_tts():
    settings = Settings(
        openai_api_key="sk-test",
        stt_provider="openai",
        tts_provider="openai",
    )
    runtime = build_runtime_settings(settings, "nvidia", "nvidia/nemotron-3.5-lightning-30b-a3b")
    assert runtime.llm_provider == "nvidia"
    assert runtime.stt_provider == "openai"
    assert runtime.tts_provider == "openai"