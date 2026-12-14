from voice_assist.config.models_catalog import (
    build_runtime_settings,
    default_light_model,
)
from voice_assist.config.settings import Settings


def test_groq_default_light_model():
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