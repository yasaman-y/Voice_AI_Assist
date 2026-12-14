from voice_assist.config.settings import Settings
from voice_assist.providers.clients import build_llm_client
from voice_assist.providers.registry import ProviderRegistry


def test_groq_llm_client_uses_groq_base_url():
    settings = Settings(llm_provider="groq", groq_api_key="gsk_test")
    client = build_llm_client(settings)
    assert str(client.base_url).rstrip("/").endswith("api.groq.com/openai/v1")


def test_tts_fallback_when_groq_selected():
    settings = Settings(tts_provider="groq", openai_api_key="sk-test", groq_api_key="gsk_test")
    assert settings.resolved_tts_provider() == "openai"


def test_registry_builds_gemini_stt():
    settings = Settings(stt_provider="gemini", gemini_api_key="test")
    reg = ProviderRegistry(settings)
    stt = reg.create_stt()
    assert stt.__class__.__name__ == "PreparedSTT"
    assert stt._inner.__class__.__name__ == "GeminiSTT"