from voice_assist.config.gemini_models import (
    GEMINI_RECOMMENDED_CHAT,
    gemini_chat_candidates,
    resolve_gemini_chat_model,
)
from voice_assist.config.models_catalog import default_light_model
from voice_assist.config.settings import Settings


def test_retired_gemini_env_maps_to_recommended():
    s = Settings(gemini_model="gemini-2.0-flash", llm_provider="gemini")
    assert s.resolved_llm_model() == GEMINI_RECOMMENDED_CHAT


def test_gemini_chat_candidates_order():
    ids = gemini_chat_candidates("gemini-2.0-flash")
    assert ids[0] == GEMINI_RECOMMENDED_CHAT
    assert "gemini-3.8-flash" in ids


def test_ui_default_gemini_is_recommended():
    s = Settings(gemini_api_key="x", gemini_model="gemini-2.0-flash")
    assert default_light_model("gemini", s) == GEMINI_RECOMMENDED_CHAT


def test_resolve_keeps_valid_model():
    assert resolve_gemini_chat_model("gemini-3.8-flash") == "gemini-3.8-flash"